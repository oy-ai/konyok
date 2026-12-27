// SPDX-License-Identifier: Apache-2.0

//! The registry owning supervised upstreams (addendum E3): child processes started and stopped at
//! load/unload, a router peer, exclusivity, pins, eviction, TTL, exits. The children are this test
//! binary re-executed as a fake llama.cpp server (`konyok_testkit::fake_upstream`): no model files.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{Bytes, ErrorKind};
use konyok_runtime::supervise::http;
use konyok_runtime::{ManualClock, MemoryManager, ModelRegistry, ModelState, RegistryConfig};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The child side: serves only when re-executed with the fake's port variable.
#[test]
fn fake_upstream_main() {
    konyok_testkit::fake_upstream::serve_from_env();
}

/// A `[model.upstream]` table that runs the fake (`extra_env`: more `KEY = "v"` lines).
fn fake(extra_env: &str) -> String {
    let exe = std::env::current_exe().unwrap();
    format!(
        "[model.upstream]\nkind = \"process\"\ncmd = \"{} fake_upstream_main --exact --test-threads=1\"\n\
         ready_timeout_s = 20\nstop_grace_s = 5\n[model.upstream.env]\n{} = \"${{PORT}}\"\n{extra_env}\n",
        exe.display(),
        konyok_testkit::fake_upstream::ENV_PORT,
    )
}

fn model(id: &str, mib: u64, extra: &str, env: &str) -> String {
    format!(
        "[[model]]\nid = \"{id}\"\nmem_estimate_mib = {mib}\n{extra}\n{}",
        fake(env)
    )
}

fn registry(head: &str, models: &[String]) -> (ModelRegistry, Arc<ManualClock>) {
    let all = models.join("\n");
    let excl = if all.contains("id = \"hy4\"") && all.contains("id = \"deepseek\"") {
        "exclusive = [[\"hy4\", \"deepseek\"]]\n"
    } else {
        ""
    };
    let text = format!("{excl}{head}\n{all}");
    let cfg = RegistryConfig::from_toml(&text).unwrap();
    let clock = Arc::new(ManualClock::default());
    let reg = ModelRegistry::with_clock(cfg, MemoryManager::new(), clock.clone()).unwrap();
    (reg, clock)
}

fn state(reg: &ModelRegistry, id: &str) -> ModelState {
    reg.status()
        .unwrap()
        .models
        .into_iter()
        .find(|m| m.id == id)
        .unwrap()
        .state
}

fn pid_alive(pid: u32) -> bool {
    // SAFETY: kill(2) with signal 0 only checks that the process exists.
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

fn pid_of(reg: &ModelRegistry, id: &str) -> u32 {
    let lease = reg.acquire_blocking(id).unwrap();
    let up = lease.model().as_upstream().unwrap();
    let (code, body, _) = http(
        up.base_url(),
        "POST",
        "/v1/chat/completions",
        Some((br#"{"model":"x"}"#, "application/json")),
        Duration::from_secs(5),
    )
    .unwrap();
    assert_eq!(code, 200);
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .trim_start_matches("fake:")
        .parse()
        .unwrap()
}

fn wait_gone(pid: u32) {
    for _ in 0..100 {
        if !pid_alive(pid) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("pid {pid} still alive");
}

const HEAD: &str = "memory_policy = \"evict_idle\"\ncoreside_default = true\nswap_timeout_s = 5\n\
[budgets_mib]\nhost = 1000\n[reserve_mib]\nhost = 0\n";

#[test]
fn a_process_upstream_starts_on_acquire_and_stops_on_unload() {
    let (reg, _) = registry(
        HEAD,
        &[model("bonsai", 100, "aliases = [\"backbone\"]", "")],
    );
    assert_eq!(state(&reg, "bonsai"), ModelState::Unloaded);
    let pid = pid_of(&reg, "backbone");
    assert!(pid_alive(pid));
    let st = reg.status().unwrap();
    let m = &st.models[0];
    assert_eq!(m.state, ModelState::Ready);
    assert_eq!(m.upstream.as_deref(), Some("process"));
    assert_eq!(m.reserved, Bytes::mib(100));
    assert_eq!(st.pools[0].used, Bytes::mib(100));
    let lease = reg.acquire_blocking("bonsai").unwrap();
    assert_eq!(reg.unload("bonsai").unwrap_err().kind(), ErrorKind::Busy);
    drop(lease);
    assert!(reg.unload("bonsai").unwrap());
    wait_gone(pid);
    let st = reg.status().unwrap();
    assert_eq!(st.models[0].state, ModelState::Unloaded);
    assert_eq!(st.pools[0].used, Bytes::ZERO);
    assert_eq!(st.models[0].unloads.get("requested"), Some(&1));
}

#[test]
fn hy4_and_deepseek_are_never_co_resident_and_the_pinned_embed_stays() {
    let models = [
        model("embed", 50, "pin = true", ""),
        model("hy4", 400, "", ""),
        model("deepseek", 400, "", ""),
    ];
    let (reg, _) = registry(HEAD, &models);
    for (id, r) in reg.preload() {
        r.unwrap_or_else(|e| panic!("{id}: {e}"));
    }
    let embed = pid_of(&reg, "embed");
    let hy4 = pid_of(&reg, "hy4");
    assert_eq!(state(&reg, "hy4"), ModelState::Ready);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen_both = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reg = Arc::new(reg);
    let poller = {
        let (reg, stop, seen) = (reg.clone(), stop.clone(), seen_both.clone());
        std::thread::spawn(move || {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let st = reg.status().unwrap();
                let up = |id: &str| {
                    st.models
                        .iter()
                        .any(|m| m.id == id && m.state != ModelState::Unloaded)
                };
                if up("hy4") && up("deepseek") {
                    seen.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        })
    };
    let ds = pid_of(&reg, "deepseek");
    wait_gone(hy4);
    let _ = pid_of(&reg, "hy4");
    wait_gone(ds);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    poller.join().unwrap();
    assert!(
        !seen_both.load(std::sync::atomic::Ordering::Relaxed),
        "hy4 and deepseek were loaded at the same time"
    );
    let st = reg.status().unwrap();
    let get = |id: &str| st.models.iter().find(|m| m.id == id).unwrap().clone();
    assert_eq!(get("hy4").unloads.get("swapped"), Some(&1));
    assert_eq!(get("deepseek").unloads.get("swapped"), Some(&1));
    assert_eq!(get("embed").state, ModelState::Ready);
    assert_eq!(get("embed").loads, 1);
    assert!(pid_alive(embed));
    assert!(get("embed").pinned);
    assert_eq!(
        reg.unload("embed").unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let mut stopped = reg.shutdown();
    stopped.sort();
    assert_eq!(stopped, ["embed", "hy4"]);
    wait_gone(embed);
}

#[test]
fn memory_evicts_idle_models_but_never_the_pinned_one() {
    let models = [
        model("embed", 300, "pin = true", ""),
        model("small", 300, "", ""),
        model("big", 600, "", ""),
        model("huge", 800, "", ""),
    ];
    let (reg, _) = registry(HEAD, &models);
    reg.preload().into_iter().for_each(|(_, r)| r.unwrap());
    let small = pid_of(&reg, "small");
    let _big = pid_of(&reg, "big");
    wait_gone(small);
    assert_eq!(state(&reg, "small"), ModelState::Unloaded);
    assert_eq!(state(&reg, "embed"), ModelState::Ready);
    let e = reg.acquire_blocking("huge").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::OutOfMemory);
    assert_eq!(state(&reg, "embed"), ModelState::Ready);
    assert_eq!(state(&reg, "big"), ModelState::Ready);
    let st = reg.status().unwrap();
    assert_eq!(st.pools[0].used, Bytes::mib(900));
}

#[test]
fn ttl_reaps_and_an_exited_pinned_upstream_is_restarted() {
    let models = [
        model("embed", 50, "pin = true\nttl_s = 1", ""),
        model("hy4", 100, "ttl_s = 900", ""),
    ];
    let (reg, clock) = registry(HEAD, &models);
    let hy4 = pid_of(&reg, "hy4");
    let embed = pid_of(&reg, "embed");
    clock.advance(Duration::from_secs(901));
    assert_eq!(reg.reap(), vec!["hy4".to_string()]);
    wait_gone(hy4);
    assert_eq!(state(&reg, "embed"), ModelState::Ready);
    // SAFETY: SIGKILL to our own child process.
    unsafe { libc::kill(embed as libc::pid_t, libc::SIGKILL) };
    for _ in 0..50 {
        if reg.reap().contains(&"embed".to_string()) {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(state(&reg, "embed"), ModelState::Unloaded);
    let restarted = reg.keep_pins();
    assert_eq!(restarted.len(), 1);
    restarted[0].1.as_ref().unwrap();
    let again = pid_of(&reg, "embed");
    assert_ne!(again, embed);
    let st = reg.status().unwrap();
    let e = st.models.iter().find(|m| m.id == "embed").unwrap();
    assert_eq!(e.unloads.get("exited"), Some(&1));
    assert_eq!(e.loads, 2);
}

#[test]
fn an_exited_upstream_is_reloaded_on_the_next_acquire() {
    let exit = format!("{} = \"1500\"", konyok_testkit::fake_upstream::ENV_EXIT_MS);
    let (reg, _) = registry(HEAD, &[model("flaky", 100, "", &exit)]);
    let first = pid_of(&reg, "flaky");
    std::thread::sleep(Duration::from_millis(2500));
    let second = pid_of(&reg, "flaky");
    assert_ne!(first, second);
    let st = reg.status().unwrap();
    assert_eq!(st.models[0].unloads.get("exited"), Some(&1));
}

#[test]
fn a_start_that_never_gets_ready_fails_and_gives_everything_back() {
    let slow = format!(
        "{} = \"60000\"",
        konyok_testkit::fake_upstream::ENV_READY_MS
    );
    let mut m = model("slow", 100, "", &slow);
    m = m.replace("ready_timeout_s = 20", "ready_timeout_s = 1");
    let (reg, _) = registry(HEAD, &[m]);
    let e = reg.acquire_blocking("slow").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Timeout);
    let st = reg.status().unwrap();
    assert_eq!(st.models[0].state, ModelState::Failed);
    assert_eq!(st.pools[0].used, Bytes::ZERO);
    let bad = "[[model]]\nid = \"bad\"\nmem_estimate_mib = 1\n[model.upstream]\nkind = \"process\"\n\
               cmd = \"/nonexistent/llama-server --port ${PORT}\"\n";
    let (reg, _) = registry(HEAD, &[bad.to_string()]);
    assert_eq!(
        reg.acquire_blocking("bad").unwrap_err().kind(),
        ErrorKind::Backend
    );
}

/// How the fake router behaves.
#[derive(Clone, Copy, Default)]
struct RouterMode {
    /// `/models/unload` goes through `unloading` and reaches `unloaded` only after this long.
    unload_ms: u64,
    /// `/models/load` leaves the model `loading` forever.
    never_loads: bool,
}

/// The fake router's state: model -> status, and how many load requests it got.
#[derive(Default)]
struct Router {
    models: BTreeMap<String, String>,
    loads: usize,
}

/// A llama.cpp router-mode stand-in (Llama.app `llama serve`): `/models/load`, `/models/unload`,
/// `/v1/models` with `status.value`. Tests change `models` directly to play the peer acting on its
/// own (an idle sleep, another of its models pushing this one out, a load from its GUI).
fn fake_router_with(mode: RouterMode) -> (String, Arc<Mutex<Router>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    let router: Arc<Mutex<Router>> = Arc::default();
    router
        .lock()
        .unwrap()
        .models
        .insert("org/ds:Q".into(), "unloaded".into());
    let r2 = router.clone();
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let mut s = s;
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = s.read(&mut buf).unwrap_or(0);
                raw.extend_from_slice(&buf[..n]);
                let txt = String::from_utf8_lossy(&raw).to_string();
                if n == 0 {
                    break;
                }
                if let Some(at) = txt.find("\r\n\r\n") {
                    let len = txt
                        .to_ascii_lowercase()
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .map(|v| v.trim().to_string())
                        })
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(0);
                    if raw.len() >= at + 4 + len {
                        break;
                    }
                }
            }
            let txt = String::from_utf8_lossy(&raw).to_string();
            let body = txt.split("\r\n\r\n").nth(1).unwrap_or("");
            let name = serde_json::from_str::<serde_json::Value>(body)
                .ok()
                .and_then(|v| v["model"].as_str().map(str::to_string))
                .unwrap_or_default();
            let mut g = r2.lock().unwrap();
            let reply = if txt.starts_with("POST /models/load") {
                g.loads += 1;
                let st = if mode.never_loads {
                    "loading"
                } else {
                    "loaded"
                };
                g.models.insert(name, st.into());
                serde_json::json!({"success": true})
            } else if txt.starts_with("POST /models/unload") {
                if mode.unload_ms == 0 {
                    g.models.insert(name, "unloaded".into());
                } else {
                    g.models.insert(name.clone(), "unloading".into());
                    let r3 = r2.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(mode.unload_ms));
                        r3.lock().unwrap().models.insert(name, "unloaded".into());
                    });
                }
                serde_json::json!({"success": true})
            } else {
                let data: Vec<_> = g
                    .models
                    .iter()
                    .map(|(k, v)| serde_json::json!({"id": k, "status": {"value": v}}))
                    .collect();
                serde_json::json!({"data": data})
            };
            drop(g);
            let t = reply.to_string();
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{t}\r\n0\r\n\r\n",
                t.len()
            );
        }
    });
    (base, router)
}

fn fake_router() -> (String, Arc<Mutex<Router>>) {
    fake_router_with(RouterMode::default())
}

fn ds(router: &Mutex<Router>) -> String {
    router.lock().unwrap().models["org/ds:Q"].clone()
}

fn set_ds(router: &Mutex<Router>, st: &str) {
    router
        .lock()
        .unwrap()
        .models
        .insert("org/ds:Q".into(), st.into());
}

fn peer_entry(base: &str, extra: &str) -> String {
    format!(
        "[[model]]\nid = \"deepseek\"\naliases = [\"llamaapp/org/ds:Q\"]\nmem_estimate_mib = 400\n\
         [model.upstream]\nkind = \"peer\"\nurl = \"{base}\"\nmodel = \"org/ds:Q\"\nready_timeout_s = 5\n{extra}\n"
    )
}

fn reserved(reg: &ModelRegistry, id: &str) -> Bytes {
    reg.status()
        .unwrap()
        .models
        .into_iter()
        .find(|m| m.id == id)
        .unwrap()
        .reserved
}

#[test]
fn a_peer_model_is_loaded_and_unloaded_inside_the_router() {
    let (base, router) = fake_router();
    let (reg, _) = registry(HEAD, &[peer_entry(&base, ""), model("hy4", 400, "", "")]);
    {
        let lease = reg.acquire_blocking("llamaapp/org/ds:Q").unwrap();
        let up = lease.model().as_upstream().unwrap();
        assert_eq!(up.upstream_model(), Some("org/ds:Q"));
        assert_eq!(up.base_url(), base);
    }
    assert_eq!(ds(&router), "loaded");
    assert_eq!(
        reg.status().unwrap().models[0].upstream.as_deref(),
        Some("peer")
    );
    let hy4 = pid_of(&reg, "hy4");
    assert_eq!(ds(&router), "unloaded");
    assert_eq!(state(&reg, "deepseek"), ModelState::Unloaded);
    assert!(reg.unload("hy4").unwrap());
    wait_gone(hy4);
}

/// Llama.app drops DeepSeek by itself (`--sleep-idle-seconds 900`, or `--models-max 1` when another
/// of its models loads): the engine must stop counting it resident and give its memory back.
#[test]
fn a_peer_model_the_peer_dropped_is_released() {
    let (base, router) = fake_router();
    let (reg, _) = registry(HEAD, &[peer_entry(&base, ""), model("bonsai", 500, "", "")]);
    drop(reg.acquire_blocking("deepseek").unwrap());
    assert_eq!(reserved(&reg, "deepseek"), Bytes::mib(400));
    assert!(reg.refresh_upstreams().is_empty(), "still loaded: kept");
    set_ds(&router, "unloaded");
    let mut gone = Vec::new();
    for _ in 0..30 {
        gone = reg.refresh_upstreams();
        if !gone.is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(gone, ["deepseek"]);
    let st = reg.status().unwrap();
    assert_eq!(st.models[0].state, ModelState::Unloaded);
    assert_eq!(st.models[0].reserved, Bytes::ZERO);
    assert_eq!(st.models[0].unloads.get("exited"), Some(&1));
    assert_eq!(st.pools[0].used, Bytes::ZERO);
    let lease = reg.acquire_blocking("bonsai").unwrap();
    drop(lease);
    assert_eq!(state(&reg, "deepseek"), ModelState::Unloaded);
    assert!(reg.unload("bonsai").unwrap());
}

/// DeepSeek already in Llama.app when the engine starts (or loaded from its GUI): adopted without
/// a second load request, its memory counted. Not adopted while Hy4 is resident.
#[test]
fn a_peer_model_already_loaded_is_adopted() {
    let (base, router) = fake_router();
    set_ds(&router, "loaded");
    let (reg, _) = registry(HEAD, &[peer_entry(&base, ""), model("hy4", 400, "", "")]);
    assert_eq!(state(&reg, "deepseek"), ModelState::Unloaded);
    let adopted = reg.adopt_peers();
    assert_eq!(adopted.len(), 1);
    assert!(adopted[0].1.is_ok());
    assert_eq!(state(&reg, "deepseek"), ModelState::Ready);
    assert_eq!(reserved(&reg, "deepseek"), Bytes::mib(400));
    assert_eq!(router.lock().unwrap().loads, 0, "adopted, not loaded again");
    assert!(reg.adopt_peers().is_empty(), "already held");
    let hy4 = pid_of(&reg, "hy4");
    assert_eq!(ds(&router), "unloaded");
    set_ds(&router, "loaded");
    assert!(reg.adopt_peers().is_empty(), "never adopted beside Hy4");
    assert_eq!(state(&reg, "deepseek"), ModelState::Unloaded);
    assert_eq!(state(&reg, "hy4"), ModelState::Ready);
    assert!(reg.unload("hy4").unwrap());
    wait_gone(hy4);
    let out = reg.preload();
    assert!(out.iter().any(|(id, r)| id == "deepseek" && r.is_ok()));
    assert_eq!(state(&reg, "deepseek"), ModelState::Ready);
    assert_eq!(router.lock().unwrap().loads, 0);
}

/// Engine shutdown (a front-door restart, a rollback to llama-swap) stops its children but leaves
/// DeepSeek loaded in Llama.app, also when the registry itself is dropped; the next engine adopts
/// it. An unload asked for while running still takes it out of the peer.
#[test]
fn engine_shutdown_leaves_the_peer_model_loaded() {
    let (base, router) = fake_router();
    let (reg, _) = registry(HEAD, &[peer_entry(&base, ""), model("embed", 100, "", "")]);
    drop(reg.acquire_blocking("deepseek").unwrap());
    let embed = pid_of(&reg, "embed");
    assert_eq!(ds(&router), "loaded");
    let mut stopped = konyok_runtime::supervise::leaving_peers(|| reg.shutdown());
    stopped.sort();
    assert_eq!(stopped, ["deepseek", "embed"]);
    wait_gone(embed);
    assert_eq!(
        ds(&router),
        "loaded",
        "shutdown must not unload the peer model"
    );
    drop(reg);
    assert_eq!(ds(&router), "loaded");
    let (reg, _) = registry(HEAD, &[peer_entry(&base, "")]);
    assert_eq!(reg.adopt_peers().len(), 1);
    assert_eq!(router.lock().unwrap().loads, 1);
    assert!(reg.unload("deepseek").unwrap());
    assert_eq!(ds(&router), "unloaded");
    drop(reg.acquire_blocking("deepseek").unwrap());
    assert_eq!(ds(&router), "loaded");
    drop(reg);
    assert_eq!(ds(&router), "unloaded");
}

/// A peer load that never finishes: the engine takes the model back out of the peer before it
/// frees the reservation, so nothing it no longer counts stays loading in Llama.app.
#[test]
fn a_peer_load_that_times_out_is_unloaded_in_the_peer() {
    let (base, router) = fake_router_with(RouterMode {
        never_loads: true,
        ..RouterMode::default()
    });
    let entry = peer_entry(&base, "").replace("ready_timeout_s = 5", "ready_timeout_s = 1");
    let (reg, _) = registry(HEAD, &[entry]);
    let e = reg.acquire_blocking("deepseek").unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Timeout);
    assert_eq!(router.lock().unwrap().loads, 1);
    assert_eq!(ds(&router), "unloaded");
    let st = reg.status().unwrap();
    assert_eq!(st.models[0].state, ModelState::Failed);
    assert_eq!(st.pools[0].used, Bytes::ZERO);
}

/// A slow peer unload: Hy4 is not started (not even reserved) until the peer reports DeepSeek
/// gone. A 1 ms poller watches both.
#[test]
fn hy4_waits_until_the_peer_has_really_unloaded_deepseek() {
    let (base, router) = fake_router_with(RouterMode {
        unload_ms: 800,
        ..RouterMode::default()
    });
    let (reg, _) = registry(HEAD, &[peer_entry(&base, ""), model("hy4", 400, "", "")]);
    let reg = Arc::new(reg);
    drop(reg.acquire_blocking("deepseek").unwrap());
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (r2, ro2, d2) = (reg.clone(), router.clone(), done.clone());
    let watcher = std::thread::spawn(move || {
        let mut seen_unloading = false;
        while !d2.load(std::sync::atomic::Ordering::SeqCst) {
            let st = r2.status().unwrap();
            let hy4 = st.models.iter().find(|m| m.id == "hy4").unwrap();
            let peer = ds(&ro2);
            seen_unloading |= peer == "unloading";
            if matches!(hy4.state, ModelState::Loading | ModelState::Ready)
                || hy4.reserved > Bytes::ZERO
            {
                assert_eq!(peer, "unloaded", "Hy4 up while DeepSeek is {peer}");
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        seen_unloading
    });
    let t0 = std::time::Instant::now();
    let hy4 = pid_of(&reg, "hy4");
    assert!(
        t0.elapsed() >= Duration::from_millis(700),
        "{:?}",
        t0.elapsed()
    );
    done.store(true, std::sync::atomic::Ordering::SeqCst);
    assert!(watcher.join().unwrap(), "the slow unload was observed");
    assert_eq!(ds(&router), "unloaded");
    assert!(reg.unload("hy4").unwrap());
    wait_gone(hy4);
}
