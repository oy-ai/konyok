// SPDX-License-Identifier: Apache-2.0

//! `konyok pull | list | which | rm` and `serve` with ref-named models, as a user runs them:
//! the real binary against the local mock Hub / CDN (`HF_ENDPOINT`), a temp cache (`KONYOK_MODELS_DIR`),
//! no proxy and no foreign caches from the host environment.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_pull::mock::{MockFile, MockServer, gguf_bytes};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const COMMIT: &str = "fedcba9876543210fedcba9876543210fedcba98";

fn engine(cache: &Path, hub: &MockServer) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_konyok"));
    c.env("KONYOK_MODELS_DIR", cache)
        .env("HF_ENDPOINT", hub.base())
        .env("KONYOK_OLLAMA_REGISTRY", hub.base())
        .env("KONYOK_NO_FOREIGN_CACHE", "1")
        .env("HF_TOKEN", "hf_cli_secret")
        .env_remove("KONYOK_OFFLINE")
        .env_remove("HF_HUB_OFFLINE");
    for v in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        c.env_remove(v);
    }
    c
}

fn run(c: &mut Command) -> Output {
    c.stdin(Stdio::null()).output().unwrap()
}

fn json(o: &Output) -> serde_json::Value {
    assert!(
        o.status.success(),
        "{:?}\n{}",
        o.status,
        String::from_utf8_lossy(&o.stderr)
    );
    serde_json::from_slice(&o.stdout).unwrap()
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "konyok-engine-pullcli-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn repo() -> (MockServer, MockServer, Vec<u8>) {
    let hub = MockServer::start();
    let cdn = MockServer::start_as("localhost");
    let q4 = gguf_bytes(300_000, 7);
    hub.hf_repo(
        &cdn,
        "org/tiny",
        COMMIT,
        &[
            MockFile::git("README.md", b"tiny".to_vec()),
            MockFile::lfs("tiny-Q4_K_M.gguf", q4.clone()),
            MockFile::lfs("tiny-Q8_0.gguf", gguf_bytes(400_000, 8)),
        ],
        100,
    );
    (hub, cdn, q4)
}

#[test]
fn pull_list_which_rm() {
    let dir = tmp("cli");
    let cache = dir.join("cache");
    let (hub, cdn, q4) = repo();
    let o = run(engine(&cache, &hub).args(["pull", "hf:org/tiny:Q4_K_M"]));
    let v = json(&o);
    assert_eq!(v["ref"], "hf:org/tiny:Q4_K_M");
    assert_eq!(v["downloaded_bytes"], 300_000);
    assert_eq!(v["commit"], COMMIT);
    let path = PathBuf::from(v["path"].as_str().unwrap());
    assert_eq!(std::fs::read(&path).unwrap(), q4);
    let all = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(!all.contains("hf_cli_secret"), "{all}");
    assert!(
        cdn.log()
            .iter()
            .all(|r| r.header("authorization").is_none())
    );

    let o = run(engine(&cache, &hub).args(["which", "hf:org/tiny:Q4_K_M", "--offline"]));
    assert!(o.status.success());
    assert_eq!(
        String::from_utf8_lossy(&o.stdout).trim(),
        path.display().to_string()
    );

    let v = json(&run(engine(&cache, &hub).arg("list")));
    assert_eq!(v["models"].as_array().unwrap().len(), 1);
    assert_eq!(v["models"][0]["size_bytes"], 300_000);
    assert_eq!(v["models"][0]["intact"], true);

    hub.clear_log();
    let o = run(engine(&cache, &hub).args(["pull", "hf:org/tiny:Q8_0", "--offline"]));
    assert_eq!(
        o.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(String::from_utf8_lossy(&o.stderr).contains("offline"));
    assert!(hub.log().is_empty());
    let o = run(engine(&cache, &hub).args(["pull", "hf:org/tiny:IQ2_XS"]));
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("tiny-Q8_0.gguf"));
    let o = run(engine(&cache, &hub).args(["pull", "hf:nope"]));
    assert_eq!(o.status.code(), Some(2));

    let o = run(engine(&cache, &hub).args(["inspect", "hf:org/tiny:Q8_0"]));
    assert_eq!(o.status.code(), Some(2), "not cached -> not found");

    let v = json(&run(engine(&cache, &hub).args(["rm", "hf:org/tiny:Q4_K_M"])));
    assert_eq!(v["freed_bytes"], 300_000);
    assert!(!path.exists());
    let o = run(engine(&cache, &hub).args(["rm", "hf:org/tiny:Q4_K_M"]));
    assert_eq!(o.status.code(), Some(2));
    let _ = std::fs::remove_dir_all(&dir);
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn get(port: u16, path: &str) -> Option<(u16, String)> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let mut buf = String::new();
    s.read_to_string(&mut buf).ok()?;
    let code = buf.split_whitespace().nth(1)?.parse().ok()?;
    Some((
        code,
        buf.split("\r\n\r\n").nth(1).unwrap_or_default().to_string(),
    ))
}

#[test]
fn serve_resolves_refs_and_refuses_uncached_ones() {
    let dir = tmp("serve");
    let cache = dir.join("cache");
    let (hub, cdn, _) = repo();
    let cfg = dir.join("refuse.toml");
    std::fs::write(
        &cfg,
        "[[model]]\nid = \"tiny\"\npath = \"hf:org/tiny:Q4_K_M\"\n[server]\npreload = false\n",
    )
    .unwrap();
    let o = run(engine(&cache, &hub).args(["serve", "--config"]).arg(&cfg));
    assert_eq!(
        o.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(String::from_utf8_lossy(&o.stderr).contains("konyok pull hf:org/tiny:Q4_K_M"));
    assert!(cdn.log().is_empty());

    json(&run(engine(&cache, &hub).args(["pull", "hf:org/tiny:Q8_0"])));
    let port = free_port();
    let cfg = dir.join("serve.toml");
    std::fs::write(
        &cfg,
        format!(
            "[[model]]\nid = \"tiny\"\npath = \"hf:org/tiny:Q4_K_M\"\n[server]\npreload = false\n\
             [[listener]]\nbind = \"127.0.0.1:{port}\"\n\
             [pull]\nauto_download = true\nserve_cached = true\n"
        ),
    )
    .unwrap();
    let mut child = engine(&cache, &hub)
        .args(["serve", "--config"])
        .arg(&cfg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    let models = loop {
        if let Some(r) = get(port, "/v1/models") {
            break r;
        }
        if t0.elapsed() > Duration::from_secs(60) {
            let _ = child.kill();
            panic!("server did not start");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let _ = child.kill();
    let _ = child.wait();
    assert_eq!(models.0, 200, "{}", models.1);
    assert!(models.1.contains("\"tiny\""), "{}", models.1);
    assert!(models.1.contains("hf:org/tiny:Q4_K_M"), "{}", models.1);
    assert!(models.1.contains("hf:org/tiny:Q8_0"), "{}", models.1);
    assert!(!cdn.hits("/cdn/").is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

/// `konyok serve <ref>` without a config file: the model is downloaded, then served under a short
/// name, and the start says how to use it.
#[test]
fn serve_downloads_and_serves_a_model_of_the_command_line() {
    let dir = tmp("serve-model");
    let cache = dir.join("cache");
    let (hub, files, _) = repo();
    let port = free_port();
    let said = dir.join("said");
    let mut child = engine(&cache, &hub)
        .args(["serve", "hf:org/tiny:Q4_K_M", "--device", "flex"])
        .args(["--ctx", "8192"])
        .args(["--bind", &format!("127.0.0.1:{port}")])
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&said).unwrap())
        .spawn()
        .unwrap();
    let started = Instant::now();
    let models = loop {
        let answer = get(port, "/v1/models");
        if answer.is_some() || started.elapsed() > Duration::from_secs(60) {
            break answer;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let _ = child.kill();
    let _ = child.wait();
    let said = std::fs::read_to_string(&said).unwrap();
    let (code, body) = models.unwrap_or_else(|| panic!("server did not start: {said}"));
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("\"tiny\""), "{body}");
    assert!(body.contains("hf:org/tiny:Q4_K_M"), "{body}");
    assert!(body.contains("\"context_length\":8192"), "{body}");
    assert!(!files.hits("/cdn/").is_empty());
    assert!(said.contains("Serving tiny on flex"), "{said}");
    let line = format!("curl http://127.0.0.1:{port}/v1/chat/completions");
    assert!(said.contains(&line), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn serve_wants_models_or_a_file() {
    let dir = tmp("serve-args");
    let (hub, files, _) = repo();
    let refused = |args: &[&str]| {
        let output = run(engine(&dir, &hub).arg("serve").args(args));
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let example = "konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0";
    assert!(refused(&[]).contains(example));
    assert!(refused(&["no/such/model"]).contains(example));
    let both = refused(&["hf:org/tiny:Q4_K_M", "--config", "serve.toml"]);
    assert!(both.contains("--config"), "{both}");
    let device = refused(&["--device", "flex", "--config", "serve.toml"]);
    assert!(device.contains("--device"), "{device}");
    let context = refused(&["--ctx", "8192", "--config", "serve.toml"]);
    assert!(context.contains("--ctx"), "{context}");
    let open = refused(&["hf:org/tiny:Q4_K_M", "--bind", "0.0.0.0:0"]);
    assert!(open.contains("insecure_open"), "{open}");
    assert!(files.log().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
