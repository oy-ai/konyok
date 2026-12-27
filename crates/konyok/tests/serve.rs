// SPDX-License-Identifier: Apache-2.0

//! `konyok serve --config` end to end (task server): the real binary starts from a config with
//! a bearer-protected listener, answers `/health` (exempt), `/v1/models` and `/status`, refuses a
//! wrong bearer, and exits 0 on SIGTERM (graceful shutdown).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn get(port: u16, path: &str, bearer: Option<&str>) -> Option<(u16, String)> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
    let auth = bearer
        .map(|b| format!("Authorization: Bearer {b}\r\n"))
        .unwrap_or_default();
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Connection: close\r\n\r\n"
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
fn serve_starts_answers_and_shuts_down_gracefully() {
    let dir = std::env::temp_dir().join(format!("konyok-engine-serve-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let port = free_port();
    std::fs::write(dir.join("key"), "k3y\n").unwrap();
    let cfg = dir.join("serve.toml");
    std::fs::write(
        &cfg,
        format!(
            "memory_policy = \"refuse\"\n[budgets_mib]\nhost = 1024\n[server]\nshutdown_grace_s = 5\n\
             [[listener]]\nbind = \"127.0.0.1:{port}\"\nbearer_file = \"{}\"\n",
            dir.join("key").display()
        ),
    )
    .unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .args(["serve", "--config"])
        .arg(&cfg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    let health = loop {
        if let Some(r) = get(port, "/health", None) {
            break r;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "server did not start"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(health.0, 200, "{}", health.1);
    assert!(health.1.contains("\"status\":\"ok\""), "{}", health.1);
    assert_eq!(get(port, "/v1/models", None).unwrap().0, 401);
    assert_eq!(get(port, "/v1/models", Some("nope")).unwrap().0, 401);
    let (code, body) = get(port, "/v1/models", Some("k3y")).unwrap();
    assert_eq!((code, body.contains("\"data\"")), (200, true), "{body}");
    let (code, body) = get(port, "/status", Some("k3y")).unwrap();
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("\"memory_policy\":\"refuse\""), "{body}");

    let st = Command::new("sh")
        .arg("-c")
        .arg(format!("kill -TERM {}", child.id()))
        .status()
        .unwrap();
    assert!(st.success());
    let t0 = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if t0.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            panic!("no graceful exit after SIGTERM");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "{status:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A `konyok serve` of `body` on a free port, killed when dropped.
struct Served {
    child: std::process::Child,
    port: u16,
    dir: std::path::PathBuf,
}

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The command `konyok <flags> <command> --config <file with body>` in an environment of `env` only.
fn with_file(
    body: &str,
    env: &[(&str, &str)],
    flags: &[&str],
    command: &[&str],
) -> (Command, u16, std::path::PathBuf) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let number = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = format!("konyok-serve-engine-{}-{number}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let port = free_port();
    let file = dir.join("serve.toml");
    let base = "memory_policy = \"refuse\"\n[budgets_mib]\nhost = 1024\n";
    let listener = format!("[[listener]]\nbind = \"127.0.0.1:{port}\"\n");
    std::fs::write(&file, format!("{base}{body}{listener}")).unwrap();
    let mut konyok = Command::new(env!("CARGO_BIN_EXE_konyok"));
    konyok.env_clear().envs(env.iter().copied());
    konyok.args(flags).args(command).arg("--config").arg(&file);
    (konyok, port, dir)
}

/// The `/status` of a running server of `body`.
fn status(body: &str, env: &[(&str, &str)], flags: &[&str]) -> serde_json::Value {
    let (mut konyok, port, dir) = with_file(body, env, flags, &["serve"]);
    let child = konyok
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut served = Served { child, port, dir };
    let start = Instant::now();
    let (code, status) = loop {
        if let Some(answer) = get(served.port, "/status", None) {
            break answer;
        }
        let ended = served.child.try_wait().unwrap();
        assert!(ended.is_none(), "the server ended: {ended:?}\n{body}");
        assert!(start.elapsed() < Duration::from_secs(60), "no server");
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(code, 200, "{status}");
    serde_json::from_str(&status).unwrap()
}

/// The `engine_config.values` a running server of `body` answers in `/status`, after checking that
/// `config show` prints the same values and sources for the same file, environment and flags.
fn effective(body: &str, env: &[(&str, &str)], flags: &[&str]) -> serde_json::Value {
    let values = status(body, env, flags)["engine_config"]["values"].clone();
    let (mut konyok, _, dir) = with_file(body, env, flags, &["config", "show"]);
    let shown = konyok.output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(shown.status.success(), "{shown:?}");
    let shown = String::from_utf8(shown.stdout).unwrap();
    for (path, field) in values.as_object().unwrap() {
        let source = field["source"].as_str().unwrap();
        let line = format!("{path} {} {source}", field["value"]);
        assert!(
            shown.lines().any(|l| l == line),
            "`{line}` not in:\n{shown}"
        );
    }
    let set = shown.lines().filter(|l| !l.ends_with(" default")).count();
    let from_status = values.as_object().unwrap().values();
    let set_in_status = from_status.filter(|field| field["source"] != "default");
    assert_eq!(set, set_in_status.count(), "{values}\n{shown}");
    values
}

fn field(value: impl Into<serde_json::Value>, source: &str) -> serde_json::Value {
    serde_json::json!({"value": value.into(), "source": source})
}

const ENGINE: &str = "[engine]\nnumerics = \"exact\"\n[engine.tune]\nreps = 4\n\
                      [engine.pull]\nollama_registry = \"https://user:password@localhost/v2\"\n";

#[test]
fn a_server_uses_the_engine_table_of_its_file() {
    let values = effective("", &[], &[]);
    assert_eq!(values["numerics"], field("default", "default"));
    assert_eq!(values["spec.mode"], field("ngram", "command"));

    let values = effective(ENGINE, &[], &[]);
    assert_eq!(values["numerics"], field("exact", "file"));
    assert_eq!(values["tune.reps"], field(4, "file"));
    let registry = field("https://***@localhost/v2", "file");
    assert_eq!(values["pull.ollama_registry"], registry);
}

#[test]
fn the_environment_wins_over_the_file_and_the_command_line_over_both() {
    let env = [("KONYOK__NUMERICS", "fast"), ("KONYOK_TUNE_REPS", "6")];
    let values = effective(ENGINE, &env, &[]);
    assert_eq!(values["numerics"], field("fast", "env"));
    assert_eq!(values["tune.reps"], field(6, "KONYOK_TUNE_REPS"));

    let flags = ["--engine", "numerics=default", "--spec", "mode=off"];
    let values = effective(ENGINE, &env, &flags);
    assert_eq!(values["numerics"], field("default", "cli"));
    assert_eq!(values["tune.reps"], field(6, "KONYOK_TUNE_REPS"));
    assert_eq!(values["spec.mode"], field("off", "cli"));
}

/// `/status` states what each model drafts from on its device: its own head unless the row, the
/// file, the environment or the command line says otherwise; `off` wins on either side. A model with
/// exact products drafts only when one of them says so.
#[test]
fn device_drafts_are_on_until_a_layer_switches_them_off() {
    let row = |id: &str, extra: &str| {
        format!(
            "[[model]]\nid = \"{id}\"\npath = \"/nonexistent/{id}.gguf\"\n\
             [model.options.extra]\n{extra}\n"
        )
    };
    let rows = [
        row("plain", ""),
        row("on", "drafter = \"model\""),
        row("off", "drafter = \"none\"\nmtp = true"),
        row("lookup", "drafter = \"ngram\""),
        row("exact", "fast = false"),
        row("exact-on", "fast = false\nmtp = true"),
    ]
    .concat();
    let file = "[engine.spec]\nmode = \"mtp\"\n";
    let exact = "[engine]\nnumerics = \"exact\"\n";
    let on: &[(&str, &str)] = &[("KONYOK__SPEC__MODE", "mtp")];
    let off: &[(&str, &str)] = &[("KONYOK__SPEC__MODE", "off")];
    for (engine, env, flags, want) in [
        (
            "",
            &[][..],
            &[][..],
            ["model", "model", "none", "ngram", "none", "model"],
        ),
        (
            exact,
            &[],
            &[],
            ["none", "model", "none", "ngram", "none", "model"],
        ),
        (
            file,
            &[],
            &[],
            ["model", "model", "none", "ngram", "model", "model"],
        ),
        (
            "",
            on,
            &[],
            ["model", "model", "none", "ngram", "model", "model"],
        ),
        (file, off, &[], ["none"; 6]),
        (
            "",
            off,
            &["--spec", "mode=mtp"],
            ["model", "model", "none", "ngram", "model", "model"],
        ),
    ] {
        let models = status(&format!("{engine}{rows}"), env, flags)["models"].clone();
        let drafts: Vec<&serde_json::Value> = models
            .as_array()
            .unwrap()
            .iter()
            .map(|model| &model["device_drafts"])
            .collect();
        assert_eq!(drafts, want, "{engine:?} {env:?} {flags:?}");
    }
}

#[test]
fn a_server_uses_the_metal_table_of_its_file() {
    let precision = "[metal]\nprecision = \"exact\"\n";
    let values = effective(precision, &[], &[]);
    assert_eq!(values["numerics"], field("exact", "file"));
    assert_eq!(values["quant.gemm.tops"], field("hilo", "file"));

    let prefill = "[metal]\nprefill_gemm = \"int8\"\n";
    let values = effective(prefill, &[], &[]);
    assert_eq!(values["numerics"], field("default", "default"));
    assert_eq!(values["quant.gemm.tops"], field("int8", "file"));

    let env = [("KONYOK_QGEMM_TOPS", "half")];
    let values = effective(prefill, &env, &[]);
    assert_eq!(
        values["quant.gemm.tops"],
        field("half", "KONYOK_QGEMM_TOPS")
    );
    let values = effective(prefill, &env, &["--prefill-gemm", "hilo"]);
    assert_eq!(values["quant.gemm.tops"], field("hilo", "cli"));
}

#[test]
fn a_server_does_not_start_with_an_engine_table_it_cannot_use() {
    for (body, named) in [
        ("[engine]\nnumeric = \"exact\"\n", "closest: numerics"),
        ("[engine]\nnumerics = \"exakt\"\n", "exakt"),
        ("[engine.tune]\nreps = 100000\n", "tune.reps"),
        ("[engine.quant.gemm]\ntops = \"f16\"\n", "f16"),
        ("[metal]\nprecisoin = \"exact\"\n", "precisoin"),
    ] {
        for command in [&["serve"][..], &["config", "show"], &["config", "check"]] {
            let (mut konyok, _, dir) = with_file(body, &[], &[], command);
            let ended = konyok.output().unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            let error = String::from_utf8(ended.stderr).unwrap();
            assert!(!ended.status.success(), "{command:?} {body}: {error}");
            assert!(
                error.contains(named) && error.contains("serve.toml"),
                "{command:?} {body}: {error}"
            );
        }
    }
}
