// SPDX-License-Identifier: Apache-2.0

//! `konyok serve --bind` end to end (the real program): `--bind` beside a `[[listener]]` of the
//! config is refused before a model loads or a port opens (exit 2, the message names both), and
//! alone on a config without a listener the server answers `/health` on that address.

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

fn get(port: u16, path: &str) -> Option<(u16, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .ok()?;
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let mut buffer = String::new();
    stream.read_to_string(&mut buffer).ok()?;
    let code = buffer.split_whitespace().nth(1)?.parse().ok()?;
    Some((code, buffer))
}

const BASE: &str = "memory_policy = \"refuse\"\n[budgets_mib]\nhost = 1024\n";

/// A serve config of `body` over the base settings in `dir`; returns its path.
fn write_serve_file(dir: &std::path::Path, body: &str) -> std::path::PathBuf {
    let file = dir.join("serve.toml");
    std::fs::write(&file, format!("{BASE}{body}")).unwrap();
    file
}

#[test]
fn bind_beside_a_listener_is_refused() {
    let dir =
        konyok_testkit::tiny::temp_root().join(format!("konyok-serve-bind-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let listener_port = free_port();
    let bind_port = free_port();
    let path = write_serve_file(
        &dir,
        &format!("[[listener]]\nbind = \"127.0.0.1:{listener_port}\"\n"),
    );
    let mut child = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .env_clear()
        .args(["serve", "--config"])
        .arg(&path)
        .args(["--bind", &format!("127.0.0.1:{bind_port}")])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "the program did not exit within 20 s"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("--bind"), "{stderr}");
    assert!(stderr.contains("[[listener]]"), "{stderr}");
}

#[test]
fn bind_alone_still_works() {
    let dir = konyok_testkit::tiny::temp_root()
        .join(format!("konyok-serve-bind-alone-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let port = free_port();
    let path = write_serve_file(&dir, "");
    let mut child = Command::new(env!("CARGO_BIN_EXE_konyok"))
        .env_clear()
        .args(["serve", "--config"])
        .arg(&path)
        .args(["--bind", &format!("127.0.0.1:{port}")])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = Instant::now();
    let health = loop {
        if let Some(answer) = get(port, "/health") {
            break answer;
        }
        let ended = child.try_wait().unwrap();
        assert!(ended.is_none(), "the server ended: {ended:?}");
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "server did not start"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(health.0, 200, "{}", health.1);
}
