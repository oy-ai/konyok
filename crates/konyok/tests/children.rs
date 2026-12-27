// SPDX-License-Identifier: Apache-2.0

//! Supervised upstream children never outlive the front door (task server, addendum E3): the
//! real binary starts with a preloaded `kind = "process"` child (a second `konyok serve` on
//! `${PORT}`, so no other program is needed), then the parent is stopped with SIGTERM (graceful:
//! the registry stops the child's group) or SIGKILL (no cleanup of its own: the child's death
//! watch stops it). Either way no process of the child's group survives.

#![cfg(unix)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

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

/// Whether process `pid` (or, negative, any process of group `-pid`) exists.
fn alive(pid: i64) -> bool {
    Command::new("/bin/kill")
        .args(["-0", "--", &pid.to_string()])
        .stderr(Stdio::null())
        .status()
        .unwrap()
        .success()
}

struct Setup {
    dir: PathBuf,
    port: u16,
    parent: Child,
}

impl Drop for Setup {
    fn drop(&mut self) {
        let _ = self.parent.kill();
        let _ = self.parent.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn start(tag: &str) -> Setup {
    let exe = env!("CARGO_BIN_EXE_konyok");
    let dir = std::env::temp_dir().join(format!("konyok-children-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let child_cfg = dir.join("child.toml");
    std::fs::write(
        &child_cfg,
        "memory_policy = \"refuse\"\n[budgets_mib]\nhost = 64\n",
    )
    .unwrap();
    let port = free_port();
    let cfg = dir.join("serve.toml");
    std::fs::write(
        &cfg,
        format!(
            "memory_policy = \"refuse\"\n[budgets_mib]\nhost = 1024\n[server]\npreload = true\nshutdown_grace_s = 2\n\
             [[model]]\nid = \"kid\"\nttl_s = 0\npreload = true\nmem_estimate_mib = 16\n\
             [model.upstream]\nkind = \"process\"\nstop_grace_s = 3\n\
             cmd = \"{exe} serve --config {} --bind 127.0.0.1:${{PORT}}\"\n\
             [[listener]]\nbind = \"127.0.0.1:{port}\"\n",
            child_cfg.display()
        ),
    )
    .unwrap();
    let parent = Command::new(exe)
        .args(["serve", "--config"])
        .arg(&cfg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    Setup { dir, port, parent }
}

/// The child's pid, once `/running` lists it ready.
fn child_pid(s: &Setup) -> i64 {
    let t0 = Instant::now();
    loop {
        if let Some((200, body)) = get(s.port, "/running")
            && body.contains("\"kid\"")
            && body.contains("ready")
        {
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(60),
            "the child never became ready"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    let out = Command::new("/usr/bin/pgrep")
        .args(["-f", &format!("{}", s.dir.join("child.toml").display())])
        .output()
        .unwrap();
    let pids: Vec<i64> = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .filter_map(|p| p.parse().ok())
        .collect();
    assert_eq!(pids.len(), 1, "children: {pids:?}");
    pids[0]
}

fn gone_within(pid: i64, d: Duration) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < d {
        if !alive(pid) && !alive(-pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

fn wait_exit(c: &mut Child, d: Duration) {
    let t0 = Instant::now();
    while t0.elapsed() < d {
        if c.try_wait().unwrap().is_some() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the parent did not exit");
}

fn signal(pid: u32, sig: &str) {
    assert!(
        Command::new("/bin/kill")
            .args([sig, &pid.to_string()])
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn children_die_with_a_terminated_parent() {
    let mut s = start("term");
    let kid = child_pid(&s);
    assert!(alive(kid));
    signal(s.parent.id(), "-TERM");
    wait_exit(&mut s.parent, Duration::from_secs(30));
    assert!(
        gone_within(kid, Duration::from_secs(5)),
        "child {kid} survived SIGTERM of its parent"
    );
}

#[test]
fn children_die_with_a_killed_parent() {
    let mut s = start("kill");
    let kid = child_pid(&s);
    assert!(alive(kid));
    signal(s.parent.id(), "-KILL");
    wait_exit(&mut s.parent, Duration::from_secs(10));
    assert!(
        gone_within(kid, Duration::from_secs(10)),
        "child {kid} survived SIGKILL of its parent"
    );
}
