// SPDX-License-Identifier: Apache-2.0

//! A fake llama.cpp server for supervised-upstream tests: no model, std only.
//!
//! A test binary re-executes itself as the child (`<test exe> <test name> --exact`) with
//! [`ENV_PORT`] set; that test calls [`serve_from_env`], which serves until the process is killed
//! (or [`ENV_EXIT_MS`] passes). Without the variable it returns at once, so the test is a no-op in
//! a normal run.
//!
//! * `GET /health`: 503 until [`ENV_READY_MS`] has passed, then 200;
//! * `POST /v1/chat/completions` / `/v1/completions`: an OpenAI-shaped reply whose content is
//!   `fake:<pid>`, `usage` (7 prompt + 2 completion tokens), `timings`, plus `echo` (the request
//!   body as received). A last message (or prompt)
//!   `sleep:<ms>` delays the reply; a client that goes away meanwhile counts as `aborted` and gets
//!   nothing (llama.cpp stops generating when its client disconnects);
//! * `"stream": true` with a last message `stream:<n>:<gap ms>`: an SSE reply (chunked) of `n`
//!   `data:` events `{"i": k, "pid"}` sent `gap` ms apart, then `data: [DONE]`; a client gone
//!   mid-stream counts as `aborted`;
//! * `POST /v1/embeddings`: one 2-d embedding, plus `echo`;
//! * `GET /slots`: `[{"id": 0, "is_processing": false}]`; `POST /slots/<id>?action=...`:
//!   `{"path", "echo"}` (llama-swap passthrough tests);
//! * anything else: 404.

use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Port to listen on (127.0.0.1).
pub const ENV_PORT: &str = "KONYOK_FAKE_UPSTREAM_PORT";
/// Milliseconds before `/health` answers 200 (default 0).
pub const ENV_READY_MS: &str = "KONYOK_FAKE_UPSTREAM_READY_MS";
/// Exit by itself after this many milliseconds (a crash stand-in).
pub const ENV_EXIT_MS: &str = "KONYOK_FAKE_UPSTREAM_EXIT_MS";

/// File the generation counters go to after every change: `{"executed", "aborted", "done"}`
/// (requests started, given up by the client before the reply, answered). Read it with
/// [`read_stats`].
pub const ENV_STATS: &str = "KONYOK_FAKE_UPSTREAM_STATS";

/// Generation counters (see [`ENV_STATS`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub executed: u64,
    pub aborted: u64,
    pub done: u64,
}

static STATS: Mutex<Stats> = Mutex::new(Stats {
    executed: 0,
    aborted: 0,
    done: 0,
});

fn bump(f: impl FnOnce(&mut Stats)) {
    let mut st = STATS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut st);
    let Some(path) = &crate::knobs::test::get().fake_stats else {
        return;
    };
    let text = serde_json::json!({"executed": st.executed, "aborted": st.aborted, "done": st.done})
        .to_string();
    let tmp = format!("{}.tmp", path.display());
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// The counters a fake upstream wrote to `path` (zeros before the first request).
pub fn read_stats(path: &std::path::Path) -> Stats {
    let v: serde_json::Value = std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let n = |k: &str| v.get(k).and_then(serde_json::Value::as_u64).unwrap_or(0);
    Stats {
        executed: n("executed"),
        aborted: n("aborted"),
        done: n("done"),
    }
}

/// Wait `d` for the reply, watching the connection: `false` when the client went away.
fn hold(s: &mut TcpStream, d: Duration) -> std::io::Result<bool> {
    let until = Instant::now() + d;
    let mut b = [0u8; 256];
    loop {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(true);
        }
        s.set_read_timeout(Some(left.min(Duration::from_millis(20))))?;
        match s.read(&mut b) {
            Ok(0) => return Ok(false),
            Ok(_) => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(_) => return Ok(false),
        }
    }
}

/// Serve when [`ENV_PORT`] is set (never returns then); else return `false`.
pub fn serve_from_env() -> bool {
    let Some(port) = crate::knobs::test::get().fake_port else {
        return false;
    };
    let t0 = Instant::now();
    let ready = crate::knobs::test::get()
        .fake_ready_ms
        .map(Duration::from_millis)
        .unwrap_or_default();
    if let Some(after) = crate::knobs::test::get()
        .fake_exit_ms
        .map(Duration::from_millis)
    {
        std::thread::spawn(move || {
            konyok_core::clock::pause(after);
            std::process::exit(3);
        });
    }
    let Ok(l) = TcpListener::bind(("127.0.0.1", port)) else {
        std::process::exit(2);
    };
    for conn in l.incoming().flatten() {
        std::thread::spawn(move || {
            let _ = handle(conn, t0.elapsed() >= ready);
        });
    }
    std::process::exit(0);
}

fn handle(mut s: TcpStream, ready: bool) -> std::io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut raw = Vec::new();
    let mut buf = [0u8; 8192];
    let (head_end, len) = loop {
        let n = s.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            let h = String::from_utf8_lossy(&raw[..at]).to_ascii_lowercase();
            let len = h
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            break (at + 4, len);
        }
    };
    while raw.len() < head_end + len {
        let n = s.read(&mut buf)?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
    }
    let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
    let body: serde_json::Value =
        serde_json::from_slice(&raw[head_end..]).unwrap_or(serde_json::Value::Null);
    let mut first = head.split_whitespace();
    let (method, path) = (first.next().unwrap_or(""), first.next().unwrap_or(""));
    let pid = std::process::id();
    if method == "POST" && matches!(path, "/v1/chat/completions" | "/v1/completions") {
        bump(|st| st.executed += 1);
        let last = body
            .get("messages")
            .and_then(|m| m.as_array()?.last()?.get("content")?.as_str())
            .or_else(|| body.get("prompt").and_then(serde_json::Value::as_str))
            .unwrap_or("");
        if body.get("stream").and_then(serde_json::Value::as_bool) == Some(true)
            && let Some(spec) = last.trim().strip_prefix("stream:")
        {
            let mut it = spec.split(':').map(|v| v.parse::<u64>().unwrap_or(0));
            let (n, gap) = (it.next().unwrap_or(1), it.next().unwrap_or(0));
            return stream_events(&mut s, n, Duration::from_millis(gap), pid);
        }
        if let Some(ms) = last
            .trim()
            .strip_prefix("sleep:")
            .and_then(|v| v.parse::<u64>().ok())
            && !hold(&mut s, Duration::from_millis(ms))?
        {
            bump(|st| st.aborted += 1);
            return Ok(());
        }
        bump(|st| st.done += 1);
    }
    let (code, reply) = match (method, path) {
        ("GET", "/health") if ready => (200, serde_json::json!({"status": "ok"})),
        ("GET", "/health") => (503, serde_json::json!({"error": "loading"})),
        ("POST", "/v1/chat/completions" | "/v1/completions") => (
            200,
            serde_json::json!({
                "object": "chat.completion", "model": body.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": format!("fake:{pid}")}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
                "timings": {"prompt_per_second": 70.0, "predicted_per_second": 20.0},
                "echo": body,
            }),
        ),
        ("POST", "/v1/embeddings") => (
            200,
            serde_json::json!({
                "object": "list", "model": body.get("model"),
                "data": [{"object": "embedding", "index": 0, "embedding": [0.25, 0.5]}],
                "echo": body,
            }),
        ),
        ("GET", "/slots") => (200, serde_json::json!([{"id": 0, "is_processing": false}])),
        ("POST", p) if p.starts_with("/slots/") => {
            (200, serde_json::json!({"path": p, "echo": body}))
        }
        _ => (404, serde_json::json!({"error": "not found"})),
    };
    let text = reply.to_string();
    write!(
        s,
        "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    )?;
    s.flush()
}

/// The SSE reply of a `stream:<n>:<gap>` request (chunked, one event per chunk).
fn stream_events(s: &mut TcpStream, n: u64, gap: Duration, pid: u32) -> std::io::Result<()> {
    let chunk = |s: &mut TcpStream, data: &str| -> std::io::Result<()> {
        write!(s, "{:x}\r\n{data}\r\n", data.len())?;
        s.flush()
    };
    write!(
        s,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    )?;
    s.flush()?;
    for i in 0..n {
        if i > 0 && !hold(s, gap)? {
            bump(|st| st.aborted += 1);
            return Ok(());
        }
        let ev = format!("data: {}\n\n", serde_json::json!({"i": i, "pid": pid}));
        if chunk(s, &ev).is_err() {
            bump(|st| st.aborted += 1);
            return Ok(());
        }
    }
    chunk(s, "data: [DONE]\n\n")?;
    write!(s, "0\r\n\r\n")?;
    s.flush()?;
    bump(|st| st.done += 1);
    Ok(())
}
