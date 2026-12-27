// SPDX-License-Identifier: Apache-2.0

//! llama-swap's request activity (`GET /api/metrics/activity`), kept in memory: one row per
//! inference request (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
//! `/v1/audio/speech`), whether the engine generated it or relayed it to a supervised child or a
//! router peer.
//!
//! Why it exists: a routing facade in front of the engine (an `inference@1` client)
//! reads `/api/metrics/activity?limit=50` and lets non-public zones through only
//! when the rows say no request body is being captured: no rows = `unknown` = refused. konyok
//! captures a request or reply body only under [`capture`] consent (opt-in, default off), so a
//! row carries `has_capture: false` unless that request was captured, and the ring starts with
//! one `startup` row so a freshly (re)started engine does not read as `unknown`.
//!
//! What a row holds, and nothing else: timestamp, the configured model id the name resolved to
//! (never the client's string when it does not resolve), task, route, request path, response
//! status and content type, token counts and rates (read from the reply's `usage` / `timings`,
//! which are parsed in passing and dropped), duration, `has_capture`. No prompt, reply, header or
//! client address is stored; a captured request's body goes to its JSONL shard ([`capture`]).

use crate::AppState;
use crate::observed::{Observer, Polled, observed};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, Method, header};
use axum::middleware::Next;
use axum::response::Response;
use konyok_runtime::UpstreamSpec;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Rows kept when `[server] activity_rows` is not set (llama-swap's `metricsMaxInMemory`).
pub const DEFAULT_ROWS: usize = 1000;
/// Largest JSON reply read for its `usage` (bigger: token counts stay -1).
const JSON_CAP: usize = 2 << 20;
/// Longest SSE line read for its `usage` / `timings`.
const LINE_CAP: usize = 256 << 10;

/// Token counts of one request; -1 = not reported (llama-swap's convention).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Tokens {
    pub cache_tokens: i64,
    pub draft_tokens: i64,
    pub draft_acc_tokens: i64,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub reasoning_tokens: i64,
    pub prompt_per_second: f64,
    pub tokens_per_second: f64,
}

impl Default for Tokens {
    fn default() -> Self {
        Tokens {
            cache_tokens: -1,
            draft_tokens: -1,
            draft_acc_tokens: -1,
            input_tokens: -1,
            output_tokens: -1,
            reasoning_tokens: -1,
            prompt_per_second: -1.0,
            tokens_per_second: -1.0,
        }
    }
}

/// One `/api/metrics/activity` row (llama-swap v271 field names; no `src`: the client address is
/// not kept).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub id: u64,
    pub timestamp: String,
    pub model: String,
    pub task: String,
    /// `local` (generated here or by a child process of this engine) | `peer` (a router peer).
    pub route: String,
    pub req_path: String,
    pub resp_content_type: String,
    pub resp_status_code: u16,
    pub tokens: Tokens,
    pub duration_ms: u64,
    /// True only when this request was captured under [`crate::capture`] consent.
    pub has_capture: bool,
    pub metadata: Value,
}

/// The ring of the last rows.
#[derive(Debug)]
pub struct Activity {
    rows: Mutex<VecDeque<Row>>,
    cap: usize,
    next_id: AtomicU64,
    /// `readySince` per model for `/api/events` (when this process first saw it ready).
    ready_since: Mutex<HashMap<String, String>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Activity {
    /// A ring of `cap` rows (at least 1) holding the `startup` row.
    pub fn new(cap: usize) -> Activity {
        let a = Activity {
            rows: Mutex::new(VecDeque::new()),
            cap: cap.max(1),
            next_id: AtomicU64::new(1),
            ready_since: Mutex::new(HashMap::new()),
        };
        a.push(Row {
            id: 0,
            timestamp: rfc3339(SystemTime::now()),
            model: String::new(),
            task: "startup".into(),
            route: "local".into(),
            req_path: String::new(),
            resp_content_type: String::new(),
            resp_status_code: 200,
            tokens: Tokens::default(),
            duration_ms: 0,
            has_capture: false,
            metadata: serde_json::json!({}),
        });
        a
    }

    /// Append `row` (its id is assigned here, its `has_capture` kept as the caller set it),
    /// dropping the oldest past the cap.
    pub fn push(&self, mut row: Row) {
        row.id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut rows = lock(&self.rows);
        rows.push_back(row);
        while rows.len() > self.cap {
            rows.pop_front();
        }
    }

    /// llama-swap's `GET /api/metrics/activity` body: newest first, `limit` per page (1-based
    /// `page`). `captures` is an hh extension: `"on"` when any row carries `has_capture: true`,
    /// `"off"` otherwise.
    pub fn page(&self, page: usize, limit: usize) -> Value {
        let rows = lock(&self.rows);
        let total = rows.len();
        let limit = limit.max(1);
        let page = page.max(1);
        let data: Vec<&Row> = rows
            .iter()
            .rev()
            .skip((page - 1).saturating_mul(limit))
            .take(limit)
            .collect();
        let captures = data.iter().any(|row| row.has_capture);
        serde_json::json!({
            "data": data,
            "page": page,
            "limit": limit,
            "total": total,
            "total_pages": total.div_ceil(limit),
            "captures": if captures { "on" } else { "off" },
        })
    }

    /// `readySince` of `id` given its current readiness: the first time it was seen ready, kept
    /// while it stays ready.
    pub fn ready_since(&self, id: &str, ready: bool) -> Option<String> {
        let mut m = lock(&self.ready_since);
        if !ready {
            m.remove(id);
            return None;
        }
        Some(
            m.entry(id.to_string())
                .or_insert_with(|| rfc3339(SystemTime::now()))
                .clone(),
        )
    }
}

/// `t` as RFC 3339 UTC, seconds resolution (`2026-12-02T21:31:10Z`); the date is H. Hinnant's
/// `civil_from_days`.
pub fn rfc3339(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = i64::try_from(secs / 86_400).unwrap_or(0);
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// Reads `usage` / `timings` out of a reply as it passes: SSE line by line, JSON once at the end.
/// Holds at most one SSE line or `JSON_CAP` bytes; keeps only the numbers.
#[derive(Debug)]
pub struct Sniffer {
    kind: SniffKind,
    buf: Vec<u8>,
    /// SSE: the current line overflowed, skip to its end. JSON: too big, give up.
    skip: bool,
    pub tokens: Tokens,
    /// The status code of the `error` object that ended the stream.
    pub failed: Option<u16>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SniffKind {
    Sse,
    Json,
    None,
}

impl Sniffer {
    pub fn new(content_type: &str) -> Sniffer {
        let ct = content_type.to_ascii_lowercase();
        let kind = if ct.starts_with("text/event-stream") {
            SniffKind::Sse
        } else if ct.starts_with("application/json") {
            SniffKind::Json
        } else {
            SniffKind::None
        };
        Sniffer {
            kind,
            buf: Vec::new(),
            skip: false,
            tokens: Tokens::default(),
            failed: None,
        }
    }

    pub fn push(&mut self, d: &[u8]) {
        match self.kind {
            SniffKind::None => {}
            SniffKind::Json => {
                if self.skip {
                    return;
                }
                if self.buf.len() + d.len() > JSON_CAP {
                    self.skip = true;
                    self.buf = Vec::new();
                } else {
                    self.buf.extend_from_slice(d);
                }
            }
            SniffKind::Sse => {
                let mut rest = d;
                while let Some(nl) = rest.iter().position(|&b| b == b'\n') {
                    let (line, tail) = rest.split_at(nl);
                    rest = &tail[1..];
                    if self.skip {
                        self.skip = false;
                        self.buf.clear();
                        continue;
                    }
                    if self.buf.is_empty() {
                        self.line(line);
                    } else {
                        let mut full = std::mem::take(&mut self.buf);
                        full.extend_from_slice(line);
                        self.line(&full);
                    }
                }
                if !self.skip {
                    if self.buf.len() + rest.len() > LINE_CAP {
                        self.skip = true;
                        self.buf.clear();
                    } else {
                        self.buf.extend_from_slice(rest);
                    }
                }
            }
        }
    }

    fn line(&mut self, line: &[u8]) {
        let Some(data) = line.strip_prefix(b"data:") else {
            return;
        };
        let data = data.trim_ascii_start();
        if data.starts_with(b"{\"error\"") {
            let error = serde_json::from_slice::<Value>(data).unwrap_or_default();
            let code = error.pointer("/error/code").and_then(Value::as_u64);
            self.failed = code.and_then(|code| u16::try_from(code).ok()).or(Some(500));
            return;
        }
        if !contains(data, b"\"usage\"") && !contains(data, b"\"timings\"") {
            return;
        }
        if let Ok(v) = serde_json::from_slice::<Value>(data) {
            self.apply(&v);
        }
    }

    /// The reply ended: read a JSON body.
    pub fn finish(&mut self) {
        if self.kind == SniffKind::Json
            && !self.skip
            && let Ok(v) = serde_json::from_slice::<Value>(&self.buf)
        {
            self.apply(&v);
        }
        self.buf = Vec::new();
    }

    fn apply(&mut self, v: &Value) {
        let int = |v: Option<&Value>| v.and_then(Value::as_i64);
        let t = &mut self.tokens;
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            if let Some(n) = int(u.get("prompt_tokens")) {
                t.input_tokens = n;
            }
            if let Some(n) = int(u.get("completion_tokens")) {
                t.output_tokens = n;
            }
            if let Some(n) = int(u.pointer("/prompt_tokens_details/cached_tokens")) {
                t.cache_tokens = n;
            }
            if let Some(n) = int(u.pointer("/completion_tokens_details/reasoning_tokens")) {
                t.reasoning_tokens = n;
            }
        }
        if let Some(tm) = v.get("timings").filter(|u| u.is_object()) {
            if let Some(n) = int(tm.get("cache_n")) {
                t.cache_tokens = n;
            }
            if t.input_tokens < 0
                && let Some(n) = int(tm.get("prompt_n"))
            {
                t.input_tokens = n + t.cache_tokens.max(0);
            }
            if t.output_tokens < 0
                && let Some(n) = int(tm.get("predicted_n"))
            {
                t.output_tokens = n;
            }
            if let Some(n) = int(tm.get("draft_n")) {
                t.draft_tokens = n;
            }
            if let Some(n) = int(tm.get("draft_n_accepted")) {
                t.draft_acc_tokens = n;
            }
            if let Some(x) = tm.get("prompt_per_second").and_then(Value::as_f64) {
                t.prompt_per_second = x;
            }
            if let Some(x) = tm.get("predicted_per_second").and_then(Value::as_f64) {
                t.tokens_per_second = x;
            }
        }
    }
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// Paths recorded, and their llama-swap `task`.
fn task_of(path: &str) -> Option<&'static str> {
    Some(match path {
        "/v1/chat/completions" => "chat",
        "/v1/completions" => "completions",
        "/v1/embeddings" => "embeddings",
        "/v1/audio/speech" => "speech",
        "/v1/audio/transcriptions" => "transcriptions",
        _ => return None,
    })
}

#[derive(Deserialize)]
struct ModelOnly {
    #[serde(default)]
    model: Option<Value>,
}

/// Middleware on the inference routes: note what the request asked for, let it run, record the row
/// when the reply body has ended (or was dropped: the client went away). The row keeps the configured
/// id the requested name resolves to, never the client's own string.
pub async fn record(State(state): State<AppState>, req: Request, next: Next) -> Response {
    let Some(task) = (req.method() == Method::POST)
        .then(|| task_of(req.uri().path()))
        .flatten()
    else {
        return next.run(req).await;
    };
    let started = Instant::now();
    let timestamp = rfc3339(SystemTime::now());
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    let limit = usize::try_from(state.engine.options.max_body_mib.saturating_mul(1 << 20))
        .unwrap_or(usize::MAX);
    let bytes = match axum::body::to_bytes(body, limit).await {
        Ok(b) => b,
        Err(_) => {
            return crate::llamaswap::envelope(
                axum::http::StatusCode::PAYLOAD_TOO_LARGE,
                "request body too large",
            );
        }
    };
    let (model, route) = serde_json::from_slice::<ModelOnly>(&bytes)
        .ok()
        .and_then(|m| match m.model {
            Some(Value::String(s)) => Some(s),
            _ => None,
        })
        .or_else(|| match state.registry.config.models.as_slice() {
            [one] => Some(one.id.clone()),
            _ => None,
        })
        .and_then(|name| {
            let (e, _) = state.registry.resolve(&name).ok()?;
            let route = match e.upstream {
                Some(UpstreamSpec::Peer(_)) => "peer",
                _ => "local",
            };
            Some((e.id.clone(), route))
        })
        .unwrap_or_else(|| (String::new(), "local"));
    let captured = state.capture.record_request(&model, &bytes, &parts.headers);
    let resp = next
        .run(Request::from_parts(parts, Body::from(bytes)))
        .await;
    let ctype = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v: &HeaderValue| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let row = Row {
        id: 0,
        timestamp,
        model,
        task: task.into(),
        route: route.into(),
        req_path: path,
        resp_content_type: ctype.clone(),
        resp_status_code: resp.status().as_u16(),
        tokens: Tokens::default(),
        duration_ms: 0,
        has_capture: captured,
        metadata: serde_json::json!({}),
    };
    let (parts, body) = resp.into_parts();
    let record = Record(Some(Pending {
        activity: state.engine.activity.clone(),
        row,
        sniff: Sniffer::new(&ctype),
        started,
    }));
    Response::from_parts(parts, observed(body, record))
}

/// A row waiting for its reply to end.
struct Pending {
    activity: Arc<Activity>,
    row: Row,
    sniff: Sniffer,
    started: Instant,
}

impl Pending {
    fn done(mut self) {
        self.sniff.finish();
        self.row.tokens = self.sniff.tokens;
        if let Some(code) = self.sniff.failed {
            self.row.resp_status_code = code;
        }
        self.row.duration_ms =
            u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.activity.push(self.row);
    }
}

/// Records the row when the reply body ends or is dropped.
struct Record(Option<Pending>);

impl Observer for Record {
    fn see(&mut self, _context: &mut Context<'_>, polled: &Polled) -> Result<(), axum::Error> {
        match polled {
            Poll::Ready(Some(Ok(f))) => {
                if let (Some(d), Some(p)) = (f.data_ref(), self.0.as_mut()) {
                    p.sniff.push(d);
                }
            }
            Poll::Ready(None | Some(Err(_))) => {
                if let Some(p) = self.0.take() {
                    p.done();
                }
            }
            Poll::Pending => {}
        }
        Ok(())
    }
}

impl Drop for Record {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            p.done();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_that_ended_in_an_error_is_noted() {
        let mut sniffer = Sniffer::new("text/event-stream");
        sniffer.push(b"data: {\"choices\":[{\"text\":\"{\\\"error\\\"\"}]}\n\n");
        assert_eq!(sniffer.failed, None);
        sniffer.push(b"data: {\"error\":{\"code\":503,\"message\":\"x\"}}\n\n");
        assert_eq!(sniffer.failed, Some(503));
    }

    #[test]
    fn rfc3339_of_known_instants() {
        assert_eq!(rfc3339(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        let t = UNIX_EPOCH + std::time::Duration::from_secs(1_796_247_070);
        assert_eq!(rfc3339(t), "2026-12-02T21:31:10Z");
        let leap = UNIX_EPOCH + std::time::Duration::from_secs(951_782_400);
        assert_eq!(rfc3339(leap), "2000-02-29T00:00:00Z");
    }

    #[test]
    fn ring_keeps_the_newest_and_starts_with_the_startup_row() {
        let a = Activity::new(3);
        let p = a.page(1, 50);
        assert_eq!(p["total"], 1);
        assert_eq!(p["data"][0]["task"], "startup");
        assert_eq!(p["data"][0]["has_capture"], false);
        for i in 0..5 {
            let mut r: Row = serde_json::from_value(p["data"][0].clone()).unwrap();
            r.task = format!("t{i}");
            r.has_capture = true;
            a.push(r);
        }
        let p = a.page(1, 2);
        assert_eq!(p["total"], 3);
        assert_eq!(p["total_pages"], 2);
        let tasks: Vec<&str> = p["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["task"].as_str().unwrap())
            .collect();
        assert_eq!(tasks, ["t4", "t3"]);
        assert_eq!(a.page(2, 2)["data"][0]["task"], "t2");
        assert!(a.page(3, 2)["data"].as_array().unwrap().is_empty());
        let page = a.page(1, 50);
        assert_eq!(page["captures"], "on");
        assert!(
            page["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["has_capture"] == true)
        );
    }

    #[test]
    fn sse_usage_split_across_pieces() {
        let mut s = Sniffer::new("text/event-stream");
        let ev = br#"data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":4}},"timings":{"prompt_per_second":100.5,"predicted_per_second":20.25,"draft_n":6,"draft_n_accepted":5}}"#;
        s.push(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
        let (a, b) = ev.split_at(40);
        s.push(a);
        s.push(b);
        s.push(b"\n\ndata: [DONE]\n\n");
        s.finish();
        let t = s.tokens;
        assert_eq!(
            (t.input_tokens, t.output_tokens, t.cache_tokens),
            (12, 3, 4)
        );
        assert_eq!((t.draft_tokens, t.draft_acc_tokens), (6, 5));
        assert!((t.prompt_per_second - 100.5).abs() < 1e-9);
        assert!((t.tokens_per_second - 20.25).abs() < 1e-9);
    }

    #[test]
    fn an_overlong_sse_line_is_skipped_not_buffered() {
        let mut s = Sniffer::new("text/event-stream");
        s.push(b"data: ");
        s.push(&vec![b'x'; LINE_CAP + 10]);
        assert!(s.buf.is_empty());
        s.push(b"\ndata: {\"usage\":{\"prompt_tokens\":2}}\n");
        assert_eq!(s.tokens.input_tokens, 2);
    }

    #[test]
    fn json_usage_and_timings_fallback() {
        let mut s = Sniffer::new("application/json; charset=utf-8");
        s.push(br#"{"choices":[],"timings":{"cache_n":3,"prompt_n":7,"predicted_n":9}}"#);
        s.finish();
        assert_eq!(
            (
                s.tokens.input_tokens,
                s.tokens.output_tokens,
                s.tokens.cache_tokens
            ),
            (10, 9, 3)
        );
        let mut big = Sniffer::new("application/json");
        big.push(&vec![b' '; JSON_CAP + 1]);
        big.finish();
        assert_eq!(big.tokens, Tokens::default());
        let mut wav = Sniffer::new("audio/wav");
        wav.push(b"RIFF....");
        wav.finish();
        assert_eq!(wav.tokens, Tokens::default());
    }
}
