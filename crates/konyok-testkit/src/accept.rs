// SPDX-License-Identifier: Apache-2.0

//! Final acceptance (task integration): the definition-of-done checks that no single task owns,
//! derived from RAW recorded outputs only — HTTP transcripts written by
//! `tools/acceptance/l4/driver.py`, the Laya corpus replayed over the wire by
//! `tools/laya-golden/py/record_http.py`, dumps and job-runner results — never from a component's own
//! pass/fail claim. The `konyok-accept` binary (`src/bin/konyok-accept.rs`) runs these judges and assembles
//! the verification report.
//!
//! Every gate here is pre-registered in `tools/acceptance/README.md` (same ids); a check reports
//! what it saw (`detail`), so a failing gate says where and why.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// One recorded HTTP exchange (one line of a driver transcript).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Exchange {
    pub step: String,
    pub method: String,
    #[serde(default)]
    pub listener: String,
    pub path: String,
    #[serde(default)]
    pub request: Option<Value>,
    #[serde(default)]
    pub auth: Option<String>,
    #[serde(default)]
    pub stream: bool,
    /// `None` = no HTTP answer (connection or TLS handshake refused).
    #[serde(default)]
    pub status: Option<u16>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// The reply body as text (non-streaming replies).
    #[serde(default)]
    pub body: Option<String>,
    /// `data:` payloads of a streamed reply, in arrival order.
    #[serde(default)]
    pub events: Option<Vec<SseEvent>>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub latency_ms: f64,
    #[serde(default)]
    pub t_start: f64,
}

/// One server-sent event.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SseEvent {
    pub t_ms: f64,
    pub data: String,
}

impl Exchange {
    /// The body parsed as JSON (`Value::Null` when absent or not JSON).
    pub fn json(&self) -> Value {
        self.body
            .as_deref()
            .and_then(|b| serde_json::from_str(b).ok())
            .unwrap_or(Value::Null)
    }

    /// The streamed JSON chunks (without `[DONE]`) and whether the stream ended with `[DONE]`.
    pub fn chunks(&self) -> (Vec<Value>, bool) {
        let ev = self.events.as_deref().unwrap_or_default();
        let done = ev.last().is_some_and(|e| e.data == "[DONE]");
        let chunks = ev
            .iter()
            .filter(|e| e.data != "[DONE]")
            .filter_map(|e| serde_json::from_str(&e.data).ok())
            .collect();
        (chunks, done)
    }

    /// `choices[0]` of a non-streamed reply.
    pub fn choice(&self) -> Value {
        self.json()["choices"][0].clone()
    }
}

/// Read a transcript (JSON lines).
pub fn read_transcript(path: &Path) -> Result<Vec<Exchange>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))
        })
        .collect()
}

/// One pre-registered gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Check {
    pub id: String,
    pub pass: bool,
    pub detail: Value,
}

/// The verdict of one DoD level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelVerdict {
    pub level: String,
    pub pass: bool,
    pub checks: Vec<Check>,
    /// Facts reported alongside, not gated.
    #[serde(default)]
    pub reported: Value,
}

impl LevelVerdict {
    pub fn new(level: &str, checks: Vec<Check>, reported: Value) -> Self {
        let pass = !checks.is_empty() && checks.iter().all(|c| c.pass);
        LevelVerdict {
            level: level.to_string(),
            pass,
            checks,
            reported,
        }
    }

    /// One line per failed gate.
    pub fn failures(&self) -> Vec<String> {
        self.checks
            .iter()
            .filter(|c| !c.pass)
            .map(|c| format!("{}: {}", c.id, c.detail))
            .collect()
    }
}

fn check(id: &str, pass: bool, detail: Value) -> Check {
    Check {
        id: id.to_string(),
        pass,
        detail,
    }
}

fn find<'a>(t: &'a [Exchange], step: &str) -> Option<&'a Exchange> {
    t.iter().find(|e| e.step == step)
}

fn find_prefix<'a>(t: &'a [Exchange], prefix: &str) -> Vec<&'a Exchange> {
    t.iter().filter(|e| e.step.starts_with(prefix)).collect()
}

fn missing(id: &str, step: &str) -> Check {
    check(id, false, json!({"missing_step": step}))
}

/// `/status` model entry by id.
fn model<'a>(status: &'a Value, id: &str) -> Option<&'a Value> {
    status["models"].as_array()?.iter().find(|m| m["id"] == id)
}

fn model_state(status: &Value, id: &str) -> String {
    model(status, id)
        .and_then(|m| m["state"].as_str())
        .unwrap_or("absent")
        .to_string()
}

fn unloads(status: &Value, id: &str, reason: &str) -> u64 {
    model(status, id)
        .and_then(|m| m["unloads"][reason].as_u64())
        .unwrap_or(0)
}

/// Every pool's `used` ≤ its `cap` and ≤ its `budget`.
fn pools_within_budget(status: &Value) -> Result<(), String> {
    let pools = status["pools"].as_array().ok_or("no pools")?;
    for p in pools {
        let used = p["used"].as_u64().ok_or("pool without used")?;
        let budget = p["budget"].as_u64().ok_or("pool without budget")?;
        let cap = p["cap"].as_u64().unwrap_or(budget);
        if used > budget || used > cap {
            return Err(format!(
                "pool {}: used {used} > budget {budget} / cap {cap}",
                p["pool"]
            ));
        }
    }
    Ok(())
}

fn content(choice: &Value) -> String {
    choice["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

/// Concatenated `delta.content` of streamed chat chunks.
fn streamed_content(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn streamed_finish(chunks: &[Value]) -> Option<String> {
    chunks
        .iter()
        .filter_map(|c| c["choices"][0]["finish_reason"].as_str())
        .next_back()
        .map(str::to_string)
}

fn validator(schema: &Value) -> Result<jsonschema::Validator, String> {
    jsonschema::validator_for(schema).map_err(|e| format!("schema does not compile: {e}"))
}

/// Tool calls of a reply checked against the tool's parameter schema: `(ok, detail)`.
fn check_tool_calls(calls: &[Value], tools: &Value) -> (bool, Value) {
    let mut details = Vec::new();
    let mut ok = !calls.is_empty();
    for c in calls {
        let name = c["function"]["name"].as_str().unwrap_or_default();
        let args_text = c["function"]["arguments"].as_str().unwrap_or_default();
        let schema = tools
            .as_array()
            .and_then(|ts| ts.iter().find(|t| t["function"]["name"] == name))
            .map(|t| t["function"]["parameters"].clone());
        let args: Option<Value> = serde_json::from_str(args_text).ok();
        let valid = match (&schema, &args) {
            (Some(s), Some(a)) => validator(s).map(|v| v.is_valid(a)).unwrap_or(false),
            _ => false,
        };
        ok &= valid && c["type"] == "function";
        details.push(json!({"name": name, "arguments": args_text, "valid": valid}));
    }
    (ok, Value::Array(details))
}

/// The pre-registered json_schema cases (`crates/konyok-decode/tests/data/json_schema_cases.json`).
pub fn read_schema_cases(path: &Path) -> Result<Vec<(String, Value)>, String> {
    let v: Value = serde_json::from_str(
        &std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    v["cases"]
        .as_array()
        .ok_or("no cases array")?
        .iter()
        .map(|c| {
            Ok((
                c["name"].as_str().ok_or("case without name")?.to_string(),
                c["schema"].clone(),
            ))
        })
        .collect()
}

/// One Laya corpus case judged with the L1 per-case rule (`konyok_laya_golden::compare`).
fn laya_case(
    corpus: &BTreeMap<String, konyok_laya_golden::Case>,
    id: &str,
    e: &Exchange,
) -> (bool, Value) {
    let Some(case) = corpus.get(id) else {
        return (false, json!({"case": id, "error": "not in the corpus"}));
    };
    let Some(status) = e.status else {
        return (false, json!({"case": id, "error": e.error}));
    };
    let body: Value = e
        .body
        .as_deref()
        .and_then(|b| serde_json::from_str(b).ok())
        .unwrap_or_else(|| Value::String(e.body.clone().unwrap_or_default()));
    let v = konyok_laya_golden::compare::compare_reply(
        case,
        status,
        &body,
        &konyok_laya_golden::compare::Tolerances::default(),
    );
    (
        v.pass(),
        json!({"case": id, "status": status, "pass": v.pass(), "max_abs": v.max_abs,
               "shape_diff": v.shape_diff, "routing_full_ok": v.routing_full_ok,
               "over_tol": v.over_tol, "argmax_flips": v.argmax_flips}),
    )
}

/// The corpus by case id.
pub fn corpus_by_id(dir: &Path) -> Result<BTreeMap<String, konyok_laya_golden::Case>, String> {
    Ok(konyok_laya_golden::load_corpus(dir)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|c| (c.id.clone(), c))
        .collect())
}

/// Inputs of the L4 judge.
#[derive(Debug)]
pub struct L4Inputs<'a> {
    pub main: &'a [Exchange],
    pub tight: &'a [Exchange],
    pub schema_cases: &'a [(String, Value)],
    pub corpus: &'a BTreeMap<String, konyok_laya_golden::Case>,
    /// Exit codes of the two server runs (`podman inspect` after SIGTERM).
    pub server_exit: [Option<i64>; 2],
    /// sha256 of the bonsai GGUF (`/health` must report it).
    pub bonsai_sha256: &'a str,
}

const BONSAI: &str = "bonsai-2-27b";
const TWIN: &str = "bonsai-twin";
const LAYA: &str = "laya";

/// DoD L4 (+ the in-process `/v1/systemone`, the mTLS listener and the llama-swap basics) from the
/// two driver transcripts. Gate ids = `tools/acceptance/README.md`.
pub fn judge_l4(i: &L4Inputs<'_>) -> LevelVerdict {
    let t = i.main;
    let mut c = Vec::new();

    match find(t, "status-0") {
        Some(e) => {
            let st = e.json();
            let states: Vec<String> = st["models"]
                .as_array()
                .map(|ms| {
                    ms.iter()
                        .map(|m| m["state"].as_str().unwrap_or("?").to_string())
                        .collect()
                })
                .unwrap_or_default();
            let ok = !states.is_empty() && states.iter().all(|s| s == "unloaded");
            c.push(check("G1-nothing-loaded-at-start", ok, json!(states)));
        }
        None => c.push(missing("G1-nothing-loaded-at-start", "status-0")),
    }
    match find(t, "models") {
        Some(e) => {
            let ids: Vec<String> = e.json()["data"]
                .as_array()
                .map(|d| {
                    d.iter()
                        .filter_map(|m| m["id"].as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let want = [BONSAI, "bonsai", "bonsai-2-27b:nothink", LAYA];
            let ok = e.status == Some(200) && want.iter().all(|w| ids.iter().any(|x| x == w));
            c.push(check("G2-models", ok, json!(ids)));
        }
        None => c.push(missing("G2-models", "models")),
    }
    let chat_content = find(t, "chat").map(|e| content(&e.choice()));
    match find(t, "chat") {
        Some(e) => {
            let ch = e.choice();
            let u = &e.json()["usage"];
            let ok = e.status == Some(200)
                && e.json()["object"] == "chat.completion"
                && ch["finish_reason"] == "stop"
                && content(&ch).contains("Prague")
                && u["prompt_tokens"].as_u64().unwrap_or(0) > 0
                && u["completion_tokens"].as_u64().unwrap_or(0) > 0;
            c.push(check(
                "G3-chat",
                ok,
                json!({"status": e.status, "content": content(&ch), "finish": ch["finish_reason"], "usage": u}),
            ));
        }
        None => c.push(missing("G3-chat", "chat")),
    }
    match find(t, "status-after-load") {
        Some(e) => {
            let st = e.json();
            let m = model(&st, BONSAI).cloned().unwrap_or(Value::Null);
            let by_owner = st["pools"][0]["by_owner"].clone();
            let ok = m["state"] == "ready"
                && m["memory"]["weights"].as_u64().unwrap_or(0) > 0
                && m["measured"].as_u64().unwrap_or(0) > 0
                && by_owner[BONSAI].as_u64().unwrap_or(0) > 0
                && by_owner[format!("{BONSAI}/kv")].as_u64().unwrap_or(0) > 0;
            c.push(check(
                "G4-loaded-memory-on-status",
                ok,
                json!({"state": m["state"], "memory": m["memory"], "measured": m["measured"], "by_owner": by_owner}),
            ));
        }
        None => c.push(missing("G4-loaded-memory-on-status", "status-after-load")),
    }
    match find(t, "chat-stream") {
        Some(e) => {
            let (chunks, done) = e.chunks();
            let text = streamed_content(&chunks);
            let objects_ok = chunks
                .iter()
                .all(|c| c["object"] == "chat.completion.chunk");
            let ok = e.status == Some(200)
                && done
                && objects_ok
                && streamed_finish(&chunks).as_deref() == Some("stop")
                && Some(&text) == chat_content.as_ref();
            c.push(check(
                "G5-chat-stream",
                ok,
                json!({"events": chunks.len(), "done": done, "content": text, "non_streamed": chat_content}),
            ));
        }
        None => c.push(missing("G5-chat-stream", "chat-stream")),
    }
    match find(t, "chat-thinking") {
        Some(e) => {
            let ch = e.choice();
            let r = ch["message"]["reasoning_content"]
                .as_str()
                .unwrap_or_default();
            let ok = e.status == Some(200) && !r.trim().is_empty() && content(&ch).contains("391");
            c.push(check(
                "G6-reasoning",
                ok,
                json!({"reasoning_chars": r.len(), "content": content(&ch), "finish": ch["finish_reason"]}),
            ));
        }
        None => c.push(missing("G6-reasoning", "chat-thinking")),
    }
    let comp_text =
        find(t, "completions").map(|e| e.choice()["text"].as_str().unwrap_or_default().to_string());
    match find(t, "completions") {
        Some(e) => {
            let ch = e.choice();
            let lp = &ch["logprobs"];
            let n_tok = lp["tokens"].as_array().map_or(0, Vec::len);
            let ok = e.status == Some(200)
                && e.json()["object"] == "text_completion"
                && comp_text.as_deref().unwrap_or_default().contains("Paris")
                && n_tok > 0
                && lp["top_logprobs"].as_array().map_or(0, Vec::len) == n_tok;
            c.push(check(
                "G7-completions-logprobs",
                ok,
                json!({"text": comp_text, "logprob_tokens": n_tok}),
            ));
        }
        None => c.push(missing("G7-completions-logprobs", "completions")),
    }
    match find(t, "completions-stream") {
        Some(e) => {
            let (chunks, done) = e.chunks();
            let text: String = chunks
                .iter()
                .filter_map(|c| c["choices"][0]["text"].as_str())
                .collect();
            let ok = e.status == Some(200) && done && Some(&text) == comp_text.as_ref();
            c.push(check(
                "G8-completions-stream",
                ok,
                json!({"text": text, "done": done}),
            ));
        }
        None => c.push(missing("G8-completions-stream", "completions-stream")),
    }
    let tools = find(t, "tools-auto")
        .and_then(|e| e.request.as_ref())
        .map(|r| r["tools"].clone())
        .unwrap_or(Value::Null);
    match find(t, "tools-auto") {
        Some(e) => {
            let ch = e.choice();
            let calls = ch["message"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let (valid, d) = check_tool_calls(&calls, &tools);
            let args: Value = calls
                .first()
                .and_then(|c| c["function"]["arguments"].as_str())
                .and_then(|a| serde_json::from_str(a).ok())
                .unwrap_or(Value::Null);
            let ok = e.status == Some(200)
                && ch["finish_reason"] == "tool_calls"
                && valid
                && calls
                    .first()
                    .is_some_and(|c| c["function"]["name"] == "get_weather")
                && args["city"]
                    .as_str()
                    .is_some_and(|s| s.to_lowercase().contains("brno"))
                && args["days"] == 3;
            c.push(check(
                "G9-tools-auto",
                ok,
                json!({"finish": ch["finish_reason"], "calls": d, "content": ch["message"]["content"]}),
            ));
        }
        None => c.push(missing("G9-tools-auto", "tools-auto")),
    }
    match find(t, "tools-required") {
        Some(e) => {
            let ch = e.choice();
            let calls = ch["message"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let (valid, d) = check_tool_calls(&calls, &tools);
            let ok = e.status == Some(200) && ch["finish_reason"] == "tool_calls" && valid;
            c.push(check(
                "G10-tools-required",
                ok,
                json!({"finish": ch["finish_reason"], "calls": d}),
            ));
        }
        None => c.push(missing("G10-tools-required", "tools-required")),
    }
    match find(t, "tools-stream") {
        Some(e) => {
            let (chunks, done) = e.chunks();
            let mut by_index: BTreeMap<u64, (String, String)> = BTreeMap::new();
            for ch in &chunks {
                for tc in ch["choices"][0]["delta"]["tool_calls"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                {
                    let ix = tc["index"].as_u64().unwrap_or(0);
                    let ent = by_index.entry(ix).or_default();
                    if let Some(n) = tc["function"]["name"].as_str() {
                        ent.0.push_str(n);
                    }
                    if let Some(a) = tc["function"]["arguments"].as_str() {
                        ent.1.push_str(a);
                    }
                }
            }
            let calls: Vec<Value> = by_index
                .values()
                .map(|(n, a)| json!({"type": "function", "function": {"name": n, "arguments": a}}))
                .collect();
            let (valid, d) = check_tool_calls(&calls, &tools);
            let ok = e.status == Some(200)
                && done
                && valid
                && streamed_finish(&chunks).as_deref() == Some("tool_calls");
            c.push(check(
                "G11-tools-stream",
                ok,
                json!({"done": done, "calls": d, "finish": streamed_finish(&chunks)}),
            ));
        }
        None => c.push(missing("G11-tools-stream", "tools-stream")),
    }
    match find(t, "tools-history") {
        Some(e) => {
            let ch = e.choice();
            let ok = e.status == Some(200)
                && ch["finish_reason"] == "stop"
                && !content(&ch).trim().is_empty()
                && ch["message"].get("tool_calls").is_none();
            c.push(check(
                "G12-tools-history",
                ok,
                json!({"status": e.status, "finish": ch["finish_reason"], "content": content(&ch)}),
            ));
        }
        None => c.push(missing("G12-tools-history", "tools-history")),
    }
    {
        let mut rows = Vec::new();
        let mut n_ok = 0usize;
        for (name, schema) in i.schema_cases {
            let step = format!("json_schema/{name}");
            let row = match find(t, &step) {
                None => json!({"case": name, "ok": false, "error": "missing"}),
                Some(e) => {
                    let ch = e.choice();
                    let text = content(&ch);
                    let parsed: Option<Value> = serde_json::from_str(&text).ok();
                    let valid = match (&parsed, validator(schema)) {
                        (Some(v), Ok(val)) => val.is_valid(v),
                        _ => false,
                    };
                    let ok = e.status == Some(200) && ch["finish_reason"] == "stop" && valid;
                    if ok {
                        n_ok += 1;
                    }
                    json!({"case": name, "ok": ok, "finish": ch["finish_reason"], "output": text})
                }
            };
            rows.push(row);
        }
        let ok = n_ok == i.schema_cases.len() && n_ok == 20;
        c.push(check(
            "G13-json-schema-20",
            ok,
            json!({"valid": n_ok, "of": i.schema_cases.len(), "cases": rows}),
        ));
    }
    match (find(t, "prompt-cache-cold"), find(t, "prompt-cache-warm")) {
        (Some(a), Some(b)) => {
            let cached = b.json()["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap_or(0);
            let prompt = b.json()["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
            let same = content(&a.choice()) == content(&b.choice());
            let ok = a.status == Some(200) && b.status == Some(200) && cached > 0 && same;
            c.push(check(
                "G14-prompt-cache-hit",
                ok,
                json!({"cached_tokens": cached, "prompt_tokens": prompt, "same_output": same,
                       "cold_prompt_ms": a.json()["timings"]["prompt_ms"], "warm_prompt_ms": b.json()["timings"]["prompt_ms"]}),
            ));
        }
        _ => c.push(missing("G14-prompt-cache-hit", "prompt-cache-cold/warm")),
    }
    {
        let calls = find_prefix(t, "systemone/");
        let mut rows = Vec::new();
        let mut ok = calls.len() >= 6;
        let mut checkpoints = std::collections::BTreeSet::new();
        for e in &calls {
            let id = e.step.trim_start_matches("systemone/");
            let (p, d) = laya_case(i.corpus, id, e);
            ok &= p;
            if let Some(cp) = i.corpus.get(id).and_then(|c| c.checkpoint.clone()) {
                checkpoints.insert(cp);
            }
            rows.push(d);
        }
        ok &= checkpoints.len() == 2;
        c.push(check(
            "G15-systemone-in-process",
            ok,
            json!({"cases": rows.len(), "checkpoints": checkpoints, "rows": rows}),
        ));
    }
    match find(t, "status-both") {
        Some(e) => {
            let st = e.json();
            let mem = |id: &str| {
                model(&st, id)
                    .map(|m| m["measured"].clone())
                    .unwrap_or(Value::Null)
            };
            let budget = pools_within_budget(&st);
            let ok = model_state(&st, BONSAI) == "ready"
                && model_state(&st, LAYA) == "ready"
                && mem(BONSAI).as_u64().unwrap_or(0) > 0
                && mem(LAYA).as_u64().unwrap_or(0) > 0
                && budget.is_ok();
            c.push(check(
                "G16-co-resident-memory-per-model",
                ok,
                json!({"bonsai": mem(BONSAI), "laya": mem(LAYA), "pools": st["pools"], "budget": budget.err()}),
            ));
        }
        None => c.push(missing("G16-co-resident-memory-per-model", "status-both")),
    }
    {
        let polls = find_prefix(t, "status-ttl-poll");
        let unloaded = polls.iter().find(|e| {
            let st = e.json();
            model_state(&st, LAYA) == "unloaded" && unloads(&st, LAYA, "ttl") >= 1
        });
        let reload = t.iter().find(|e| e.step.starts_with("systemone-reload/"));
        let (re_ok, re_d) = match reload {
            Some(e) => laya_case(i.corpus, e.step.trim_start_matches("systemone-reload/"), e),
            None => (false, json!("missing systemone-reload")),
        };
        let after = find(t, "status-after-reload").map(|e| e.json());
        let loads = after
            .as_ref()
            .and_then(|st| model(st, LAYA))
            .and_then(|m| m["loads"].as_u64())
            .unwrap_or(0);
        let ok = unloaded.is_some()
            && re_ok
            && after
                .as_ref()
                .is_some_and(|st| model_state(st, LAYA) == "ready")
            && loads >= 2;
        c.push(check(
            "G17-ttl-unload-and-reload",
            ok,
            json!({"ttl_unloaded_after_s": unloaded.zip(find(t, "status-both")).map(|(u, b)| u.t_start - b.t_start),
                   "polls": polls.len(), "reload": re_d, "laya_loads": loads}),
        ));
    }
    match (find(t, "budget-refuse"), find(t, "status-after-refuse")) {
        (Some(e), Some(s)) => {
            let st = s.json();
            let err = e.json();
            let huge = model(&st, "laya-huge").cloned().unwrap_or(Value::Null);
            let last = huge["last_error"].as_str().unwrap_or_default().to_string();
            let before = find(t, "status-after-reload").map(|x| x.json());
            let evicted_now = unloads(&st, BONSAI, "evicted") + unloads(&st, LAYA, "evicted");
            let evicted_before = before.as_ref().map_or(0, |b| {
                unloads(b, BONSAI, "evicted") + unloads(b, LAYA, "evicted")
            });
            let ok = e.status == Some(503)
                && e.headers.contains_key("retry-after")
                && err["error"]["type"] == "out_of_memory"
                && huge["state"] != "ready"
                && last.contains("budget")
                && model_state(&st, BONSAI) == "ready"
                && model_state(&st, LAYA) == "ready"
                && evicted_now == evicted_before
                && pools_within_budget(&st).is_ok();
            c.push(check(
                "G18-budget-refusal",
                ok,
                json!({"status": e.status, "retry_after": e.headers.get("retry-after"), "error": err["error"],
                       "last_error": last, "evicted_before": evicted_before, "evicted_after": evicted_now}),
            ));
        }
        _ => c.push(missing("G18-budget-refusal", "budget-refuse")),
    }
    match (
        find(t, "admin-unload-laya"),
        find(t, "status-after-refuse"),
        find(t, "status-after-admin-unload"),
    ) {
        (Some(e), Some(b), Some(a)) => {
            let used = |s: &Value| s["pools"][0]["used"].as_u64().unwrap_or(0);
            let (sb, sa) = (b.json(), a.json());
            let laya_bytes = sb["pools"][0]["by_owner"][LAYA].as_u64().unwrap_or(0);
            let ok = e.status == Some(200)
                && e.json()["unloaded"] == true
                && model_state(&sa, LAYA) == "unloaded"
                && unloads(&sa, LAYA, "requested") >= 1
                && laya_bytes > 0
                && used(&sb).saturating_sub(used(&sa)) >= laya_bytes;
            c.push(check(
                "G19-admin-unload-returns-memory",
                ok,
                json!({"used_before": used(&sb), "used_after": used(&sa), "laya_bytes": laya_bytes}),
            ));
        }
        _ => c.push(missing(
            "G19-admin-unload-returns-memory",
            "admin-unload-laya",
        )),
    }
    match (
        find(t, "swap-twin"),
        find(t, "status-after-swap"),
        find(t, "swap-back"),
        find(t, "status-after-swap-back"),
    ) {
        (Some(a), Some(sa), Some(b), Some(sb)) => {
            let (sa, sb) = (sa.json(), sb.json());
            let ok = a.status == Some(200)
                && content(&a.choice()).contains("Prague")
                && model_state(&sa, TWIN) == "ready"
                && model_state(&sa, BONSAI) == "unloaded"
                && unloads(&sa, BONSAI, "swapped") >= 1
                && b.status == Some(200)
                && Some(content(&b.choice())) == chat_content
                && model_state(&sb, BONSAI) == "ready"
                && model_state(&sb, TWIN) == "unloaded"
                && unloads(&sb, TWIN, "swapped") >= 1;
            c.push(check(
                "G20-swap",
                ok,
                json!({"twin": content(&a.choice()), "back": content(&b.choice()),
                       "after_swap": {"bonsai": model_state(&sa, BONSAI), "twin": model_state(&sa, TWIN)},
                       "after_back": {"bonsai": model_state(&sb, BONSAI), "twin": model_state(&sb, TWIN)}}),
            ));
        }
        _ => c.push(missing("G20-swap", "swap-twin")),
    }
    {
        let get = |s: &str| find(t, s);
        let health_ok = get("mtls-health").is_some_and(|e| e.status == Some(200));
        let no_cert_refused = get("mtls-no-client-cert").is_some_and(|e| e.status.is_none());
        let bearer_401 = |s: &str| {
            get(s).is_some_and(|e| {
                e.status == Some(401)
                    && e.json()["detail"]
                        .as_str()
                        .is_some_and(|d| d.contains("bearer"))
            })
        };
        let sys = t.iter().find(|e| e.step.starts_with("mtls-systemone/"));
        let (sys_ok, sys_d) = match sys {
            Some(e) => laya_case(i.corpus, e.step.trim_start_matches("mtls-systemone/"), e),
            None => (false, json!("missing")),
        };
        let chat_ok = get("mtls-chat")
            .is_some_and(|e| e.status == Some(200) && content(&e.choice()).contains("Prague"));
        let ok = health_ok
            && no_cert_refused
            && bearer_401("mtls-no-bearer")
            && bearer_401("mtls-wrong-bearer")
            && sys_ok
            && chat_ok;
        c.push(check(
            "G21-mtls-bearer-listener",
            ok,
            json!({"health": health_ok, "no_client_cert_refused": no_cert_refused,
                   "no_cert_error": get("mtls-no-client-cert").and_then(|e| e.error.clone()),
                   "no_bearer_401": bearer_401("mtls-no-bearer"), "wrong_bearer_401": bearer_401("mtls-wrong-bearer"),
                   "systemone": sys_d, "chat": chat_ok}),
        ));
    }
    {
        let shas = t
            .iter()
            .filter(|e| e.path == "/health" && e.status == Some(200))
            .map(|e| e.json()["weights_sha256"].clone())
            .collect::<Vec<_>>();
        let bonsai_ok = shas.iter().any(|s| s[BONSAI] == i.bonsai_sha256);
        let laya_ok = shas
            .iter()
            .any(|s| s[LAYA].as_str().is_some_and(|x| x.len() == 64));
        c.push(check(
            "G22-health-sha256",
            bonsai_ok && laya_ok,
            json!({"seen": shas}),
        ));
    }
    {
        let mut bad = Vec::new();
        let mut n = 0;
        for e in t.iter().chain(i.tight) {
            if e.path == "/status" && e.status == Some(200) {
                n += 1;
                if let Err(x) = pools_within_budget(&e.json()) {
                    bad.push(format!("{}: {x}", e.step));
                }
            }
        }
        c.push(check(
            "G23-never-over-budget",
            bad.is_empty() && n > 0,
            json!({"snapshots": n, "violations": bad}),
        ));
    }
    let tt = i.tight;
    let laya_ok = |step: &str| match find(tt, step) {
        Some(e) => laya_case(
            i.corpus,
            first_systemone_case(i.main).unwrap_or_default(),
            e,
        ),
        None => (false, json!("missing")),
    };
    match (
        find(tt, "tight-bonsai"),
        find(tt, "tight-status-bonsai"),
        find(tt, "tight-status-laya"),
    ) {
        (Some(b), Some(sb), Some(sl)) => {
            let (sb, sl) = (sb.json(), sl.json());
            let (lok, ld) = laya_ok("tight-laya-evicts-idle");
            let ok = b.status == Some(200)
                && model_state(&sb, BONSAI) == "ready"
                && lok
                && model_state(&sl, LAYA) == "ready"
                && model_state(&sl, BONSAI) == "unloaded"
                && unloads(&sl, BONSAI, "evicted") >= 1;
            c.push(check(
                "T1-evict-idle",
                ok,
                json!({"budget": sl["pools"][0]["budget"], "laya": ld,
                       "bonsai_after": model_state(&sl, BONSAI), "bonsai_evicted": unloads(&sl, BONSAI, "evicted")}),
            ));
        }
        _ => c.push(missing("T1-evict-idle", "tight-bonsai")),
    }
    match (
        find(tt, "tight-bonsai-stream"),
        find(tt, "tight-laya-refused-while-leased"),
    ) {
        (Some(s), Some(r)) => {
            let (chunks, done) = s.chunks();
            let leased_seen = find_prefix(tt, "tight-status-poll").iter().any(|e| {
                model(&e.json(), BONSAI)
                    .is_some_and(|m| m["leases"].as_u64().unwrap_or(0) > 0 && m["state"] == "ready")
            });
            let during = r.t_start < s.t_start + s.latency_ms / 1000.0;
            let ok = s.status == Some(200)
                && done
                && !chunks.is_empty()
                && leased_seen
                && during
                && r.status == Some(503)
                && r.headers.contains_key("retry-after");
            c.push(check(
                "T2-refuse-while-leased",
                ok,
                json!({"stream_status": s.status, "stream_done": done, "leased_seen": leased_seen,
                       "refused_during_stream": during, "refusal": {"status": r.status, "body": r.body}}),
            ));
        }
        _ => c.push(missing("T2-refuse-while-leased", "tight-bonsai-stream")),
    }
    match find(tt, "tight-status-end") {
        Some(se) => {
            let st = se.json();
            let (lok, ld) = laya_ok("tight-laya-after-stream");
            let ok = lok
                && model_state(&st, LAYA) == "ready"
                && model_state(&st, BONSAI) == "unloaded"
                && unloads(&st, BONSAI, "evicted") >= 2;
            c.push(check(
                "T3-evict-after-stream",
                ok,
                json!({"laya": ld, "bonsai_evicted": unloads(&st, BONSAI, "evicted")}),
            ));
        }
        None => c.push(missing("T3-evict-after-stream", "tight-status-end")),
    }
    c.push(check(
        "G24-graceful-shutdown",
        i.server_exit.iter().all(|x| *x == Some(0)),
        json!(i.server_exit),
    ));

    let reported = json!({
        "decode_tps": find(t, "chat").map(|e| e.json()["timings"]["predicted_per_second"].clone()),
        "prefill_tps": find(t, "chat").map(|e| e.json()["timings"]["prompt_per_second"].clone()),
        "exchanges": t.len() + tt.len(),
    });
    LevelVerdict::new("L4", c, reported)
}

fn first_systemone_case(t: &[Exchange]) -> Option<&str> {
    t.iter().find_map(|e| e.step.strip_prefix("systemone/"))
}

/// One reply of the wire replay (`record_http.py` output line).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireReply {
    pub id: String,
    pub status: u16,
    #[serde(default)]
    pub content_type: String,
    pub body: Value,
    pub latency_ms: f64,
    #[serde(default)]
    pub t_start: f64,
}

/// Read a `record_http.py` output file.
pub fn read_wire(path: &Path) -> Result<Vec<WireReply>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))
        })
        .collect()
}

/// Inputs of the L1 wire judge.
#[derive(Debug)]
pub struct L1Inputs<'a> {
    pub corpus: &'a BTreeMap<String, konyok_laya_golden::Case>,
    /// The Rust server's timed pass over the whole corpus (mTLS + bearer listener).
    pub rust: &'a [WireReply],
    /// The Python reference server (laya-serve 0.3.10) timed pass, same CPUs, same client.
    pub python: &'a [WireReply],
    /// Peak RSS of the Rust server process (KiB, VmHWM).
    pub rust_vmhwm_kib: Option<u64>,
    /// the reference client's probe (`tools/acceptance/jev_probe.py`), JSON lines.
    pub jev: Option<&'a [Value]>,
    /// The in-process L1 report (`plugins/konyok-model-laya/tests/l1_corpus.rs` with `KONYOK_L1_REPORT`):
    /// token ids, marker positions and temperatures against the reference's in-process recording.
    pub in_process: Option<&'a Value>,
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// DoD L1 over the wire: every corpus case through the Rust server's mTLS + bearer listener against
/// the live replies, throughput against the Python server on the same CPU budget, latency, RSS.
pub fn judge_l1(i: &L1Inputs<'_>) -> LevelVerdict {
    let mut c = Vec::new();
    let mut fails = Vec::new();
    let mut n_pass = 0usize;
    let mut max_abs = 0f64;
    let mut routing_full = 0usize;
    let mut near_ties = 0usize;
    for r in i.rust {
        let Some(case) = i.corpus.get(&r.id) else {
            fails.push(json!({"case": r.id, "error": "not in corpus"}));
            continue;
        };
        let v = konyok_laya_golden::compare::compare_reply(
            case,
            r.status,
            &r.body,
            &konyok_laya_golden::compare::Tolerances::default(),
        );
        if v.pass() {
            n_pass += 1;
        } else {
            fails.push(json!({"case": r.id, "status": r.status, "shape_diff": v.shape_diff,
                              "over_tol": v.over_tol, "argmax_flips": v.argmax_flips,
                              "routing_model_ok": v.routing_model_ok, "input_tokens_ok": v.input_tokens_ok}));
        }
        if v.routing_full_ok {
            routing_full += 1;
        }
        near_ties += v.near_tie_flips.len();
        if v.max_abs.is_finite() {
            max_abs = max_abs.max(v.max_abs);
        }
    }
    let all_cases = i.corpus.len();
    let covered = i.rust.len() == all_cases && all_cases >= 300;
    c.push(check(
        "L1-corpus-wire",
        covered && fails.is_empty(),
        json!({"cases": i.rust.len(), "corpus": all_cases, "pass": n_pass, "max_abs": max_abs,
               "near_tie_flips_allowed": near_ties, "failures": fails}),
    ));
    let answered = i.rust.iter().filter(|r| r.status == 200).count();
    c.push(check(
        "L1-routing-identical",
        routing_full == i.rust.len(),
        json!({"full_routing_identical": routing_full, "of": i.rust.len(), "answered": answered}),
    ));
    let ok_ids: std::collections::BTreeSet<&str> = i
        .rust
        .iter()
        .filter(|r| r.status == 200)
        .map(|r| r.id.as_str())
        .collect();
    let py: BTreeMap<&str, f64> = i
        .python
        .iter()
        .filter(|r| r.status == 200)
        .map(|r| (r.id.as_str(), r.latency_ms))
        .collect();
    let common: Vec<&str> = ok_ids
        .iter()
        .copied()
        .filter(|k| py.contains_key(k))
        .collect();
    let rust_ms: BTreeMap<&str, f64> = i
        .rust
        .iter()
        .map(|r| (r.id.as_str(), r.latency_ms))
        .collect();
    let sum = |m: &BTreeMap<&str, f64>| common.iter().filter_map(|k| m.get(k)).sum::<f64>();
    let (rs, ps) = (sum(&rust_ms), sum(&py));
    let ratio_total = if rs > 0.0 { ps / rs } else { 0.0 };
    let rm = median(
        common
            .iter()
            .filter_map(|k| rust_ms.get(k).copied())
            .collect(),
    );
    let pm = median(common.iter().filter_map(|k| py.get(k).copied()).collect());
    c.push(check(
        "L1-throughput-0.20x",
        !common.is_empty() && ratio_total >= 0.20,
        json!({"cases": common.len(), "rust_total_ms": rs, "python_total_ms": ps,
               "ratio_total": ratio_total, "rust_median_ms": rm, "python_median_ms": pm,
               "ratio_median": if rm > 0.0 { pm / rm } else { 0.0 }}),
    ));
    let slow: Vec<Value> = i
        .rust
        .iter()
        .filter(|r| r.latency_ms > 5000.0)
        .map(|r| {
            json!({"case": r.id, "ms": r.latency_ms, "python_ms": i.python.iter().find(|p| p.id == r.id).map(|p| p.latency_ms)})
        })
        .collect();
    let max_ms = i.rust.iter().map(|r| r.latency_ms).fold(0f64, f64::max);
    c.push(check(
        "L1-no-call-over-5s",
        slow.is_empty(),
        json!({"max_ms": max_ms, "over_5s": slow}),
    ));
    c.push(check(
        "L1-rss-8GiB",
        i.rust_vmhwm_kib.is_some_and(|k| k <= 8 * 1024 * 1024),
        json!({"vmhwm_kib": i.rust_vmhwm_kib}),
    ));
    let ip = i
        .in_process
        .map(|r| r["summary"].clone())
        .unwrap_or(Value::Null);
    let ip_fail: Vec<Value> = i
        .in_process
        .and_then(|r| r["cases"].as_array())
        .map(|cs| cs.iter().filter(|c| c["pass"] != true).cloned().collect())
        .unwrap_or_default();
    c.push(check(
        "L1-token-ids-in-process",
        ip["cases"].as_u64() == Some(all_cases as u64)
            && ip["failures"] == 0
            && ip["rows_checked"].as_u64().unwrap_or(0) >= 300
            && ip_fail.is_empty(),
        json!({"summary": ip, "failing_cases": ip_fail}),
    ));
    c.push(match i.jev {
        Some(lines) => judge_jev(lines),
        None => check(
            "L1-the reference client-client-unchanged",
            false,
            json!("no probe output"),
        ),
    });
    LevelVerdict::new("L1", c, Value::Null)
}

/// DoD L2 (bonsai, CPU): the engine's dump against the llama.cpp-hh CPU goldens under rule
/// [`crate::compare::L2`], plus complete provenance headers on both sides.
pub fn judge_l2(got: &Path, want: &Path) -> LevelVerdict {
    use crate::compare;
    use crate::golden::Dump;
    let mut c = Vec::new();
    match (Dump::open(got), Dump::open(want)) {
        (Ok(g), Ok(w)) => {
            let r = compare::compare_dumps(&g, &w, &compare::L2);
            c.push(check(
                "L2-logits-top1-greedy",
                r.pass && r.cases >= 10,
                serde_json::to_value(r.without_detail()).unwrap_or(Value::Null),
            ));
            let hp = |d: &Dump| d.header_problems().map_err(|e| e.to_string());
            let (gp, wp) = (hp(&g), hp(&w));
            c.push(check(
                "L2-provenance-headers",
                matches!((&gp, &wp), (Ok(a), Ok(b)) if a.is_empty() && b.is_empty()),
                json!({"got": gp, "want": wp}),
            ));
            let rep = json!({"engine_timing": g.timing().ok().map(|t| t.decode_tps(&[]))});
            return LevelVerdict::new("L2", c, rep);
        }
        (g, w) => c.push(check(
            "L2-logits-top1-greedy",
            false,
            json!({"got": g.err().map(|e| e.to_string()), "want": w.err().map(|e| e.to_string())}),
        )),
    }
    LevelVerdict::new("L2", c, Value::Null)
}

/// Where the L3 CPU reference of a job result lives: `<result>/ref-cpu` when the job wrote one,
/// else the CPU-lane job's `<result>/../engine-l3-cpuref/ref-cpu` (the layout since 11-06).
pub fn l3_cpu_ref_dir(result: &Path) -> std::path::PathBuf {
    let own = result.join("ref-cpu");
    if own.join("index.json").is_file() {
        return own;
    }
    result
        .parent()
        .map_or(own.clone(), |p| p.join("engine-l3-cpuref").join("ref-cpu"))
}

/// DoD L3 (bonsai, CUDA) re-derived from the job-runner job's result directory (`engine`, `ref`
/// = llama.cpp-hh CUDA run A, `ref-aa` = run B, `engine-long`, `ref-long`) and the llama.cpp-hh CPU
/// reference ([`l3_cpu_ref_dir`]) by [`crate::l3::judge`] (amendment 2026-11-06): the band gate (a)-(c)
/// against the CPU dump, the ≥ `min_long`-token prompt, the prompt-cache probe; decode speed
/// ≥ `min_ratio`× gates only with `speed_gate`, otherwise it is reported with the prefill ratios and
/// the pre-amendment bar. The job's own `verdict.json` must agree with the re-derivation.
pub fn judge_l3(result: &Path, min_ratio: f64, min_long: usize, speed_gate: bool) -> LevelVerdict {
    use crate::golden::Dump;
    use crate::l3;
    let mut c = Vec::new();
    let open = |n: &str| Dump::open(&result.join(n));
    let aa = result
        .join("ref-aa")
        .exists()
        .then(|| open("ref-aa"))
        .transpose();
    let cpu_dir = l3_cpu_ref_dir(result);
    let (g, w, cpu, aa) = match (open("engine"), open("ref"), Dump::open(&cpu_dir), aa) {
        (Ok(g), Ok(w), Ok(cpu), Ok(aa)) => (g, w, cpu, aa),
        (g, w, cpu, aa) => {
            c.push(check(
                "L3-dumps-present",
                false,
                json!({"engine": g.err().map(|e| e.to_string()), "ref": w.err().map(|e| e.to_string()),
                       "ref-cpu": cpu.err().map(|e| format!("{}: {e}", cpu_dir.display())), "ref-aa": aa.err().map(|e| e.to_string()),
                       "job_verdict": std::fs::read_to_string(result.join("verdict.json")).ok()}),
            ));
            return LevelVerdict::new("L3", c, Value::Null);
        }
    };
    let (lg, lw) = (open("engine-long").ok(), open("ref-long").ok());
    let o = l3::L3Options {
        speed_gate,
        min_decode_ratio: min_ratio,
        min_long_prompt: min_long,
    };
    let v = l3::judge(
        &l3::L3Dumps {
            engine: &g,
            llama_cuda: &w,
            llama_cuda_aa: aa.as_ref(),
            cpu: &cpu,
            long_engine: lg.as_ref(),
            long_llama_cuda: lw.as_ref(),
        },
        o,
    );
    let b = &v.band.band;
    c.push(check(
        "L3-band-inputs-complete",
        b.problems.is_empty() && b.prompts >= 10,
        json!({"problems": b.problems, "prompts": b.prompts, "slack": b.slack}),
    ));
    c.push(check(
        "L3-band-a-logits-per-prompt",
        b.pass_band,
        json!({"slack": b.slack, "cases": b.cases}),
    ));
    c.push(check(
        "L3-band-b-top1-flips",
        b.pass_flips,
        json!({"ours": b.ours_flips, "llama_cuda": b.llama_flips}),
    ));
    c.push(check(
        "L3-band-c-greedy128",
        b.pass_greedy,
        json!({"ours": b.ours_greedy_identical, "llama_cuda": b.llama_greedy_identical, "min": b.greedy_min}),
    ));
    if speed_gate {
        c.push(check(
            "L3-decode-speed",
            v.speed.as_ref().is_some_and(|s| s.pass),
            serde_json::to_value(&v.speed).unwrap_or(Value::Null),
        ));
    }
    c.push(check(
        "L3-long-prompt-prefill",
        v.long_prompt.as_ref().is_some_and(|l| l.pass),
        serde_json::to_value(&v.long_prompt).unwrap_or(Value::Null),
    ));
    c.push(check(
        "L3-prompt-cache-hit",
        v.prompt_cache_pass,
        serde_json::to_value(&v.prompt_cache).unwrap_or(Value::Null),
    ));
    let job: Value = std::fs::read_to_string(result.join("verdict.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(Value::Null);
    let rederived = c.iter().all(|x| x.pass);
    let agrees = match job["verdict"].as_str() {
        Some("pass") => rederived,
        Some("fail") => !rederived,
        _ => false,
    };
    c.push(check(
        "L3-job-verdict-agrees",
        agrees,
        json!({"job_verdict": job["verdict"], "rederived_pass": rederived}),
    ));
    LevelVerdict::new(
        "L3",
        c,
        json!({
            "summary": v.summary,
            "job_summary": job["evidence"]["summary"],
            "decode_speed_reported": v.speed,
            "speed_gated": speed_gate,
            "prefill_reported": v.prefill,
            "prefill_long_reported": v.prefill_long,
            "pre_amendment_bar_reported": v.pre_amendment_bar.summary(),
        }),
    )
}

/// `cargo test` output: (test name, passed) for every `test NAME ... ok|FAILED|ignored` line, and
/// whether every `test result:` line says ok.
pub fn parse_cargo_test_log(text: &str) -> (BTreeMap<String, String>, bool, usize) {
    let mut tests = BTreeMap::new();
    let mut all_ok = true;
    let mut results = 0;
    for line in text.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("test ")
            && let Some((name, outcome)) = rest.rsplit_once(" ... ")
        {
            tests.insert(name.trim().to_string(), outcome.trim().to_string());
        }
        if let Some(r) = l.strip_prefix("test result: ") {
            results += 1;
            all_ok &= r.starts_with("ok.");
        }
    }
    (tests, all_ok && results > 0, results)
}

/// A gate "these tests ran and passed" from a cargo test log.
pub fn tests_passed(id: &str, log: &str, names: &[&str]) -> Check {
    let (tests, all_ok, results) = parse_cargo_test_log(log);
    let mut seen = BTreeMap::new();
    let mut ok = all_ok;
    for n in names {
        let outcome = tests
            .iter()
            .find(|(k, _)| k.ends_with(n))
            .map(|(_, v)| v.clone());
        ok &= outcome.as_deref() == Some("ok");
        seen.insert(n.to_string(), outcome);
    }
    check(
        id,
        ok,
        json!({"result_lines": results, "all_ok": all_ok, "tests": seen}),
    )
}

/// the reference client's own client against the engine (`tools/acceptance/jev_probe.py` output): its production
/// arguments, unchanged, connect over mTLS + bearer; `decide()` reaches S1 for every answerable
/// request and not for the ASK kind; each raw single reply matches the live the reference server's reply to the
/// same item through the same transport (routing model, input tokens, every number within 1e-3).
pub fn judge_jev(lines: &[Value]) -> Check {
    fn of<'v>(lines: &'v [Value], k: &'static str) -> impl Iterator<Item = &'v Value> {
        lines.iter().filter(move |l| l["kind"] == k)
    }
    let decide = of(lines, "decide").next().cloned().unwrap_or(Value::Null);
    let answers = decide["answers"].as_array().cloned().unwrap_or_default();
    let reached: Vec<(String, bool)> = answers
        .iter()
        .map(|a| {
            (
                a["id"].as_str().unwrap_or_default().to_string(),
                a["reached"] == true,
            )
        })
        .collect();
    let decide_ok = !reached.is_empty()
        && reached
            .iter()
            .all(|(id, r)| if id == "ask" { !r } else { *r });
    let mut rows = Vec::new();
    let mut singles_ok = true;
    let mut n_engine = 0;
    for e in of(lines, "single").filter(|l| l["target"] == "engine") {
        n_engine += 1;
        let id = e["id"].as_str().unwrap_or_default();
        let live = of(lines, "single").find(|l| l["target"] == "live" && l["id"] == id);
        let mut ok = e["status"] == 200;
        let mut worst = 0f64;
        if let Some(l) = live {
            let model = |v: &Value| v["body"]["routing"]["model"].clone();
            let toks = |v: &Value| v["body"]["usage"]["input_tokens"].clone();
            ok &= l["status"] == 200 && model(e) == model(l) && toks(e) == toks(l);
            let (a, b) = (&e["body"]["answers"]["0"], &l["body"]["answers"]["0"]);
            let nums = |v: &Value| {
                let mut out = Vec::new();
                if let Some(p) = v["probabilities"].as_object() {
                    for (k, x) in p {
                        out.push((k.clone(), x.as_f64().unwrap_or(f64::NAN)));
                    }
                }
                for k in ["confidence", "score", "noul"] {
                    if let Some(x) = v[k].as_f64() {
                        out.push((k.to_string(), x));
                    }
                }
                out
            };
            let (na, nb) = (nums(a), nums(b));
            ok &= na.len() == nb.len() && !na.is_empty();
            for ((ka, xa), (kb, xb)) in na.iter().zip(&nb) {
                ok &= ka == kb;
                let d = (xa - xb).abs();
                worst = worst.max(if d.is_nan() { f64::INFINITY } else { d });
            }
            ok &= worst <= 1e-3;
        }
        singles_ok &= ok;
        rows.push(
            json!({"id": id, "ok": ok, "live_compared": live.is_some(), "max_abs_vs_live": worst}),
        );
    }
    let config = of(lines, "config").next().cloned().unwrap_or(Value::Null);
    let pass = decide_ok && singles_ok && n_engine > 0 && !config.is_null();
    check(
        "L1-the reference client-client-unchanged",
        pass,
        json!({"args": config["args"], "port": config["port"], "decide_reached": reached,
               "decide_ms": decide["ms"], "singles": rows}),
    )
}

/// Render the verification report (markdown) from the level verdicts.
pub fn report_markdown(title: &str, provenance: &Value, levels: &[LevelVerdict]) -> String {
    let mut s = format!("# {title}\n\n");
    s.push_str("Generated by `konyok-accept report` (konyok-testkit) from the level verdicts; every verdict is derived from raw outputs.\n\n");
    s.push_str("## Provenance\n\n```json\n");
    s.push_str(&serde_json::to_string_pretty(provenance).unwrap_or_default());
    s.push_str("\n```\n\n## Summary\n\n| Level | Verdict | Gates passed |\n|---|---|---|\n");
    for l in levels {
        let n = l.checks.iter().filter(|c| c.pass).count();
        s.push_str(&format!(
            "| {} | {} | {}/{} |\n",
            l.level,
            if l.pass { "PASS" } else { "FAIL" },
            n,
            l.checks.len()
        ));
    }
    for l in levels {
        s.push_str(&format!(
            "\n## {} — {}\n\n| Gate | Result | Detail |\n|---|---|---|\n",
            l.level,
            if l.pass { "PASS" } else { "FAIL" }
        ));
        for c in &l.checks {
            let mut d = c.detail.to_string();
            if d.len() > 400 {
                let mut cut = 400;
                while !d.is_char_boundary(cut) {
                    cut -= 1;
                }
                d.truncate(cut);
                d.push('…');
            }
            s.push_str(&format!(
                "| {} | {} | `{}` |\n",
                c.id,
                if c.pass { "pass" } else { "**FAIL**" },
                d.replace('|', "\\|").replace('`', "'")
            ));
        }
        if !l.reported.is_null() {
            s.push_str(&format!("\nReported (not gated): `{}`\n", l.reported));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l3_cpu_reference_is_found_in_the_job_or_the_cpu_lane_job() {
        let root = std::env::temp_dir().join(format!("konyok-accept-l3cpu-{}", std::process::id()));
        let job = root.join("engine-l3-bonsai");
        std::fs::create_dir_all(&job).unwrap();
        let lane = root.join("engine-l3-cpuref").join("ref-cpu");
        assert_eq!(l3_cpu_ref_dir(&job), lane);
        std::fs::create_dir_all(job.join("ref-cpu")).unwrap();
        std::fs::write(job.join("ref-cpu").join("index.json"), "{}").unwrap();
        assert_eq!(l3_cpu_ref_dir(&job), job.join("ref-cpu"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn ex(step: &str, path: &str, status: u16, body: Value) -> Exchange {
        Exchange {
            step: step.into(),
            method: "GET".into(),
            path: path.into(),
            status: Some(status),
            body: Some(body.to_string()),
            ..Exchange::default()
        }
    }

    #[test]
    fn budget_check_flags_over_commit() {
        let ok = json!({"pools": [{"pool": "host", "used": 5, "budget": 10, "cap": 10}]});
        let bad = json!({"pools": [{"pool": "host", "used": 11, "budget": 10, "cap": 10}]});
        assert!(pools_within_budget(&ok).is_ok());
        assert!(pools_within_budget(&bad).is_err());
    }

    #[test]
    fn stream_chunks_and_content() {
        let mut e = ex("s", "/v1/chat/completions", 200, Value::Null);
        e.body = None;
        e.events = Some(vec![
            SseEvent {
                t_ms: 1.0,
                data: json!({"object": "chat.completion.chunk", "choices": [{"delta": {"content": "Hel"}}]})
                    .to_string(),
            },
            SseEvent {
                t_ms: 2.0,
                data: json!({"object": "chat.completion.chunk", "choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]})
                    .to_string(),
            },
            SseEvent {
                t_ms: 3.0,
                data: "[DONE]".into(),
            },
        ]);
        let (chunks, done) = e.chunks();
        assert!(done);
        assert_eq!(streamed_content(&chunks), "Hello");
        assert_eq!(streamed_finish(&chunks).as_deref(), Some("stop"));
    }

    #[test]
    fn tool_calls_are_validated_against_the_schema() {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters":
            {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}}]);
        let good =
            [json!({"type": "function", "function": {"name": "f", "arguments": "{\"n\": 3}"}})];
        let bad =
            [json!({"type": "function", "function": {"name": "f", "arguments": "{\"n\": \"x\"}"}})];
        assert!(check_tool_calls(&good, &tools).0);
        assert!(!check_tool_calls(&bad, &tools).0);
        assert!(!check_tool_calls(&[], &tools).0);
    }

    #[test]
    fn an_empty_transcript_fails_every_gate_it_needs() {
        let corpus = BTreeMap::new();
        let v = judge_l4(&L4Inputs {
            main: &[],
            tight: &[],
            schema_cases: &[],
            corpus: &corpus,
            server_exit: [Some(0), Some(0)],
            bonsai_sha256: "x",
        });
        assert!(!v.pass);
        assert!(v.failures().iter().any(|f| f.starts_with("G3-chat")));
        assert!(
            v.failures()
                .iter()
                .any(|f| f.starts_with("G13-json-schema-20"))
        );
    }

    #[test]
    fn median_of_even_and_odd() {
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![4.0, 1.0, 2.0, 3.0]), 2.5);
        assert!(median(vec![]).is_nan());
    }
}
