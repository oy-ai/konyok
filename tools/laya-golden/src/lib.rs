// SPDX-License-Identifier: Apache-2.0

//! The Laya golden corpus (task `golden-laya`, ARCHITECTURE.md §10.3, DoD L1).
//!
//! Recorded by `tools/laya-golden/scripts/record.sh` (Python, in containers) from
//! - the **live** `the reference server` (`laya[serve]==0.3.10`, mTLS + bearer, the reference client's client config, read-only), twice (A/A);
//! - the **reference image** `laya-reference:0.3.10` on the same checkpoints with `LAYA_THREADS=4`:
//!   its own HTTP server (rounded replies and the throughput baseline) and an in-process observer that keeps the
//!   token ids, marker positions, raw logits and **unrounded** probabilities, twice (A/A).
//!
//! Files (`golden/laya/`, committed; no secrets — the bearer and keys are only referenced by path):
//! - `requests.jsonl` — the generated requests (`py/gen_cases.py`), the input of every run;
//! - `corpus.jsonl` — one [`Case`] per request with every recording;
//! - `summary.json` — counts, A/A and live-vs-image spreads (the empirical floor under the 1e-3 bar), near-tie
//!   counts, the throughput baseline, provenance (weights sha256, versions, threads, load);
//! - `tls_facts.json` — certificate chain, SANs, key formats of the live wire.
//!
//! [`compare::compare_reply`] is the L1 check of a candidate reply against a case.

pub mod compare;
pub mod coverage;

use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The default corpus directory: `$KONYOK_LAYA_GOLDEN`, else `<workspace>/golden/laya`.
pub fn golden_dir() -> PathBuf {
    match std::env::var_os("KONYOK_LAYA_GOLDEN") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/laya"),
    }
}

/// How the recorder authenticated a request. The bearer itself is never stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Auth {
    /// `Authorization: Bearer <the key from the key file>`.
    Valid,
    /// No `Authorization` header.
    None,
    /// A fixed, obviously fake bearer.
    Wrong,
}

/// One request as sent to `POST /v1/systemone`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub auth: Auth,
    /// The JSON body (any JSON value, including non-objects for the 400 cases).
    #[serde(default)]
    pub body: Option<Value>,
    /// A literal body (malformed JSON cases); set instead of `body`.
    #[serde(default)]
    pub raw_body: Option<String>,
}

impl Request {
    /// The body to send: `raw_body` verbatim, else `body` as compact JSON with its key order kept (the recorder
    /// sent `json.dumps(body, ensure_ascii=False)`; only insignificant whitespace differs).
    pub fn body_bytes(&self) -> Result<Vec<u8>> {
        match (&self.raw_body, &self.body) {
            (Some(raw), _) => Ok(raw.as_bytes().to_vec()),
            (None, Some(b)) => serde_json::to_vec(b).map_err(|e| Error::Internal(e.to_string())),
            (None, None) => Err(Error::Format(
                "request has neither body nor raw_body".into(),
            )),
        }
    }
}

/// One recorded HTTP reply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HttpReply {
    pub status: u16,
    /// Parsed JSON, or the raw text when the reply was not JSON.
    pub body: Value,
    #[serde(default)]
    pub latency_ms: Option<f64>,
}

/// Question type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QType {
    Choice,
    Score,
    Noul,
}

/// One question row of the reference forward (one row of the model batch), unrounded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub qid: String,
    pub qtype: QType,
    /// Number of options (= markers that fit).
    pub k: usize,
    /// Input token ids of this row (unpadded; `len()` = this row's attention length).
    pub ids: Vec<u32>,
    /// `[MASK]` marker positions in `ids`.
    pub markers: Vec<u32>,
    /// The temperature applied (bucket `type:k`, else per type, clamped to [0.5, 5]).
    pub temperature: f64,
    /// Raw option logits (f32, before temperature).
    pub logits: Vec<f32>,
    /// Raw act-head logits (f32, 2 values).
    pub act_logits: Vec<f32>,
    /// Unrounded option probabilities (softmax of logits / temperature, in f32 as the reference computes them).
    pub probs: Vec<f64>,
    pub act_probability: f64,
    pub confidence: f64,
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub noul: Option<f64>,
    /// Option labels in order (choice: criteria keys; score: "0".."k-1"; noul: empty).
    #[serde(default)]
    pub labels: Vec<String>,
}

/// The in-process reference recording of a case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageRecord {
    /// 200, 422, or `None` when the case never reaches the model (400/401/body errors).
    pub status: Option<u16>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub routing: Option<Value>,
    #[serde(default)]
    pub input_tokens: Option<u64>,
    /// Padded batch length of the reference forward.
    #[serde(default)]
    pub seq_len: Option<u64>,
    #[serde(default)]
    pub forward_ms: Option<f64>,
    #[serde(default)]
    pub call_ms: Option<f64>,
    #[serde(default)]
    pub rows: Vec<Row>,
    /// The unrounded values round (4 decimals) to the reference's own answer.
    #[serde(default)]
    pub rounding_ok: Option<bool>,
}

/// The second (A/A) in-process recording, values only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageAa {
    pub status: Option<u16>,
    #[serde(default)]
    pub rows: Vec<AaRow>,
}

/// A/A values of one row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AaRow {
    pub qid: String,
    pub logits: Vec<f32>,
    pub probs: Vec<f64>,
    pub act_probability: f64,
}

/// A reply without latency (the live A/A run).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reply {
    pub status: u16,
    pub body: Value,
}

/// One corpus case with every recording.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Case {
    pub id: String,
    pub tags: Vec<String>,
    pub request: Request,
    /// The live server, run 1: THE reference reply for L1.
    pub live: HttpReply,
    /// The live server, run 2 (A/A).
    pub live_aa: Reply,
    /// The reference image's own HTTP server, 4 threads.
    pub image_http: HttpReply,
    /// The reference image in process: token ids, routing, unrounded values.
    pub image: ImageRecord,
    pub image_aa: ImageAa,
    /// The routed checkpoint (`english` / `multilingual`) from the live reply; `None` for errors.
    #[serde(default)]
    pub checkpoint: Option<String>,
}

impl Case {
    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }

    /// The live reply's `answers` object, when the call succeeded.
    pub fn live_answers(&self) -> Option<&serde_json::Map<String, Value>> {
        if self.live.status != 200 {
            return None;
        }
        self.live.body.get("answers")?.as_object()
    }
}

fn read(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| Error::io(path.display().to_string(), e))
}

/// Read `corpus.jsonl` from `dir`.
pub fn load_corpus(dir: &Path) -> Result<Vec<Case>> {
    let path = dir.join("corpus.jsonl");
    let text = read(&path)?;
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(n, l)| {
            serde_json::from_str(l)
                .map_err(|e| Error::Format(format!("{}:{}: {e}", path.display(), n + 1)))
        })
        .collect()
}

/// Read a JSON file of the corpus dir (`summary.json`, `tls_facts.json`) as an untyped value.
pub fn load_json(dir: &Path, name: &str) -> Result<Value> {
    let path = dir.join(name);
    serde_json::from_str(&read(&path)?)
        .map_err(|e| Error::Format(format!("{}: {e}", path.display())))
}

/// Text that must never appear in a committed golden file: PEM private keys and real bearers (certificates are
/// public and allowed).
/// Returns a description of every hit. `allowed_bearers` lists fake bearers that are fine.
pub fn find_secrets(text: &str, allowed_bearers: &[&str]) -> Vec<String> {
    let mut hits = Vec::new();
    let pem = format!("PRIVATE KEY{}", "-".repeat(5));
    if text.contains(&pem) {
        hits.push("PEM private key block".to_string());
    }
    let mut rest = text;
    while let Some(i) = rest.find("Bearer ") {
        let tail = &rest[i + "Bearer ".len()..];
        let token: String = tail
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || "-_.=+/".contains(*c))
            .collect();
        if token.len() >= 16 && !allowed_bearers.contains(&token.as_str()) {
            hits.push(format!(
                "bearer-like token of {} characters after `Bearer `",
                token.len()
            ));
        }
        rest = tail;
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_scanner() {
        assert!(find_secrets("nothing here", &[]).is_empty());
        assert_eq!(
            find_secrets(
                &format!("{0}BEGIN {1} KEY{0}\nabc", "-".repeat(5), "PRIVATE"),
                &[]
            )
            .len(),
            1
        );
        assert_eq!(
            find_secrets(&format!("Authorization: Bearer {}", "a".repeat(32)), &[]).len(),
            1
        );
        assert!(find_secrets("Bearer <token>", &[]).is_empty());
        assert!(
            find_secrets(
                "Bearer not-the-key-golden-laya",
                &["not-the-key-golden-laya"]
            )
            .is_empty()
        );
    }

    #[test]
    fn body_bytes() {
        let r = Request {
            auth: Auth::Valid,
            body: Some(serde_json::json!({"b": 1, "a": "ы"})),
            raw_body: None,
        };
        assert_eq!(r.body_bytes().unwrap(), "{\"b\":1,\"a\":\"ы\"}".as_bytes());
        let raw = Request {
            auth: Auth::None,
            body: None,
            raw_body: Some("{".into()),
        };
        assert_eq!(raw.body_bytes().unwrap(), b"{");
        let none = Request {
            auth: Auth::None,
            body: None,
            raw_body: None,
        };
        assert!(none.body_bytes().is_err());
    }
}
