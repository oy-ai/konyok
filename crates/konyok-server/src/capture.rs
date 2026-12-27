// SPDX-License-Identifier: Apache-2.0

//! Opt-in request capture, the data source of sleep-time tuning (docs/rfc/sleep-tune.md §Data
//! flow): the `[capture]` config decides who consents, every captured request appends one JSONL
//! row to `<data_dir>/capture/<model>/<yyyy-mm-dd>.jsonl`, redaction runs before the write and the
//! retention purge runs at startup and daily. Capture is never on by default: a request is
//! captured only when `enabled = true`, the request carries `x-konyok-capture: opt-in` and either
//! its API key is on the allow-list or its zone is on the zone allow-list and claimed by a trusted
//! front end. Every row's `consent` field records how consent was proven (`"opt_in"` for an
//! allow-listed identity, `"zone-proven"` for a trusted front end's zone claim); consumers that
//! build training datasets filter rows on this field. The client address and headers are never
//! stored and no captured body is logged.

use crate::activity::rfc3339;
use axum::http::HeaderMap;
use konyok_core::{Error, Result};
use konyok_loader::source::sha256_hex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::SystemTime;

/// The request header that opts one request in (`x-konyok-capture: opt-in`).
pub const CAPTURE_HEADER: &str = "x-konyok-capture";
/// The request header that names the request's zone, for zone consent.
pub const ZONE_HEADER: &str = "x-konyok-zone";
/// The only value the capture header carries.
pub const CONSENT_OPT_IN: &str = "opt-in";
/// Shard files older than this many days are purged (docs/rfc/sleep-tune.md §Safety).
pub const DEFAULT_RETENTION_DAYS: u64 = 30;

fn lock<Guard>(guard: &Mutex<Guard>) -> MutexGuard<'_, Guard> {
    guard
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The `[capture]` section of serve.toml: consent allow-lists and retention. Capture is off
/// unless `enabled`, and the consent header is honoured only when it is; `data_dir` is required
/// when `enabled`. `allow_keys` are API keys (bearer tokens) that gave consent, `allow_zones` the
/// zones (a request's `x-konyok-zone` header), `zone_trusted_keys` the dedicated bearers whose
/// zone claims may prove consent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CapturePolicy {
    pub enabled: bool,
    pub data_dir: Option<PathBuf>,
    pub retention_days: u64,
    pub allow_keys: Vec<String>,
    pub allow_zones: Vec<String>,
    /// Dedicated bearer tokens of trusted front ends. While the list is non-empty, a request's
    /// `x-konyok-zone` header proves zone consent only when that request presents one of these
    /// bearers; a zone claim from anyone else is ignored. An empty list declares no trusted front
    /// end and the zone allow-list keeps its legacy meaning. A deployment fronted by mTLS (a
    /// listener's `tls.client_ca`) verifies every client certificate at the handshake and needs no
    /// entry here.
    pub zone_trusted_keys: Vec<String>,
}

impl Default for CapturePolicy {
    fn default() -> Self {
        CapturePolicy {
            enabled: false,
            data_dir: None,
            retention_days: DEFAULT_RETENTION_DAYS,
            allow_keys: Vec::new(),
            allow_zones: Vec::new(),
            zone_trusted_keys: Vec::new(),
        }
    }
}

/// How one captured row's consent was proven: the value of the row's `consent` field, which
/// consumers that build training datasets filter on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsentProof {
    /// An identity on the consent allow-list: an API key bearer (`allow_keys`), or a zone
    /// (`allow_zones`) claimed while no trusted front end is declared. The field value is
    /// `opt_in`.
    AllowList,
    /// A zone claim presented by a trusted front end (a `zone_trusted_keys` bearer). The field
    /// value is `zone-proven`.
    TrustedZone,
}

impl ConsentProof {
    /// The row's `consent` field value.
    pub fn as_str(self) -> &'static str {
        match self {
            ConsentProof::AllowList => "opt_in",
            ConsentProof::TrustedZone => "zone-proven",
        }
    }
}

/// The capture store: consent checks, redaction, shard writes and the retention purge.
#[derive(Debug)]
pub struct Capture {
    policy: CapturePolicy,
    root: Option<PathBuf>,
    last_purge: Mutex<Option<String>>,
}

impl Capture {
    /// The store of one policy: the shard root and the startup retention purge when enabled.
    pub fn open(policy: &CapturePolicy) -> Result<Capture> {
        if !policy.enabled {
            return Ok(Capture {
                policy: policy.clone(),
                root: None,
                last_purge: Mutex::new(None),
            });
        }
        let data_dir = policy
            .data_dir
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("[capture]: enabled needs data_dir".to_string()))?;
        let root = data_dir.join("capture");
        fs::create_dir_all(&root).map_err(|error| {
            Error::Internal(format!("capture shard root {}: {error}", root.display()))
        })?;
        let capture = Capture {
            policy: policy.clone(),
            root: Some(root),
            last_purge: Mutex::new(None),
        };
        capture.purge_expired();
        *lock(&capture.last_purge) = Some(today());
        Ok(capture)
    }

    /// The consent of one request: its identity (API key or zone) and how consent was proven,
    /// `None` without consent. The capture header must say `opt-in` and then either the bearer is
    /// on `allow_keys`, or the zone is on `allow_zones` and the claim comes from a trusted front
    /// end: once `zone_trusted_keys` names any bearer, the request must present one of them (a
    /// zone claim from anyone else is ignored); with the list empty, no trusted front end is
    /// declared and the zone allow-list keeps its legacy meaning.
    fn consent(&self, headers: &HeaderMap) -> Option<(String, ConsentProof)> {
        if !self.policy.enabled {
            return None;
        }
        let opted_in = headers
            .get(CAPTURE_HEADER)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.trim().eq_ignore_ascii_case(CONSENT_OPT_IN));
        if !opted_in {
            return None;
        }
        let bearer = |value: &str| {
            let (scheme, token) = value.split_once(' ')?;
            scheme
                .eq_ignore_ascii_case("bearer")
                .then(|| token.trim().to_string())
        };
        let key = headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(bearer)
            .filter(|token| !token.is_empty());
        if key
            .as_ref()
            .is_some_and(|identity| self.policy.allow_keys.iter().any(|entry| entry == identity))
        {
            return key.map(|identity| (identity, ConsentProof::AllowList));
        }
        let zone = headers
            .get(ZONE_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string)
            .filter(|name| !name.is_empty())
            .filter(|name| self.policy.allow_zones.iter().any(|entry| entry == name));
        let zone = zone?;
        if self.policy.zone_trusted_keys.is_empty() {
            return Some((zone, ConsentProof::AllowList));
        }
        let trusted = key.as_ref().is_some_and(|identity| {
            self.policy
                .zone_trusted_keys
                .iter()
                .any(|entry| entry == identity)
        });
        if trusted {
            return Some((zone, ConsentProof::TrustedZone));
        }
        None
    }

    /// One captured request appends its row (docs/rfc/sleep-tune.md §Data flow: `messages` is the
    /// redacted history through this turn; `tokens`, `spec` and `teacher` stay null; `consent`
    /// records how consent was proven, see [`ConsentProof`]); `false` when nothing was captured
    /// (no consent, no messages, or the write failed). The request body is never logged.
    pub fn record_request(&self, model: &str, body: &[u8], headers: &HeaderMap) -> bool {
        let Some((identity, proof)) = self.consent(headers) else {
            return false;
        };
        let Some(root) = &self.root else {
            return false;
        };
        let Ok(parsed) = serde_json::from_slice::<Value>(body) else {
            return false;
        };
        let Some(messages) = parsed.get("messages").and_then(Value::as_array) else {
            return false;
        };
        self.maybe_purge();
        let mut redacted = Value::Array(messages.clone());
        let (rules, hits) = redact_value(&mut redacted);
        let timestamp = rfc3339(SystemTime::now());
        let conversation = messages
            .iter()
            .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))
            .and_then(|message| message.get("content").and_then(Value::as_str))
            .map(str::to_string)
            .unwrap_or_else(|| serde_json::to_string(messages).unwrap_or_default());
        let role = messages
            .last()
            .and_then(|message| message.get("role").and_then(Value::as_str))
            .unwrap_or("assistant");
        let row = serde_json::json!({
            "v": 1,
            "ts": timestamp.clone(),
            "tenant": format!("sha256:{}", sha256_hex(identity.as_bytes())),
            "conversation": format!("sha256:{}", sha256_hex(conversation.as_bytes())),
            "turn": messages.len(),
            "role": role,
            "messages": redacted,
            "tokens": Value::Null,
            "consent": proof.as_str(),
            "redaction": {"rules": rules, "hits": hits},
            "model": model,
            "spec": Value::Null,
            "teacher": Value::Null,
        });
        let Ok(line) = serde_json::to_string(&row) else {
            return false;
        };
        let dir = root.join(dir_name(model));
        let shard = dir.join(format!("{}.jsonl", &timestamp[..10]));
        if fs::create_dir_all(&dir).is_err() {
            return false;
        }
        let mut file = match fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&shard)
        {
            Ok(file) => file,
            Err(error) => {
                tracing::warn!("capture shard {} not writable: {error}", shard.display());
                return false;
            }
        };
        if file.write_all(line.as_bytes()).is_ok() && file.write_all(b"\n").is_ok() {
            true
        } else {
            tracing::warn!("capture shard write failed for {model}");
            false
        }
    }

    /// Shard files whose date is older than `retention_days` days are deleted, and so are model
    /// directories left empty. Returns how many files were deleted.
    pub fn purge_expired(&self) -> usize {
        let Some(root) = &self.root else {
            return 0;
        };
        let cutoff = today_days() - i64::try_from(self.policy.retention_days).unwrap_or(i64::MAX);
        let mut deleted = 0;
        let Ok(models) = fs::read_dir(root) else {
            return 0;
        };
        for model in models.flatten() {
            let Ok(entries) = fs::read_dir(model.path()) else {
                continue;
            };
            let mut empty = true;
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if file_day(&name).is_some_and(|day| day < cutoff)
                    && fs::remove_file(entry.path()).is_ok()
                {
                    deleted += 1;
                } else {
                    empty = false;
                }
            }
            if empty {
                let _ = fs::remove_dir(model.path());
            }
        }
        deleted
    }

    /// The daily purge: expired shards go once per UTC day, whenever the engine is asked to
    /// capture.
    fn maybe_purge(&self) {
        let day = today();
        if lock(&self.last_purge).as_deref() == Some(day.as_str()) {
            return;
        }
        self.purge_expired();
        *lock(&self.last_purge) = Some(day);
    }
}

/// The placeholder that replaces one secret.
const REDACTED: &str = "[redacted]";

/// One secret per rule of the table: `sk-` keys, AWS keys, private-key blocks, bearer tokens and
/// URL credentials. Returns the redacted text, the rules that hit (deduplicated, in first-hit
/// order) and the number of replacements.
fn redact_text(text: &str) -> (String, Vec<String>, usize) {
    let mut out = String::with_capacity(text.len());
    let mut rules: Vec<String> = Vec::new();
    let mut hits = 0usize;
    let mut pos = 0;
    while pos < text.len() {
        match rule_at(text, pos) {
            Some((end, name)) => {
                if !rules.iter().any(|rule| rule == name) {
                    rules.push(name.to_string());
                }
                hits += 1;
                out.push_str(REDACTED);
                pos = end;
            }
            None => {
                let ch = match text[pos..].chars().next() {
                    Some(ch) => ch,
                    None => break,
                };
                out.push(ch);
                pos += ch.len_utf8();
            }
        }
    }
    (out, rules, hits)
}

/// Redacts every string inside `value` in place, returning the rule hits.
fn redact_value(value: &mut Value) -> (Vec<String>, usize) {
    let mut rules = Vec::new();
    let mut hits = 0;
    match value {
        Value::String(text) => {
            let (redacted, more, count) = redact_text(text);
            *value = Value::String(redacted);
            hits = count;
            merge_rules(&mut rules, more);
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                let (more, count) = redact_value(item);
                hits += count;
                merge_rules(&mut rules, more);
            }
        }
        Value::Object(map) => {
            for item in map.values_mut() {
                let (more, count) = redact_value(item);
                hits += count;
                merge_rules(&mut rules, more);
            }
        }
        _ => {}
    }
    (rules, hits)
}

fn merge_rules(rules: &mut Vec<String>, more: Vec<String>) {
    for rule in more {
        if !rules.iter().any(|existing| existing == &rule) {
            rules.push(rule);
        }
    }
}

/// The rule that matches at `pos`, and where the match ends.
fn rule_at(text: &str, pos: usize) -> Option<(usize, &'static str)> {
    let rest = &text[pos..];
    if let Some(end) = private_key_end(rest) {
        return Some((pos + end, "private-key"));
    }
    if at_boundary(text, pos) {
        if let Some(end) = secret_key_at(rest, "AKIA", 16, |byte| {
            byte.is_ascii_uppercase() || byte.is_ascii_digit()
        }) {
            return Some((pos + end, "aws-key"));
        }
        if let Some(end) = secret_key_at(rest, "sk-", 16, |byte| {
            byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'
        }) {
            return Some((pos + end, "sk-key"));
        }
    }
    if let Some(end) = bearer_at(rest) {
        return Some((pos + end, "bearer"));
    }
    if pos >= 3
        && text.as_bytes()[pos - 3..pos] == *b"://"
        && let Some(end) = credentials_at(rest)
    {
        return Some((pos + end, "url-credentials"));
    }
    None
}

/// A key of `prefix` followed by at least `min` key characters: the match end, `None` when the
/// text at `rest` is not such a key.
fn secret_key_at(rest: &str, prefix: &str, min: usize, accept: fn(u8) -> bool) -> Option<usize> {
    if !rest.starts_with(prefix) {
        return None;
    }
    let mut end = prefix.len();
    for byte in rest[end..].bytes() {
        if accept(byte) {
            end += 1;
        } else {
            break;
        }
    }
    (end - prefix.len() >= min).then_some(end)
}

/// A `Bearer <token>` scheme: the match end after the token, `None` without one.
fn bearer_at(rest: &str) -> Option<usize> {
    if !rest
        .get(..6)
        .is_some_and(|head| head.eq_ignore_ascii_case("bearer"))
    {
        return None;
    }
    let after = &rest[6..];
    let lead = after
        .bytes()
        .take_while(|byte| *byte == b' ' || *byte == b'\t')
        .count();
    if lead == 0 {
        return None;
    }
    let token_end = after[lead..]
        .bytes()
        .take_while(|byte| !byte.is_ascii_whitespace())
        .count();
    (token_end > 0).then_some(6 + lead + token_end)
}

/// URL credentials at the head of `rest` (a `://` precedes `pos` in the text): the end of the
/// credentials at the `@`, `None` without a `user:password` pair.
fn credentials_at(rest: &str) -> Option<usize> {
    let mut at_mark = None;
    for (index, byte) in rest.bytes().enumerate() {
        match byte {
            b'@' => {
                at_mark = Some(index);
                break;
            }
            b'/' | b'?' | b'#' | b' ' | b'\t' | b'\n' | b'\r' => break,
            _ => {}
        }
    }
    (at_mark.is_some_and(|at| rest[..at].contains(':'))).then_some(at_mark?)
}

/// True when `pos` starts a token: no letter or digit before it.
fn at_boundary(text: &str, pos: usize) -> bool {
    pos == 0 || !text.as_bytes()[pos - 1].is_ascii_alphanumeric()
}

/// Where a private-key block starting at the head of `rest` ends (the whole block, its END line
/// included), `None` when the header is not a private key.
fn private_key_end(rest: &str) -> Option<usize> {
    if !rest.starts_with("-----BEGIN") {
        return None;
    }
    let header_end = rest.find('\n').unwrap_or(rest.len());
    if !rest[..header_end].contains("PRIVATE KEY") {
        return None;
    }
    match rest[header_end..].find("-----END") {
        Some(index) => {
            let end_line = rest[header_end + index..]
                .find('\n')
                .map(|index| header_end + index + 1);
            Some(end_line.unwrap_or(rest.len()))
        }
        None => Some(rest.len()),
    }
}

/// The shard directory of one model id: every character outside `[A-Za-z0-9_-]` becomes `_`, so a
/// model id can never escape its directory.
fn dir_name(model: &str) -> String {
    let mut name: String = model
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if name.is_empty() {
        name.push_str("unknown");
    }
    name
}

/// The day a shard file's name carries (`<yyyy-mm-dd>.jsonl`), in days since the epoch.
fn file_day(name: &str) -> Option<i64> {
    let stem = name.strip_suffix(".jsonl")?;
    let mut parts = stem.split('-');
    let year: i64 = parts.next()?.parse().ok()?;
    let month: u32 = parts.next()?.parse().ok()?;
    let day: u32 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some(days_from_civil(year, month, day))
}

/// Today's date in UTC (`2026-12-23`).
fn today() -> String {
    rfc3339(SystemTime::now())
        .get(..10)
        .unwrap_or_default()
        .to_string()
}

/// Today in days since the epoch.
fn today_days() -> i64 {
    let date = today();
    let mut parts = date.split('-');
    let year: i64 = parts
        .next()
        .and_then(|part| part.parse().ok())
        .unwrap_or(1970);
    let month: u32 = parts.next().and_then(|part| part.parse().ok()).unwrap_or(1);
    let day: u32 = parts.next().and_then(|part| part.parse().ok()).unwrap_or(1);
    days_from_civil(year, month, day)
}

/// Days since the epoch of one civil date (the inverse of [`crate::activity::rfc3339`]'s calendar
/// math, H. Hinnant).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = if year >= 0 {
        year / 400
    } else {
        (year - 399) / 400
    };
    let era_year = year - era * 400;
    let month_index = i64::from(if month > 2 { month - 3 } else { month + 9 });
    let day_index = (153 * month_index + 2) / 5 + i64::from(day) - 1;
    let era_day = era_year * 365 + era_year / 4 - era_year / 100 + day_index;
    era * 146_097 + era_day - 719_468
}
