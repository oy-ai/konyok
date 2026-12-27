// SPDX-License-Identifier: Apache-2.0

//! The L1 check of one candidate `/v1/systemone` reply against a recorded case (DoD L1, rust-plan §M1a acceptance).
//!
//! The reference is the **live** reply (`Case::live`, rounded to 4 decimals by laya-serve). Checked:
//! - the HTTP status;
//! - the JSON shape: the set of field paths with value kinds (numbers are one kind), question ids and labels
//!   included — "same JSON fields";
//! - the routed checkpoint (`routing.model`; the full `routing` object is reported separately);
//! - `usage.input_tokens`;
//! - every number (`probabilities.*`, `score`, `noul`, `confidence`, `action.act_probability`) within
//!   `prob_abs` (1e-3);
//! - the argmax of every choice / score question and the `noul >= 0.5` side, except where the reference's top-2
//!   gap (or distance from 0.5) is below `near_tie` (2e-3).

use crate::Case;
use serde_json::{Map, Value};
use std::collections::BTreeSet;

/// Pre-registered L1 tolerances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerances {
    pub prob_abs: f64,
    pub near_tie: f64,
}

impl Default for Tolerances {
    fn default() -> Self {
        Self {
            prob_abs: 1e-3,
            near_tie: 2e-3,
        }
    }
}

/// The outcome of one comparison.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Verdict {
    pub status_ok: bool,
    /// Field paths present in only one of the two replies (`-` reference only, `+` candidate only).
    pub shape_diff: Vec<String>,
    pub routing_model_ok: bool,
    /// The whole `routing` object (reason text, detection numbers) is equal.
    pub routing_full_ok: bool,
    pub input_tokens_ok: bool,
    /// Largest |candidate - reference| over every number, and where.
    pub max_abs: f64,
    pub worst: Option<String>,
    /// Numbers outside `prob_abs`.
    pub over_tol: Vec<String>,
    /// Argmax / side flips outside the near-tie band (failures).
    pub argmax_flips: Vec<String>,
    /// Flips inside the near-tie band (allowed, reported).
    pub near_tie_flips: Vec<String>,
}

impl Verdict {
    /// Every L1 per-case criterion holds.
    pub fn pass(&self) -> bool {
        self.status_ok
            && self.shape_diff.is_empty()
            && self.routing_model_ok
            && self.input_tokens_ok
            && self.over_tol.is_empty()
            && self.argmax_flips.is_empty()
    }
}

/// Field paths of a JSON value with their kinds; list items collapse to `[]`.
pub fn shape(v: &Value) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    walk(v, String::new(), &mut out);
    out
}

fn walk(v: &Value, prefix: String, out: &mut BTreeSet<String>) {
    match v {
        Value::Object(m) => {
            out.insert(format!("{prefix}{{}}"));
            for (k, x) in m {
                walk(x, format!("{prefix}.{k}"), out);
            }
        }
        Value::Array(a) => {
            out.insert(format!("{prefix}[]"));
            for x in a {
                walk(x, format!("{prefix}[]"), out);
            }
        }
        Value::Null => {
            out.insert(format!("{prefix}:null"));
        }
        Value::Bool(_) => {
            out.insert(format!("{prefix}:bool"));
        }
        Value::Number(_) => {
            out.insert(format!("{prefix}:num"));
        }
        Value::String(_) => {
            out.insert(format!("{prefix}:str"));
        }
    }
}

/// Every numeric output of a reply's `answers`, keyed `<qid>.<field>` (probabilities: `<qid>.p.<label>`).
pub fn numbers(answers: &Map<String, Value>) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    for (qid, a) in answers {
        for k in ["score", "noul", "confidence"] {
            if let Some(x) = a.get(k).and_then(Value::as_f64) {
                out.push((format!("{qid}.{k}"), x));
            }
        }
        if let Some(x) = a
            .get("action")
            .and_then(|x| x.get("act_probability"))
            .and_then(Value::as_f64)
        {
            out.push((format!("{qid}.act_probability"), x));
        }
        if let Some(p) = a.get("probabilities").and_then(Value::as_object) {
            for (lab, x) in p {
                if let Some(x) = x.as_f64() {
                    out.push((format!("{qid}.p.{lab}"), x));
                }
            }
        }
    }
    out
}

/// (argmax label, top-2 gap) of a probabilities object; first maximum wins, as numpy's argmax.
fn argmax(p: &Map<String, Value>) -> Option<(String, f64)> {
    let vals: Vec<(&String, f64)> = p
        .iter()
        .filter_map(|(k, v)| v.as_f64().map(|x| (k, x)))
        .collect();
    let mut best: Option<(&String, f64)> = None;
    for (k, x) in &vals {
        if best.is_none_or(|(_, b)| *x > b) {
            best = Some((k, *x));
        }
    }
    let (k, top) = best?;
    let second = vals
        .iter()
        .filter(|(kk, _)| *kk != k)
        .map(|(_, x)| *x)
        .fold(f64::NEG_INFINITY, f64::max);
    let gap = if second.is_finite() {
        top - second
    } else {
        1.0
    };
    Some((k.clone(), gap))
}

/// Compare a candidate reply (`status`, parsed `body`) with the case's live reply.
pub fn compare_reply(case: &Case, status: u16, body: &Value, tol: &Tolerances) -> Verdict {
    let reference = &case.live;
    let mut v = Verdict {
        status_ok: status == reference.status,
        ..Verdict::default()
    };
    let (rs, cs) = (shape(&reference.body), shape(body));
    v.shape_diff = rs
        .difference(&cs)
        .map(|p| format!("-{p}"))
        .chain(cs.difference(&rs).map(|p| format!("+{p}")))
        .collect();
    let routing = |b: &Value| b.get("routing").cloned();
    v.routing_full_ok = routing(&reference.body) == routing(body);
    let model = |b: &Value| b.get("routing").and_then(|r| r.get("model")).cloned();
    v.routing_model_ok = model(&reference.body) == model(body);
    let tokens = |b: &Value| b.get("usage").and_then(|u| u.get("input_tokens")).cloned();
    v.input_tokens_ok = tokens(&reference.body) == tokens(body);

    let (Some(ra), Some(ca)) = (
        reference.body.get("answers").and_then(Value::as_object),
        body.get("answers").and_then(Value::as_object),
    ) else {
        return v;
    };
    let cand: std::collections::HashMap<String, f64> = numbers(ca).into_iter().collect();
    for (key, r) in numbers(ra) {
        let Some(c) = cand.get(&key) else {
            continue;
        };
        let d = (c - r).abs();
        if v.worst.is_none() || d > v.max_abs {
            v.max_abs = d;
            v.worst = Some(key.clone());
        }
        if d > tol.prob_abs || d.is_nan() {
            v.over_tol.push(format!("{key}: |{c} - {r}| = {d:.3e}"));
        }
    }
    for (qid, r) in ra {
        let Some(c) = ca.get(qid) else { continue };
        if let (Some(rn), Some(cn)) = (
            r.get("noul").and_then(Value::as_f64),
            c.get("noul").and_then(Value::as_f64),
        ) {
            if (rn >= 0.5) != (cn >= 0.5) {
                let what = format!("{qid}: noul {rn} vs {cn}");
                if (rn - 0.5).abs() < tol.near_tie {
                    v.near_tie_flips.push(what);
                } else {
                    v.argmax_flips.push(what);
                }
            }
            continue;
        }
        let (Some(rp), Some(cp)) = (
            r.get("probabilities").and_then(Value::as_object),
            c.get("probabilities").and_then(Value::as_object),
        ) else {
            continue;
        };
        let (Some((rk, gap)), Some((ck, _))) = (argmax(rp), argmax(cp)) else {
            continue;
        };
        if rk != ck {
            let what = format!("{qid}: argmax {rk} vs {ck} (reference top-2 gap {gap:.1e})");
            if gap < tol.near_tie {
                v.near_tie_flips.push(what);
            } else {
                v.argmax_flips.push(what);
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Auth, Case, HttpReply, ImageAa, ImageRecord, Reply, Request};
    use serde_json::json;

    fn case(body: Value) -> Case {
        Case {
            id: "t".into(),
            tags: vec![],
            request: Request {
                auth: Auth::Valid,
                body: Some(json!({})),
                raw_body: None,
            },
            live: HttpReply {
                status: 200,
                body: body.clone(),
                latency_ms: None,
            },
            live_aa: Reply {
                status: 200,
                body: body.clone(),
            },
            image_http: HttpReply {
                status: 200,
                body,
                latency_ms: None,
            },
            image: ImageRecord {
                status: Some(200),
                detail: None,
                routing: None,
                input_tokens: None,
                seq_len: None,
                forward_ms: None,
                call_ms: None,
                rows: vec![],
                rounding_ok: None,
            },
            image_aa: ImageAa {
                status: Some(200),
                rows: vec![],
            },
            checkpoint: Some("english".into()),
        }
    }

    fn reply(pa: f64, pb: f64, noul: f64) -> Value {
        json!({"model": "laya-rl-agent",
               "answers": {
                   "c": {"type": "choice", "choice": if pa >= pb { "a" } else { "b" },
                         "probabilities": {"a": pa, "b": pb}, "confidence": 0.5,
                         "action": {"act_probability": 1.0}},
                   "n": {"type": "noul", "noul": noul, "confidence": 0.9, "action": {"act_probability": 1.0}}},
               "usage": {"input_tokens": 10, "output_tokens": 0},
               "routing": {"model": "english", "reason": "English Latin text"}})
    }

    #[test]
    fn identical_passes() {
        let c = case(reply(0.6, 0.4, 0.1));
        let v = compare_reply(&c, 200, &reply(0.6, 0.4, 0.1), &Tolerances::default());
        assert!(v.pass(), "{v:?}");
        assert_eq!(v.max_abs, 0.0);
        assert!(v.routing_full_ok);
    }

    #[test]
    fn small_drift_passes_large_fails() {
        let c = case(reply(0.6, 0.4, 0.1));
        let ok = compare_reply(&c, 200, &reply(0.6009, 0.3991, 0.1), &Tolerances::default());
        assert!(ok.pass(), "{ok:?}");
        let bad = compare_reply(&c, 200, &reply(0.602, 0.398, 0.1), &Tolerances::default());
        assert!(!bad.pass());
        assert_eq!(bad.over_tol.len(), 2);
        assert!(bad.worst.is_some());
    }

    #[test]
    fn near_tie_flip_allowed_real_flip_not() {
        let c = case(reply(0.5005, 0.4995, 0.4995));
        let v = compare_reply(
            &c,
            200,
            &reply(0.4995, 0.5005, 0.5004),
            &Tolerances::default(),
        );
        assert!(v.argmax_flips.is_empty(), "{v:?}");
        assert_eq!(v.near_tie_flips.len(), 2);
        assert!(v.pass());
        let tol = Tolerances {
            prob_abs: 1.0,
            near_tie: 2e-3,
        };
        let far = case(reply(0.7, 0.3, 0.2));
        let w = compare_reply(&far, 200, &reply(0.3, 0.7, 0.8), &tol);
        assert_eq!(w.argmax_flips.len(), 2);
        assert!(!w.pass());
    }

    #[test]
    fn shape_status_routing_tokens() {
        let c = case(reply(0.6, 0.4, 0.1));
        let mut b = reply(0.6, 0.4, 0.1);
        b["extra"] = json!(1);
        b["routing"]["model"] = json!("multilingual");
        b["usage"]["input_tokens"] = json!(11);
        let v = compare_reply(&c, 422, &b, &Tolerances::default());
        assert!(!v.status_ok);
        assert_eq!(v.shape_diff, vec!["+.extra:num".to_string()]);
        assert!(!v.routing_model_ok);
        assert!(!v.input_tokens_ok);
        assert!(!v.pass());
    }

    #[test]
    fn error_replies_compare_by_shape() {
        let mut c = case(json!({"detail": "question 'q': unknown type"}));
        c.live.status = 422;
        let v = compare_reply(
            &c,
            422,
            &json!({"detail": "other text"}),
            &Tolerances::default(),
        );
        assert!(v.pass(), "{v:?}");
        let w = compare_reply(&c, 422, &json!({"error": "x"}), &Tolerances::default());
        assert!(!w.pass());
    }
}
