// SPDX-License-Identifier: Apache-2.0
// Portions Copyright Convai Innovations (ported from laya 0.3.10, Apache-2.0; see this plugin's NOTICE)

//! Questions and token sequences: ports of `laya.agent.Agent._check_question` / `_to_internal` /
//! `_encode_state` and `laya.common.render_criterion` / `render_options` / `build_sequence`, with
//! the reference's error texts (they become the 422 `detail`).

use crate::py;
use konyok_core::Result;
use serde_json::{Map, Value};

/// `QTYPES` (also the `type_emb` row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QType {
    Choice = 0,
    Score = 1,
    Noul = 2,
}

impl QType {
    pub fn name(self) -> &'static str {
        match self {
            QType::Choice => "choice",
            QType::Score => "score",
            QType::Noul => "noul",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    fn parse(s: &str) -> Option<QType> {
        match s {
            "choice" => Some(QType::Choice),
            "score" => Some(QType::Score),
            "noul" => Some(QType::Noul),
            _ => None,
        }
    }
}

/// A user-facing request error: the reference raises `ValueError`/`TypeError`, the server answers
/// 422 with `str(e)` as `detail`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuestionError(pub String);

impl std::fmt::Display for QuestionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

type QResult<T> = std::result::Result<T, QuestionError>;

fn err<T>(msg: String) -> QResult<T> {
    Err(QuestionError(msg))
}

/// One option label of a `choice` question: the Python dict key it is in the reference.
#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceKey {
    /// The key as a JSON value (`choice` field of the answer).
    pub value: Value,
    /// `str(key)` (prompt text).
    pub text: String,
    /// The key in a JSON object (`probabilities`): `json.dumps` turns `1` into `"1"`, `True` into
    /// `"true"`, `None` into `"null"`.
    pub json_key: String,
}

/// Python hash-equality class of a hashable JSON scalar (`1 == 1.0 == True`).
#[derive(Debug, Clone, PartialEq)]
enum KeyClass {
    Str(String),
    Num(f64),
    None,
}

fn key_of(v: &Value) -> QResult<(ChoiceKey, KeyClass)> {
    let (class, json_key) = match v {
        Value::String(s) => (KeyClass::Str(s.clone()), s.clone()),
        Value::Bool(b) => (KeyClass::Num(if *b { 1.0 } else { 0.0 }), b.to_string()),
        Value::Number(n) => (
            KeyClass::Num(n.as_f64().unwrap_or(f64::NAN)),
            py::json_dumps(v),
        ),
        Value::Null => (KeyClass::None, "null".into()),
        Value::Array(_) => return err("unhashable type: 'list'".into()),
        Value::Object(_) => return err("unhashable type: 'dict'".into()),
    };
    Ok((
        ChoiceKey {
            value: v.clone(),
            text: py::str_of(v),
            json_key,
        },
        class,
    ))
}

/// The normalised question (`Agent._to_internal`).
#[derive(Debug, Clone, PartialEq)]
pub struct Internal {
    pub t: QType,
    /// `ins` (instructions; JSON text when they were not a string).
    pub ins: String,
    pub crit: Crit,
    /// `labels` as given (noul only), `None` when absent.
    pub labels: Option<Value>,
}

/// `crit` per type.
#[derive(Debug, Clone, PartialEq)]
pub enum Crit {
    /// Ordered `(key, description)`; description `None` = no text.
    Choice(Vec<(ChoiceKey, Value)>),
    /// Level descriptions, index 0 first.
    Score(Vec<Value>),
    /// `{str(k).lower(): v}` (insertion order), or `None` when absent.
    Noul(Option<Vec<(String, Value)>>),
}

/// `Agent._check_question(qid, qdef)`.
pub fn check_question(qid: &str, qdef: &Value) -> QResult<()> {
    let q = py::repr_str(qid);
    let Value::Object(d) = qdef else {
        return err(format!(
            "question {q}: definition must be a dict, got {}",
            py::type_name(qdef)
        ));
    };
    let t = d.get("type");
    let qt = match t {
        Some(Value::Array(_)) => return err("unhashable type: 'list'".into()),
        Some(Value::Object(_)) => return err("unhashable type: 'dict'".into()),
        Some(Value::String(s)) => QType::parse(s),
        _ => None,
    };
    let Some(qt) = qt else {
        let shown = t.map_or_else(|| "None".to_string(), py::repr);
        return err(format!(
            "question {q}: unknown type {shown}; use one of ['choice', 'noul', 'score']"
        ));
    };
    if !d.contains_key("instructions") {
        return err(format!(
            "question {q}: no 'instructions'; add the text the model should answer"
        ));
    }
    let crit = d.get("criteria").filter(|c| !c.is_null());
    match qt {
        QType::Choice => match crit {
            Some(Value::Object(m)) if m.is_empty() => {
                return err(format!(
                    "question {q}: a choice question needs at least one criterion"
                ));
            }
            Some(Value::Array(a)) if a.is_empty() => {
                return err(format!(
                    "question {q}: a choice question needs at least one criterion"
                ));
            }
            Some(Value::Object(_)) | Some(Value::Array(_)) => {}
            _ => {
                return err(format!(
                    "question {q}: a choice question takes 'criteria' as a dict of label -> description, or a list of labels"
                ));
            }
        },
        QType::Score => match crit {
            Some(Value::Array(a)) if a.is_empty() => {
                return err(format!(
                    "question {q}: a score question needs at least one level"
                ));
            }
            Some(Value::Array(_)) => {}
            _ => {
                return err(format!(
                    "question {q}: a score question takes 'criteria' as a list of level descriptions, index 0 first"
                ));
            }
        },
        QType::Noul => match crit {
            None | Some(Value::Object(_)) => {}
            Some(_) => {
                return err(format!(
                    "question {q}: a noul question takes 'criteria' as a dict with optional 'true'/'false' descriptions, or omits it"
                ));
            }
        },
    }
    if let Some(labels) = d.get("labels") {
        if qt != QType::Noul {
            return err(format!(
                "question {q}: 'labels' is only supported for noul questions"
            ));
        }
        if let Err(e) = resolve_noul_labels(Some(labels)) {
            return err(format!("question {q}: {e}"));
        }
    }
    Ok(())
}

const NOUL_LABELS_ERR: &str =
    "noul labels must map exactly 'false' and 'true' to distinct non-empty strings";

/// `_resolve_noul_labels(labels)`: `(false_label, true_label)`.
pub fn resolve_noul_labels(labels: Option<&Value>) -> QResult<(String, String)> {
    let labels = match labels {
        None | Some(Value::Null) => return Ok(("false".into(), "true".into())),
        Some(l) => l,
    };
    let Value::Object(m) = labels else {
        return err(NOUL_LABELS_ERR.into());
    };
    if m.len() != 2 || !m.contains_key("false") || !m.contains_key("true") {
        return err(NOUL_LABELS_ERR.into());
    }
    let (Some(Value::String(f)), Some(Value::String(t))) = (m.get("false"), m.get("true")) else {
        return err(NOUL_LABELS_ERR.into());
    };
    let (f, t) = (py::strip(f), py::strip(t));
    if f.is_empty() || t.is_empty() || f == t {
        return err(NOUL_LABELS_ERR.into());
    }
    Ok((f.to_string(), t.to_string()))
}

/// `Agent._to_internal(qdef)` (after [`check_question`] passed).
/// Equal keys of a criteria list collapse onto the first (`{c: None for c in crit}`).
pub fn to_internal(qdef: &Value) -> QResult<Internal> {
    let empty = Map::new();
    let d = qdef.as_object().unwrap_or(&empty);
    let t = d
        .get("type")
        .and_then(Value::as_str)
        .and_then(QType::parse)
        .unwrap_or(QType::Noul);
    let crit = d.get("criteria").filter(|c| !c.is_null());
    let crit = match t {
        QType::Choice => {
            let mut out: Vec<(ChoiceKey, Value)> = Vec::new();
            let mut classes: Vec<KeyClass> = Vec::new();
            match crit {
                Some(Value::Object(m)) => {
                    for (k, v) in m {
                        out.push((
                            ChoiceKey {
                                value: Value::String(k.clone()),
                                text: k.clone(),
                                json_key: k.clone(),
                            },
                            v.clone(),
                        ));
                    }
                }
                Some(Value::Array(a)) => {
                    for c in a {
                        let (key, class) = key_of(c)?;
                        if !classes.contains(&class) {
                            classes.push(class);
                            out.push((key, Value::Null));
                        }
                    }
                }
                _ => {}
            }
            Crit::Choice(out)
        }
        QType::Score => Crit::Score(crit.and_then(Value::as_array).cloned().unwrap_or_default()),
        QType::Noul => Crit::Noul(crit.and_then(Value::as_object).map(|m| {
            let mut out: Vec<(String, Value)> = Vec::new();
            for (k, v) in m {
                let lk = py::lower(k);
                match out.iter_mut().find(|(e, _)| *e == lk) {
                    Some(slot) => slot.1 = v.clone(),
                    None => out.push((lk, v.clone())),
                }
            }
            out
        })),
    };
    let ins = match d.get("instructions") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => py::json_dumps(other),
        None => String::new(),
    };
    Ok(Internal {
        t,
        ins,
        crit,
        labels: d.get("labels").cloned(),
    })
}

/// `render_criterion(value)`.
pub fn render_criterion(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py::json_dumps(other),
    }
}

fn no_text(v: &Value) -> bool {
    matches!(v, Value::Null) || matches!(v, Value::String(s) if s.is_empty())
}

/// `render_options(q)`: option texts in label order (noul: `[false, true]`).
pub fn render_options(q: &Internal) -> QResult<Vec<String>> {
    if q.t != QType::Noul && q.labels.is_some() {
        return err("labels is only supported for noul questions".into());
    }
    Ok(match &q.crit {
        Crit::Choice(items) => items
            .iter()
            .map(|(k, v)| {
                if no_text(v) {
                    k.text.clone()
                } else {
                    format!("{}: {}", k.text, render_criterion(v))
                }
            })
            .collect(),
        Crit::Score(levels) => levels
            .iter()
            .enumerate()
            .map(|(i, c)| format!("level {i}: {}", render_criterion(c)))
            .collect(),
        Crit::Noul(crit) => {
            let (fl, tl) = resolve_noul_labels(q.labels.as_ref())?;
            let get = |k: &str| {
                crit.as_ref()
                    .and_then(|c| c.iter().find(|(n, _)| n == k))
                    .map(|(_, v)| v)
            };
            let side = |label: &str, c: Option<&Value>, default: &str| match c {
                Some(v) if !no_text(v) => format!("{label}: {}", render_criterion(v)),
                _ => format!("{label}: {default}"),
            };
            vec![
                side(&fl, get("false"), "no, the statement does not hold"),
                side(&tl, get("true"), "yes, the statement holds"),
            ]
        }
    })
}

/// The tokenizer facts `build_sequence` needs.
pub trait SeqTokenizer {
    /// `tok(text, add_special_tokens=False)["input_ids"]`.
    fn ids(&self, text: &str) -> Result<Vec<u32>>;
    fn mask_text(&self) -> &str;
    fn mask_id(&self) -> u32;
    fn cls_id(&self) -> u32;
    fn sep_id(&self) -> u32;
}

/// `serialize_state(state)`.
pub fn serialize_state(state: Option<&Value>) -> String {
    match state {
        Some(Value::String(s)) => s.clone(),
        Some(v) => py::json_dumps(v),
        None => "null".into(),
    }
}

/// One encoded question row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub ids: Vec<u32>,
    pub markers: Vec<usize>,
}

/// `build_sequence(tok, state, q, max_len, head_max_len, truncate_left=...)`, with the state's
/// token ids computed once by the caller (`state_ids`, of `serialize_state(state)` with the mask
/// text replaced) — the reference tokenizes the same string per question.
pub fn build_sequence(
    tok: &dyn SeqTokenizer,
    state_ids: &[u32],
    q: &Internal,
    max_len: usize,
    head_max_len: usize,
    truncate_left: bool,
) -> Result<std::result::Result<Row, QuestionError>> {
    let opts = match render_options(q) {
        Ok(o) => o,
        Err(e) => return Ok(Err(e)),
    };
    let mask = tok.mask_text();
    let ins = q.ins.replace(mask, " ");
    let head_ids = tok.ids(&format!("{} question: {ins}", q.t.name()))?;
    let mut opt_ids: Vec<Vec<u32>> = Vec::with_capacity(opts.len());
    for o in &opts {
        let mut v = vec![tok.mask_id()];
        let ids = tok.ids(&format!(" {}", o.replace(mask, " ")))?;
        v.extend(ids.iter().take(48));
        opt_ids.push(v);
    }
    let total = |o: &[Vec<u32>]| o.iter().map(Vec::len).sum::<usize>() as i64;
    let hml = head_max_len as i64;
    let mut opt_budget = hml - total(&opt_ids);
    if opt_budget < 16 {
        let per = 4.max((hml - 16).div_euclid(1.max(opt_ids.len() as i64)));
        for o in &mut opt_ids {
            o.truncate(per.max(0) as usize);
        }
        opt_budget = hml - total(&opt_ids);
    }
    let keep = 8.max(opt_budget) as usize;
    let mut ids = Vec::with_capacity(max_len);
    ids.push(tok.cls_id());
    ids.extend(head_ids.iter().take(keep));
    ids.push(tok.sep_id());
    let mut markers = Vec::with_capacity(opt_ids.len());
    for o in &opt_ids {
        markers.push(ids.len());
        ids.extend_from_slice(o);
    }
    ids.push(tok.sep_id());
    let room = (max_len as i64 - ids.len() as i64 - 1).max(0) as usize;
    let st = if truncate_left {
        &state_ids[state_ids.len().saturating_sub(room)..]
    } else {
        &state_ids[..room.min(state_ids.len())]
    };
    ids.extend_from_slice(st);
    ids.push(tok.sep_id());
    ids.truncate(max_len);
    markers.retain(|&m| m < max_len);
    Ok(Ok(Row { ids, markers }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn checks_reproduce_reference_errors() {
        let e = |v: Value| check_question("q", &v).unwrap_err().0;
        assert_eq!(
            e(json!({"instructions": "?", "type": "rank"})),
            "question 'q': unknown type 'rank'; use one of ['choice', 'noul', 'score']"
        );
        assert_eq!(
            e(json!({"instructions": "?"})),
            "question 'q': unknown type None; use one of ['choice', 'noul', 'score']"
        );
        assert_eq!(
            e(json!("is it?")),
            "question 'q': definition must be a dict, got str"
        );
        assert_eq!(
            e(json!({"instructions": "?", "labels": {"false": "x", "true": "x"}, "type": "noul"})),
            "question 'q': noul labels must map exactly 'false' and 'true' to distinct non-empty strings"
        );
        assert!(
            check_question(
                "q",
                &json!({"instructions": "?", "type": "noul", "labels": null})
            )
            .is_ok()
        );
    }

    #[test]
    fn options_render_like_python() {
        let q = to_internal(&json!({"type": "choice", "instructions": "i",
            "criteria": {"a": "desc", "b": null, "c": "", "d": 0, "e": {"x": [1, 2.5]}}}))
        .unwrap();
        assert_eq!(
            render_options(&q).unwrap(),
            vec!["a: desc", "b", "c", "d: 0", "e: {\"x\": [1, 2.5]}"]
        );
        let q = to_internal(&json!({"type": "choice", "instructions": "i",
            "criteria": ["x", 1, true, 1.0, null]}))
        .unwrap();
        let Crit::Choice(items) = &q.crit else {
            panic!()
        };
        let keys: Vec<&str> = items.iter().map(|(k, _)| k.json_key.as_str()).collect();
        assert_eq!(keys, vec!["x", "1", "null"]);
        assert_eq!(render_options(&q).unwrap(), vec!["x", "1", "None"]);
        let q = to_internal(&json!({"type": "noul", "instructions": "i",
            "criteria": {"TRUE": "it holds"}, "labels": {"false": " B ", "true": "A"}}))
        .unwrap();
        assert_eq!(
            render_options(&q).unwrap(),
            vec!["B: no, the statement does not hold", "A: it holds"]
        );
        let q = to_internal(&json!({"type": "score", "instructions": {"k": "Ж"},
            "criteria": ["low", "high"]}))
        .unwrap();
        assert_eq!(q.ins, "{\"k\": \"Ж\"}");
        assert_eq!(
            render_options(&q).unwrap(),
            vec!["level 0: low", "level 1: high"]
        );
    }

    struct Chars;
    impl SeqTokenizer for Chars {
        fn ids(&self, text: &str) -> Result<Vec<u32>> {
            Ok(text.chars().map(|c| c as u32).collect())
        }
        fn mask_text(&self) -> &str {
            "[MASK]"
        }
        fn mask_id(&self) -> u32 {
            3
        }
        fn cls_id(&self) -> u32 {
            1
        }
        fn sep_id(&self) -> u32 {
            2
        }
    }

    #[test]
    fn sequence_layout_and_truncation() {
        let q = to_internal(&json!({"type": "noul", "instructions": "x[MASK]"})).unwrap();
        let st: Vec<u32> = (100..400).collect();
        let row = build_sequence(&Chars, &st, &q, 120, 192, false)
            .unwrap()
            .unwrap();
        assert_eq!(row.ids.len(), 120);
        assert_eq!(row.ids[0], 1);
        assert_eq!(row.markers.len(), 2);
        assert_eq!(row.ids[row.markers[0]], 3);
        assert_eq!(*row.ids.last().unwrap(), 2);
        let left = build_sequence(&Chars, &st, &q, 120, 192, true)
            .unwrap()
            .unwrap();
        assert_eq!(left.ids[left.ids.len() - 2], 399);
    }
}
