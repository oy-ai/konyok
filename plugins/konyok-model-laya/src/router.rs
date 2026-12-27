// SPDX-License-Identifier: Apache-2.0
// Portions Copyright Convai Innovations (ported from laya 0.3.10, Apache-2.0; see this plugin's NOTICE)

//! Checkpoint routing: a line-for-line port of `laya/router.py` (`normalise_name`,
//! `match_typed_decisions_workflow`, `Router.route` with the server's defaults: `default =
//! "english"`, no `task`, `lang` or `lang_guess`, `auto_task_detection = False`) and of
//! `laya/serve.py`'s `_resolve_model`. The decision serialises to the same `routing` object the
//! reference returns (`model`, `repo`, `reason`, `detection`, `workflow`).

use crate::lang::{self, Detection};
use crate::py;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The checkpoints laya's router knows. Only `english` and `multilingual` ship in the snapshot this
/// engine serves; `typed-decisions` is never auto-selected and is refused when named.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Checkpoint {
    #[serde(rename = "english")]
    English,
    #[serde(rename = "multilingual")]
    Multilingual,
    #[serde(rename = "typed-decisions")]
    TypedDecisions,
}

impl Checkpoint {
    /// The router's key.
    pub fn key(self) -> &'static str {
        match self {
            Checkpoint::English => "english",
            Checkpoint::Multilingual => "multilingual",
            Checkpoint::TypedDecisions => "typed-decisions",
        }
    }

    /// `_repo_str(DEFAULT_MODELS[key])`.
    pub fn repo(self) -> &'static str {
        match self {
            Checkpoint::English => "convaiinnovations/laya",
            Checkpoint::Multilingual => "convaiinnovations/laya/multilingual",
            Checkpoint::TypedDecisions => "convaiinnovations/laya/typed-decisions",
        }
    }

    fn from_key(k: &str) -> Option<Checkpoint> {
        match k {
            "english" => Some(Checkpoint::English),
            "multilingual" => Some(Checkpoint::Multilingual),
            "typed-decisions" => Some(Checkpoint::TypedDecisions),
            _ => None,
        }
    }
}

/// `_ALIASES`.
const ALIASES: &[(&str, &str)] = &[
    ("en", "english"),
    ("laya", "english"),
    ("default", "english"),
    ("multi", "multilingual"),
    ("ml", "multilingual"),
    ("laya-multilingual", "multilingual"),
    ("typed", "typed-decisions"),
    ("typed_decisions", "typed-decisions"),
    ("laya-typed-decisions", "typed-decisions"),
    ("decisions", "typed-decisions"),
];

/// `_PUBLISHED_MODEL_IDS` (serve.py).
const PUBLISHED: &[(&str, Checkpoint)] = &[
    (
        "convaiinnovations/laya-multilingual",
        Checkpoint::Multilingual,
    ),
    (
        "convaiinnovations/laya-typed-decisions",
        Checkpoint::TypedDecisions,
    ),
];

/// `normalise_name(name)`: a checkpoint key, or `None` where the reference raises `ValueError`.
pub fn normalise_name(name: &str) -> Option<Checkpoint> {
    let key = py::lower(py::strip(name));
    let key = ALIASES
        .iter()
        .find(|(a, _)| *a == key)
        .map_or(key.as_str(), |(_, k)| *k);
    Checkpoint::from_key(key)
}

/// Python truthiness of a JSON-decoded value.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `_resolve_model(body.get("model"))`: an explicit checkpoint, or `None` to auto-route (any other
/// Jev model id, e.g. `"jev-1"`, and every falsy value).
pub fn resolve_model(model: Option<&Value>) -> Option<Checkpoint> {
    let m = model.filter(|m| truthy(m))?;
    let s = py::str_of(m);
    let published = py::lower(py::strip(&s));
    if let Some((_, c)) = PUBLISHED.iter().find(|(id, _)| *id == published) {
        return Some(*c);
    }
    normalise_name(&s)
}

/// `RouteDecision`.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteDecision {
    pub checkpoint: Checkpoint,
    pub reason: String,
    pub detection: Option<Detection>,
    /// The typed-decisions workflow the question ids match (reported, never acted on: the server
    /// runs with `auto_task_detection = False`).
    pub workflow: Option<&'static str>,
}

impl RouteDecision {
    /// The `routing` object of the response.
    pub fn to_json(&self) -> Value {
        json!({
            "model": self.checkpoint.key(),
            "repo": self.checkpoint.repo(),
            "reason": self.reason,
            "detection": self.detection.as_ref().map(Detection::to_json),
            "workflow": self.workflow,
        })
    }
}

/// `_TYPED_DECISION_WORKFLOWS`.
const WORKFLOWS: &[(&str, &[&str])] = &[
    (
        "agent_trace_observability",
        &["action", "needs_review", "outcome", "risk", "urgency"],
    ),
    (
        "customer_service",
        &["action", "category", "churn_risk", "needs_human", "urgency"],
    ),
    (
        "invoice_processing",
        &[
            "discrepancy_severity",
            "disposition",
            "duplicate",
            "matches_order",
            "urgency",
        ],
    ),
    (
        "security_incidents",
        &[
            "credential_compromise",
            "disposition",
            "severity",
            "true_positive",
            "urgency",
        ],
    ),
];

/// Why `match_typed_decisions_workflow(questions or {})` raised (the reference's 422 detail).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteError(pub String);

/// `match_typed_decisions_workflow(questions or {})`: the workflow name, or the `TypeError` text
/// `set(questions)` raises for a non-iterable or unhashable `questions` value. A hashable non-string
/// never equals a workflow's string ids.
pub fn match_workflow(questions: Option<&Value>) -> Result<Option<&'static str>, RouteError> {
    let q = match questions {
        Some(q) if truthy(q) => q,
        _ => return Ok(None),
    };
    let ids: Vec<String> = match q {
        Value::Null => Vec::new(),
        Value::Bool(_) => return Err(RouteError("'bool' object is not iterable".into())),
        Value::Number(n) => {
            let t = if n.is_f64() { "float" } else { "int" };
            return Err(RouteError(format!("'{t}' object is not iterable")));
        }
        Value::String(s) => s.chars().map(String::from).collect(),
        Value::Object(m) => m.keys().cloned().collect(),
        Value::Array(a) => {
            let mut ids = Vec::new();
            for x in a {
                match x {
                    Value::Array(_) => return Err(RouteError("unhashable type: 'list'".into())),
                    Value::Object(_) => return Err(RouteError("unhashable type: 'dict'".into())),
                    Value::String(s) => ids.push(s.clone()),
                    _ => ids.push("\u{0}".to_string()),
                }
            }
            ids
        }
    };
    let mut set: Vec<&str> = ids.iter().map(String::as_str).collect();
    set.sort_unstable();
    set.dedup();
    Ok(WORKFLOWS
        .iter()
        .find(|(_, sig)| {
            let mut s: Vec<&str> = sig.to_vec();
            s.sort_unstable();
            s == set
        })
        .map(|(wf, _)| *wf))
}

/// `Router.route(state, questions, model=model)` with the server's defaults; `workflow` is
/// `match_typed_decisions_workflow(questions)`.
pub fn route(
    state: Option<&Value>,
    model: Option<Checkpoint>,
    workflow: Option<&'static str>,
) -> RouteDecision {
    if let Some(c) = model {
        return RouteDecision {
            checkpoint: c,
            reason: format!("explicit model={}", py::repr_str(c.key())),
            detection: None,
            workflow: None,
        };
    }
    let det = lang::analyse(state);
    let default = Checkpoint::English;
    let (checkpoint, reason) = if det.script == "unknown" {
        (
            default,
            format!(
                "no letters detected in state; using default ({})",
                default.key()
            ),
        )
    } else if det.script != "latin" {
        (
            Checkpoint::Multilingual,
            format!(
                "non-Latin script ({}, {}% of letters); the English checkpoint cannot read it",
                det.script,
                py::fmt_0f(100.0 * det.non_latin_fraction)
            ),
        )
    } else if !det.is_english {
        let reason = match det.language {
            Some(lg) => format!(
                "Latin script but language looks like {}, not English",
                py::repr_str(lg)
            ),
            None => format!(
                "Latin script, language not identified but {}% non-English letters; not safe for the English checkpoint",
                py::fmt_0f(100.0 * det.diacritic_rate)
            ),
        };
        (Checkpoint::Multilingual, reason)
    } else if det.language_undecided {
        (
            default,
            format!(
                "Latin script, language not identified and no non-English letters; using default ({})",
                default.key()
            ),
        )
    } else {
        (Checkpoint::English, "English Latin text".to_string())
    };
    RouteDecision {
        checkpoint,
        reason,
        detection: Some(det),
        workflow,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The root bundle's hub id means "let the router choose" (`serve.py`).
    #[test]
    fn names_and_published_ids() {
        assert_eq!(normalise_name(" EN "), Some(Checkpoint::English));
        assert_eq!(normalise_name("ml"), Some(Checkpoint::Multilingual));
        assert_eq!(normalise_name("jev-1"), None);
        assert_eq!(
            resolve_model(Some(&json!("convaiinnovations/laya-multilingual"))),
            Some(Checkpoint::Multilingual)
        );
        assert_eq!(resolve_model(Some(&json!("convaiinnovations/laya"))), None);
        assert_eq!(resolve_model(Some(&json!(""))), None);
        assert_eq!(resolve_model(Some(&json!(null))), None);
        assert_eq!(
            resolve_model(Some(&json!("laya"))),
            Some(Checkpoint::English)
        );
    }

    #[test]
    fn routes_like_the_reference() {
        let r = route(Some(&json!("Привет, как дела?")), None, None);
        assert_eq!(r.checkpoint, Checkpoint::Multilingual);
        assert_eq!(
            r.reason,
            "non-Latin script (cyrillic, 100% of letters); the English checkpoint cannot read it"
        );
        let r = route(None, None, None);
        assert_eq!(r.checkpoint, Checkpoint::English);
        assert_eq!(r.to_json()["detection"]["script"], "unknown");
        let r = route(Some(&json!("x")), Some(Checkpoint::English), Some("x"));
        assert_eq!(r.reason, "explicit model='english'");
        assert_eq!(r.to_json()["detection"], Value::Null);
        assert_eq!(r.to_json()["workflow"], Value::Null);
    }

    #[test]
    fn workflow_type_errors() {
        assert_eq!(
            match_workflow(Some(&json!([{"a": 1}]))),
            Err(RouteError("unhashable type: 'dict'".into()))
        );
        assert_eq!(
            match_workflow(Some(&json!(5))),
            Err(RouteError("'int' object is not iterable".into()))
        );
        assert_eq!(match_workflow(Some(&json!(null))), Ok(None));
        assert_eq!(match_workflow(Some(&json!(0))), Ok(None));
        let q =
            json!({"action": 1, "category": 1, "churn_risk": 1, "needs_human": 1, "urgency": 1});
        assert_eq!(match_workflow(Some(&q)), Ok(Some("customer_service")));
    }
}
