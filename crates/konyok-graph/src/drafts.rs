// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Whether a model that keeps its sequences on its device drafts, and from what: from its MTP head
//! when it has one and may round its products, unless its row or the engine config says otherwise;
//! `off` in the engine config and `none` in the row each win over the other's switch.

use crate::LoadOptions;
use konyok_core::{Error, Result};
use serde_json::Value;

/// `drafter` in a model's `[model.options.extra]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Drafter {
    None,
    /// The MTP head of the model when it has one, else what the model definition says.
    Auto,
    Ngram,
    /// The attached drafter or MTP head; without one the model does not draft.
    #[default]
    Model,
    Both,
}

impl Drafter {
    /// What the row's `options` ([`LoadOptions::extra`], `spec` of the row as its patches) and the
    /// installed engine config ask for.
    pub fn of(options: &LoadOptions) -> Result<Drafter> {
        let asked = Drafter::asked_for(options)?;
        let numerics = engine("numerics");
        let numerics = numerics.as_ref().and_then(Value::as_str);
        Ok(asked.unwrap_or_else(|| Drafter::unasked(&options.extra, numerics)))
    }

    /// The setting of the row or the engine config, `None` when neither has one: requests that ask
    /// for exact products then do not draft.
    pub fn asked_for(options: &LoadOptions) -> Result<Option<Drafter>> {
        let mode = engine("spec.mode");
        Drafter::asked(&options.extra, mode.as_ref().and_then(Value::as_str))
    }

    /// Without a setting: exact products take so long in wide calls that drafts did not pay there.
    fn unasked(extra: &Value, numerics: Option<&str>) -> Drafter {
        let exact = numerics == Some("exact") || row(extra, "fast") == Some(&Value::Bool(false));
        if exact {
            Drafter::None
        } else {
            Drafter::default()
        }
    }

    /// `engine`: `spec.mode` where a layer above the defaults sets it. Its `ngram` is the
    /// scheduler's, for models that do not keep their sequences on a device.
    fn asked(extra: &Value, engine: Option<&str>) -> Result<Option<Drafter>> {
        let word = |key: &str, value: &Value| match value.as_str() {
            Some("auto") => Ok(Drafter::Auto),
            Some("none" | "off") => Ok(Drafter::None),
            Some("ngram") => Ok(Drafter::Ngram),
            Some("model" | "mtp" | "drafter") => Ok(Drafter::Model),
            Some("both") => Ok(Drafter::Both),
            _ => Err(Error::InvalidInput(format!(
                "{key}: expected auto, none, ngram, model or both, not {value}"
            ))),
        };
        let asked = if let Some(value) = row(extra, "drafter") {
            Some(word("drafter", value)?)
        } else if let Some(value) = patch(extra, "spec.mode") {
            Some(word("spec.mode", value)?)
        } else {
            match row(extra, "mtp") {
                Some(Value::Bool(false)) => Some(Drafter::None),
                Some(Value::Bool(true) | Value::String(_)) => Some(Drafter::Model),
                _ => None,
            }
        };
        Ok(match (engine, asked) {
            (Some("off"), _) => Some(Drafter::None),
            (Some("mtp" | "drafter"), None) => Some(Drafter::Model),
            (Some("auto"), None) => Some(Drafter::Auto),
            (_, asked) => asked,
        })
    }

    /// The model's own head or drafter is needed.
    pub fn uses_head(self) -> bool {
        matches!(self, Drafter::Auto | Drafter::Model | Drafter::Both)
    }

    /// As `drafter` spells it.
    pub fn word(self) -> &'static str {
        match self {
            Drafter::None => "none",
            Drafter::Auto => "auto",
            Drafter::Ngram => "ngram",
            Drafter::Model => "model",
            Drafter::Both => "both",
        }
    }
}

/// The most drafts of one verify, when `draft_max` or `spec.n_max` of the row or a layer of the
/// engine config sets it.
pub fn most_drafts(extra: &Value) -> Option<Value> {
    row(extra, "draft_max")
        .or_else(|| patch(extra, "spec.n_max"))
        .cloned()
        .or_else(|| engine("spec.n_max"))
}

/// A key of the row's `spec` table, which the registry turns into a model definition patch.
fn patch<'a>(extra: &'a Value, path: &str) -> Option<&'a Value> {
    row(row(extra, "mdf")?.get("set")?, path)
}

fn row<'a>(table: &'a Value, key: &str) -> Option<&'a Value> {
    table.get(key).filter(|value| !value.is_null())
}

/// The value of `path` in the installed engine config, `None` when nothing sets it.
fn engine(path: &str) -> Option<Value> {
    let fields = konyok_config::get().report();
    let field = fields.into_iter().find(|field| field.path == path)?;
    let set = field.value.filter(|_| field.source != "default")?;
    serde_json::to_value(set).ok()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(mode: &str) -> Value {
        json!({"mdf": {"set": {"spec.mode": mode}}})
    }

    #[test]
    fn the_head_drafts_unless_a_switch_says_otherwise() {
        let asked = |extra: Value, engine| {
            let asked = Drafter::asked(&extra, engine).unwrap();
            asked.unwrap_or_else(|| Drafter::unasked(&extra, None))
        };
        for engine in [None, Some("ngram")] {
            assert_eq!(asked(json!({}), engine), Drafter::Model);
            assert_eq!(asked(json!({"mtp": false}), engine), Drafter::None);
            assert_eq!(
                asked(json!({"drafter": null, "mtp": null}), engine),
                Drafter::Model
            );
            assert_eq!(asked(json!({"drafter": "model"}), engine), Drafter::Model);
            assert_eq!(asked(spec("mtp"), engine), Drafter::Model);
            assert_eq!(
                asked(json!({"mtp": "/m/head.gguf"}), engine),
                Drafter::Model
            );
            assert_eq!(asked(json!({"mtp": true}), engine), Drafter::Model);
        }
        assert_eq!(asked(json!({}), Some("off")), Drafter::None);
        assert_eq!(asked(json!({}), Some("mtp")), Drafter::Model);
        assert_eq!(asked(json!({}), Some("auto")), Drafter::Auto);
    }

    #[test]
    fn exact_products_draft_only_when_a_setting_says_so() {
        let exact = json!({"fast": false});
        let fast = json!({"fast": true});
        assert_eq!(Drafter::unasked(&exact, None), Drafter::None);
        assert_eq!(Drafter::unasked(&fast, Some("exact")), Drafter::None);
        assert_eq!(Drafter::unasked(&fast, Some("fast")), Drafter::Model);
        assert_eq!(Drafter::unasked(&json!({}), None), Drafter::Model);
        for (extra, engine) in [
            (json!({"fast": false, "mtp": true}), None),
            (json!({"fast": false, "drafter": "model"}), Some("ngram")),
            (exact.clone(), Some("mtp")),
        ] {
            let asked = Drafter::asked(&extra, engine).unwrap();
            assert_eq!(asked, Some(Drafter::Model), "{extra} {engine:?}");
        }
        assert_eq!(Drafter::asked(&exact, Some("ngram")).unwrap(), None);
    }

    #[test]
    fn off_wins_on_either_side() {
        let asked = |extra: Value, engine| {
            let asked = Drafter::asked(&extra, engine).unwrap();
            asked.unwrap_or_else(|| Drafter::unasked(&extra, None))
        };
        for off in [
            json!({"drafter": "none", "mtp": true}),
            json!({"mtp": false}),
            spec("off"),
        ] {
            assert_eq!(asked(off.clone(), Some("mtp")), Drafter::None, "{off}");
        }
        for on in [
            json!({"drafter": "both"}),
            spec("mtp"),
            json!({"mtp": true}),
        ] {
            assert_eq!(asked(on.clone(), Some("off")), Drafter::None, "{on}");
        }
        assert!(Drafter::asked(&json!({"drafter": "maybe"}), Some("off")).is_err());
    }

    #[test]
    fn the_row_names_the_most_drafts() {
        assert_eq!(most_drafts(&json!({})), None);
        let patched = json!({"mdf": {"set": {"spec.n_max": 2}}});
        assert_eq!(most_drafts(&patched), Some(json!(2)));
        let both = json!({"draft_max": 1, "mdf": {"set": {"spec.n_max": 2}}});
        assert_eq!(most_drafts(&both), Some(json!(1)));
    }
}
