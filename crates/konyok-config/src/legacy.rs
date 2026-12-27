// SPDX-License-Identifier: Apache-2.0

//! Legacy `KONYOK_*` names read by their site's rule (task 6K03; deleted by 6K93).

use crate::{Field, Rule, Ty};

/// The value a legacy name gives `f` (`raw` = the env value, `None` = unset); `None` = no value
/// (unset, or garbage: the default stays).
pub fn apply(rule: &Rule, raw: Option<&str>, f: &Field) -> Option<toml::Value> {
    let r = raw?;
    let flag = |v: bool| Some(toml::Value::Boolean(v));
    match rule {
        Rule::Not0 | Rule::SetNot0 => flag(r != "0"),
        Rule::Is1 => flag(r == "1"),
        Rule::Set => flag(true),
        Rule::Parse => text(&f.ty, r),
        Rule::Map(m) => {
            let hit = m
                .iter()
                .find(|(k, _)| *k == r)
                .or_else(|| m.iter().find(|(k, _)| *k == "*"))?;
            text(&f.ty, hit.1)
        }
    }
}

/// Value text as the knob's value, for `Parse` and `Map` (`None` = garbage or out of range).
/// Same grammar as `value::parse` (6K02); switch to it once 6K02 lands.
fn text(ty: &Ty, t: &str) -> Option<toml::Value> {
    use toml::Value as V;
    Some(match ty {
        Ty::Bool => V::Boolean(match t {
            "1" | "true" => true,
            "0" | "false" => false,
            _ => return None,
        }),
        Ty::Int { lo, hi } => {
            V::Integer(t.parse::<i64>().ok().filter(|n| (*lo..=*hi).contains(n))?)
        }
        Ty::Float => V::Float(t.parse().ok()?),
        Ty::Word(words) => {
            if !words.contains(&t) {
                return None;
            }
            V::String(t.into())
        }
        Ty::Text | Ty::Path => V::String(t.into()),
        Ty::List if t.is_empty() => V::Array(vec![]),
        Ty::List => V::Array(t.split(',').map(|x| V::String(x.into())).collect()),
    })
}
