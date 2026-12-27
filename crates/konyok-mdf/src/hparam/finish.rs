// SPDX-License-Identifier: Apache-2.0

//! M1-11 (H). Derives, `require` and per-layer coverage.

use crate::expr::eval_str;
use crate::limits::Limits;
use crate::resolved::{HParams, Val};
use crate::schema::{HParam, Mdf};
use konyok_core::{Error, Result};

/// M1-11. Complete `hp` (which holds every read hparam) for `m`:
/// 1. each `derive` in document order: [`crate::expr::eval_str`] with `hp` as the environment
///    (a derive sees the hparams and the derives before it), inserted under its name (a name
///    already in `hp` → error);
/// 2. each `require` in order must evaluate to `Bool(true)`; `false` → error quoting the
///    expression text; a non-bool → error;
/// 3. each `HParam::Key` with `per_layer: true`: its `List` length must be at least the layer
///    count (`m.kinds.count` evaluated with `hp`; no `kinds` → error). Entries past it belong to
///    the nextn / MTP layers a ranged `layers` may take; they stay addressable as `list[i]`.
///
/// Expression limits are `Limits::DEFAULT`. All errors are `Error::Format`.
pub fn finish(m: &Mdf, hp: &mut HParams) -> Result<()> {
    let lim = Limits::DEFAULT;
    for (name, d) in m.derive.iter() {
        if hp.get(name).is_some() {
            return Err(Error::Format(format!(
                "derive {name:?} is already an hparam"
            )));
        }
        let v = eval_str(&d.0, &*hp, &lim)?;
        hp.0.insert(name.to_string(), v);
    }
    for r in &m.require {
        match eval_str(&r.0, &*hp, &lim)? {
            Val::Bool(true) => {}
            Val::Bool(false) => {
                return Err(Error::Format(format!("require {:?} is false", r.0)));
            }
            other => {
                return Err(Error::Format(format!(
                    "require {:?} is not a bool: {other:?}",
                    r.0
                )));
            }
        }
    }
    for (name, spec) in m.hparams.iter() {
        if let HParam::Key {
            per_layer: true, ..
        } = spec
        {
            let n = layer_count(m, &*hp, &lim, name)?;
            match hp.get(name) {
                Some(Val::List(v)) if v.len() >= n => {}
                _ => {
                    return Err(Error::Format(format!(
                        "hparam {name:?}: a per-layer list must have at least {n} entries"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// The layer count `kinds.count` under `hp` (a negative or non-int count is an error).
fn layer_count(m: &Mdf, hp: &HParams, lim: &Limits, name: &str) -> Result<usize> {
    let kinds = m.kinds.as_ref().ok_or_else(|| {
        Error::Format(format!(
            "hparam {name:?} is per_layer but the model has no kinds"
        ))
    })?;
    match eval_str(&kinds.count.0, hp, lim)? {
        Val::Int(n) if n >= 0 => usize::try_from(n)
            .map_err(|_| Error::Format(format!("hparam {name:?}: layer count {n} is too large"))),
        other => Err(Error::Format(format!(
            "kinds.count must be a non-negative int, got {other:?}"
        ))),
    }
}
