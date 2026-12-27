// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O, M6 6P00): the built-in `plan.lock` of a model (format: `konyok_plan::lock`). The
//! bodies are task 6P07 (S); the call site is 6S04's (`kernels.lock`, `GraphModel::load`); the
//! locks are registered by 6P02 (`models/locks/<mdf id>.<device class>.lock`, `konyok_mdf::LockRegistry`).

use konyok_core::{Error, Result};
use konyok_mdf::Resolved;
use konyok_plan::lock::Lock;

/// 6P07. `kernels.lock = auto`: the built-in lock whose header matches `r` (`mdf <r.id>
/// <r.sha256>`), the device class `device` and the installed config's sha256; `None` when none
/// does. Under `strict`, a locked kernel that is missing is an error (6S04 applies it).
///
/// The candidates are the compiled-in locks named `<r.id>.<anything>` (`konyok_mdf::LockRegistry`,
/// registered by 6P02 from `models/locks/<mdf id>.<device class>.lock`), matched by
/// [`pick_from`] against `konyok_config::get().sha256`; no candidate, or none matching, is `None`. A
/// candidate that does not parse, or two that match, is an error naming the lock files.
pub fn pick(r: &Resolved, device: &str) -> Result<Option<Lock>> {
    let prefix = format!("{}.", r.id);
    let all = konyok_mdf::LockRegistry::all();
    let mine: Vec<&konyok_mdf::BuiltinLock> = all
        .iter()
        .map(|l| l.def())
        .filter(|d| d.id.starts_with(&prefix))
        .collect();
    let texts: Vec<&str> = mine.iter().map(|d| d.text).collect();
    pick_from(&texts, r, device, &konyok_config::get().sha256).map_err(|e| {
        let ids: Vec<&str> = mine.iter().map(|d| d.id).collect();
        Error::InvalidInput(format!("built-in locks {ids:?} (models/locks/): {e}"))
    })
}

/// 6P07. [`pick`] over the lock texts `locks` and the config sha256 `config`: parse each
/// (`konyok_plan::lock::parse`; a text that does not parse is an error naming its index), keep the
/// ones whose `mdf` is `(r.id, r.sha256)`, `device` is `device` and `config` is `config`; none →
/// `None`, one → it, more → `InvalidInput` naming the indexes.
pub fn pick_from(locks: &[&str], r: &Resolved, device: &str, config: &str) -> Result<Option<Lock>> {
    let mut hits = Vec::new();
    for (i, text) in locks.iter().enumerate() {
        let l = konyok_plan::lock::parse(text)
            .map_err(|e| Error::InvalidInput(format!("built-in lock {i}: {e}")))?;
        let h = &l.header;
        if h.mdf.0 == r.id && h.mdf.1 == r.sha256 && h.device == device && h.config == config {
            hits.push((i, l));
        }
    }
    match hits.len() {
        0 => Ok(None),
        1 => Ok(hits.pop().map(|(_, l)| l)),
        _ => Err(Error::InvalidInput(format!(
            "locks {:?} all match {} on {device}",
            hits.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            r.id
        ))),
    }
}
