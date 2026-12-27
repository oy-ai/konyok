// SPDX-License-Identifier: Apache-2.0

//! M1-45 (H). The speculation policy (§2.8).

use crate::limits::Limits;
use crate::resolved::{Attached, Spec};
use crate::schema::{SpecMode, SpecPatch};
use konyok_core::{Error, Result};

/// M1-45. Fold `layers` (lowest first: engine default, MDF layers 0–6, request) onto
/// `Spec::DEFAULT`: a later layer overrides exactly the fields it sets. Then:
/// * clamp `n_max` to `≤ 7` (`Limits::DEFAULT.max_draft`) and `n_min` to `≤ n_max`; clamp
///   `p_min` into `[0, 1]`; a non-finite `p_min` → `Error::InvalidInput` naming `spec.p_min`;
/// * `mtp` without `have.mtp`, or `drafter` without `have.drafter` → `Error::InvalidInput` naming
///   the mode ("no loaded source");
/// * `auto` resolves to `drafter` if `have.drafter`, else `mtp` if `have.mtp`, else `ngram`.
///
/// The result's `mode` is never `Auto`.
pub fn effective(layers: &[SpecPatch], have: &Attached) -> Result<Spec> {
    let mut s = Spec::DEFAULT;
    for l in layers {
        if let Some(p) = l.p_min.filter(|p| !p.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "spec.p_min must be finite, got {p}"
            )));
        }
        if let Some(m) = l.mode {
            s.mode = m;
        }
        if let Some(n) = l.n_max {
            s.n_max = n;
        }
        if let Some(n) = l.n_min {
            s.n_min = n;
        }
        if let Some(a) = l.adaptive {
            s.adaptive = a;
        }
        if let Some(p) = l.p_min {
            s.p_min = p;
        }
    }
    s.n_max = s.n_max.min(Limits::DEFAULT.max_draft);
    s.n_min = s.n_min.min(s.n_max);
    s.p_min = s.p_min.clamp(0.0, 1.0);
    s.mode = match s.mode {
        SpecMode::Auto if have.drafter => SpecMode::Drafter,
        SpecMode::Auto if have.mtp => SpecMode::Mtp,
        SpecMode::Auto => SpecMode::Ngram,
        SpecMode::Mtp if !have.mtp => {
            return Err(Error::InvalidInput(
                "spec.mode mtp: no loaded source (no mtp attachment)".into(),
            ));
        }
        SpecMode::Drafter if !have.drafter => {
            return Err(Error::InvalidInput(
                "spec.mode drafter: no loaded source (no drafter attachment)".into(),
            ));
        }
        m => m,
    };
    Ok(s)
}
