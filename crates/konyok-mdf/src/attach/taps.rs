// SPDX-License-Identifier: Apache-2.0

//! 5A02 (H). Drafter taps.

use crate::expr::eval_str;
use crate::limits::Limits;
use crate::resolved::{Resolved, Val};
use crate::schema::{Attach, AttachKind};
use konyok_core::{Error, Result};

/// Most taps of one drafter attachment.
const MAX_TAPS: usize = 16;

/// 5A02. `a.taps` evaluated over the host's hparams: integers in `0..L` (`L` = the host's
/// `n_layer`), strictly rising, ≤ 16; only kind `drafter` may have taps.
pub fn taps(a: &Attach, host: &Resolved, lim: &Limits) -> Result<Vec<u32>> {
    if a.taps.is_empty() {
        return Ok(vec![]);
    }
    if a.kind != AttachKind::Drafter {
        return Err(Error::Format(format!("attach: {:?} has no taps", a.kind)));
    }
    if a.taps.len() > MAX_TAPS {
        return Err(Error::Format(format!(
            "attach: {} taps, at most {MAX_TAPS}",
            a.taps.len()
        )));
    }
    let layers = match host.hparams.get("n_layer") {
        Some(Val::Int(n)) => *n,
        _ => {
            return Err(Error::Format(
                "attach: the host has no integer n_layer".into(),
            ));
        }
    };
    let mut out: Vec<u32> = Vec::with_capacity(a.taps.len());
    for e in &a.taps {
        let t = match eval_str(&e.0, &host.hparams, lim)? {
            Val::Int(v) => u32::try_from(v).ok().filter(|&t| i64::from(t) < layers),
            _ => None,
        }
        .ok_or_else(|| {
            Error::Format(format!(
                "attach tap {:?}: not an integer in 0..{layers}",
                e.0
            ))
        })?;
        if out.last().is_some_and(|&p| p >= t) {
            return Err(Error::Format(format!(
                "attach tap {:?}: taps must rise strictly",
                e.0
            )));
        }
        out.push(t);
    }
    Ok(out)
}
