// SPDX-License-Identifier: Apache-2.0

//! Task W2-09 (H): device bytes of a plan.

use crate::arena::Arena;
use crate::plan::{Bytes, Decls};

fn sum(it: impl Iterator<Item = u64>) -> u64 {
    it.fold(0, u64::saturating_add)
}

/// W2-09. `weights`: (bytes, mapped). `arena` = sum of slot bytes, `scratch` = sum of scratch
/// bytes, `state` = sum of `per_token * max_ctx + fixed`; checked sums (saturate at
/// `u64::MAX` on overflow).
pub fn totals(d: &Decls, a: &Arena, weights: &[(u64, bool)], max_ctx: usize) -> Bytes {
    let ctx = u64::try_from(max_ctx).unwrap_or(u64::MAX);
    Bytes {
        mapped: sum(weights.iter().filter(|w| w.1).map(|w| w.0)),
        copied: sum(weights.iter().filter(|w| !w.1).map(|w| w.0)),
        arena: sum(a.bytes.iter().copied()),
        scratch: sum(d.scratch.iter().map(|s| s.1)),
        state: sum(d
            .state
            .iter()
            .map(|s| s.2.saturating_mul(ctx).saturating_add(s.3))),
    }
}
