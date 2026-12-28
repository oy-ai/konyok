// SPDX-License-Identifier: Apache-2.0

//! The gate weights, the shared input-row check and the recurrent cells the gated bricks (`gdn`,
//! `gdp`) use: the `dt` and `a` weight slots and their readers, the `Sig` builder and the cells
//! behind the window of a `Recurrent` state.

use crate::attr::prelude::*;
use crate::attr::{bad, row, ty, weight};

/// The two gate weight slots `dt` and `a`, each `[heads]`.
pub(crate) fn gate_slots(heads: usize) -> Vec<WTy> {
    let gate = |slot: &'static str| WTy {
        slot,
        shape: vec![heads as u64],
        optional: false,
    };
    vec![gate("dt"), gate("a")]
}

/// The two gate weights `dt` and `a` of a `heads`-head brick, in slot order.
pub(crate) fn gates(
    id: &str,
    w: &[Option<HostW<'_>>],
    heads: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let gate = |index: usize| -> Result<Vec<f32>> {
        let entry = w
            .get(index)
            .copied()
            .flatten()
            .ok_or_else(|| bad(format!("{id}: weight missing")))?;
        if entry.shape != [heads as u64] {
            return Err(bad(format!(
                "{id}: weight {index} shape {:?}, want [{heads}]",
                entry.shape
            )));
        }
        weight(&entry)
    };
    Ok((gate(0)?, gate(1)?))
}

/// The gate attrs the gated bricks share: `value_heads` a multiple of `key_heads`, and `eps` in
/// `(0, 1]`. Refuses with `Error::Format` naming the attr that is out of range.
pub(crate) fn check_gates(key_heads: i64, value_heads: i64, eps: f64) -> Result<()> {
    if value_heads % key_heads != 0 {
        return Err(bad(format!(
            "v_heads {value_heads} is not a multiple of k_heads {key_heads}"
        )));
    }
    if !(eps > 0.0 && eps <= 1.0) {
        return Err(bad(format!("eps {eps}: want a number in (0, 1]")));
    }
    Ok(())
}

/// Checks the three input rows a gated recurrent brick reads (`c[T, width]`, `alpha[T, heads]`,
/// `beta[T, beta_width]`) and returns its `Sig`.
pub(crate) fn gate_rows(
    id: &str,
    ins: &[VTy],
    width: u32,
    beta_width: u32,
    out: u32,
    heads: usize,
) -> Result<Sig> {
    if row(&ins[0])? != [width] || row(&ins[1])? != [heads as u32] || row(&ins[2])? != [beta_width]
    {
        return Err(bad(format!(
            "{id}: inputs c[T,{width}], alpha[T,{heads}], beta[T,{beta_width}] expected, got {ins:?}"
        )));
    }
    Ok(gate_sig(out, heads))
}

/// The `Sig` of a gated recurrent brick: one Act output of `out` columns, the `dt`/`a` gate
/// weights of `heads`, and a recurrent state.
pub(crate) fn gate_sig(out: u32, heads: usize) -> Sig {
    Sig {
        outs: vec![ty(VKind::Act, &[out])],
        weights: gate_slots(heads),
        state: Some(StateKind::Recurrent),
    }
}

/// The last `n` values of `per_seq[slot]`: the recurrent cells behind the window.
pub(crate) fn cells<'a>(
    id: &str,
    st: &'a mut HostState,
    slot: usize,
    n: usize,
) -> Result<&'a mut [f32]> {
    let buf = st
        .per_seq
        .get_mut(slot)
        .ok_or_else(|| bad(format!("{id}: no state slot {slot}")))?;
    let m = buf
        .len()
        .checked_sub(n)
        .ok_or_else(|| bad(format!("{id}: state shorter than {n} cells")))?;
    Ok(&mut buf[m..])
}
