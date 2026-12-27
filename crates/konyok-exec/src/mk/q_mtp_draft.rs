// SPDX-License-Identifier: Apache-2.0

//! Task F-q-24 (H;  §3.6; stub from S-q-8): the MTP passes of a call,
//! `mtp_fill_chunk` and `mtp_draft` of `plugins/konyok-model-qwen4exp/src/metal/mod.rs` (`2384–2434`
//! at `4c1df10`, `@m 5478–5564`) as a list of [`Pass`]es for the attach driver (W2-18 / BAT-07),
//! which writes each into the register `q_mtp::R_PASS` and emits the MTP plan with the pass's rows:
//!
//! - [`fill`]: a prompt chunk of `nt` rows (`next` = the chunk's tokens after the first, plus the
//!   known next token): sub-chunks of at most `max(max_t / hc, 1)` rows, `slot` `None`, `trunk_row` =
//!   `token_row` = the sub-chunk's first row.
//! - [`draft`]: `k` drafts after `nr` target rows: the first pass over rows `row0..` of `mtp.h`
//!   with `mtp.tok` rows `0..nr`, slot 0; then `k - 1` one-row passes on `mtp.r` with the previous
//!   draft, slots `1..k`.
//!
//! Replace the `not_yet` bodies by the moved loops (rows and positions as `(Pass, nr, pos)`).

use super::q::GEMV_T;
use super::q_mtp::Pass;
use konyok_core::{Error, Result};

/// The fill passes of a prompt chunk: `(pass, rows, position)`.
pub(crate) fn fill(
    n_next: usize,
    pos0: usize,
    max_t: usize,
    hc: usize,
) -> Result<Vec<(Pass, usize, usize)>> {
    let sub = (max_t / hc).max(1);
    let mut passes = Vec::new();
    let mut r0 = 0;
    while r0 < n_next {
        let nr = (n_next - r0).min(sub);
        passes.push((
            Pass {
                slot: None,
                trunk_row: Some(r0),
                token_row: Some(r0),
                back: 0,
            },
            nr,
            pos0 + r0,
        ));
        r0 += nr;
    }
    Ok(passes)
}

/// The passes of `k` drafts after `nr` target rows from trunk row `row0` at position `pos`.
pub(crate) fn draft(
    row0: usize,
    nr: usize,
    pos: usize,
    k: usize,
) -> Result<Vec<(Pass, usize, usize)>> {
    if k == 0 || nr == 0 || k > GEMV_T || nr > GEMV_T {
        return Err(Error::InvalidInput("mtp_draft: k / rows".into()));
    }
    let mut passes = vec![(
        Pass {
            slot: Some(0),
            trunk_row: Some(row0),
            token_row: Some(0),
            back: 0,
        },
        nr,
        pos,
    )];
    for j in 1..k {
        passes.push((
            Pass {
                slot: Some(j),
                trunk_row: None,
                token_row: None,
                back: 1,
            },
            1,
            pos + nr - 1 + j,
        ));
    }
    Ok(passes)
}

/// The passes of several requests that want `counts` drafts each, most first: `(pass, requests)`. A
/// request is the row of its place in every pass it takes part in, so a pass is the first requests of
/// the one before; the drafts of a pass lie in `mtp.am` behind those of the passes before it. The
/// first pass takes its tokens from row `token_row` of `mtp.tok` on.
pub(crate) fn lanes(counts: &[usize], token_row: usize) -> Result<Vec<(Pass, usize)>> {
    let falling = counts.is_sorted_by(|one, next| one >= next);
    if !falling || counts.first().is_none_or(|&most| most == 0) {
        return Err(Error::InvalidInput(format!("mtp_draft: drafts {counts:?}")));
    }
    let mut passes: Vec<(Pass, usize)> = Vec::new();
    let mut first = 0;
    loop {
        let width = counts.iter().filter(|&&count| count > passes.len()).count();
        if width == 0 {
            return Ok(passes);
        }
        let before = passes.last().map(|pass| pass.1);
        let pass = Pass {
            slot: Some(first),
            trunk_row: before.is_none().then_some(0),
            token_row: before.is_none().then_some(token_row),
            back: before.unwrap_or(0),
        };
        passes.push((pass, width));
        first += width;
    }
}

#[cfg(test)]
mod tests {
    use super::lanes;

    #[test]
    fn a_pass_holds_the_requests_that_want_it() {
        let passes = lanes(&[3, 1, 1], 0).unwrap_or_default();
        let shape: Vec<_> = passes
            .iter()
            .map(|(pass, width)| (pass.slot, pass.back, *width))
            .collect();
        assert_eq!(shape, [(Some(0), 0, 3), (Some(3), 3, 1), (Some(4), 1, 1)]);
        assert!(lanes(&[1, 2], 0).is_err());
        assert!(lanes(&[], 0).is_err());
    }
}
