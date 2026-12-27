// SPDX-License-Identifier: Apache-2.0

//! Task W2-16 (S): pipelined decode steps (`ds 391–401`, `1124–1211`: `GraphStep`,
//! `decode_greedy`; `hy 1166–1175`).
//!
//! A stretch of `n` one-token decode steps runs without a host round trip per token: step `k`
//! reads its token from the previous step's device argmax (slot `(k - 1) % 2`), writes its own to
//! slot `k % 2`, and only the host islands (the Engram rows of the token, read back from the
//! previous step) sit between the steps, behind events. `hy`'s `decode_greedy` is the plain loop
//! (one forward and one read-back per token): one-step calls, no [`Pipe`].
//!
//! Event values are relative to the stretch's base (the executor's event counter when the stretch
//! starts; the old engine's `ev_base`): step `k` waits for `wait = k` (the host has read back the
//! token of step `k - 1` and uploaded its rows; step 0's rows come with the host's own token, so
//! it waits for nothing) and signals `signal = k + 1` once its token is in its slot. In the old
//! engine's terms `eng_wait = base + wait + 1` and `tok_signal = base + signal`.

use konyok_ir::kernel::{Pipe, StepCx};

/// The slots of the device token ring (`argmax` entries): a step writes one, the next reads it.
pub const SLOTS: usize = 2;

/// The pipeline data of step `k` of a stretch.
pub fn pipe(k: usize) -> Pipe {
    Pipe {
        k,
        slot: k % SLOTS,
        wait: k as u64,
        signal: k as u64 + 1,
    }
}

/// W2-16. The `n` steps of a stretch after `base` (a one-token decode): positions, the
/// pipeline slot and the events each waits on and signals (`StepCx.pipe`).
pub fn steps(base: &StepCx, n: usize) -> Vec<StepCx> {
    (0..n)
        .map(|k| StepCx {
            nt: 1,
            p0: base.p0 + k,
            pipe: Some(pipe(k)),
            ..base.clone()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_alternates_and_events_rise() {
        let v: Vec<_> = (0..5).map(pipe).collect();
        for (k, p) in v.iter().enumerate() {
            assert_eq!((p.k, p.slot), (k, k % 2));
            assert_eq!(p.signal, p.wait + 1);
        }
        assert!(v.windows(2).all(|w| w[1].wait == w[0].signal));
    }
}
