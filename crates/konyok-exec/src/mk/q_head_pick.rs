// SPDX-License-Identifier: Apache-2.0

//! Task F-q-21 (H, T-M;  §3.6; from S-q-7): `forward_chunk_once`'s output
//! projection and device pick (`2288–2303` at `4c1df10`, `@m 5219–5288`): the output GEMV over
//! the wanted rows, then the sampling chain (`sample`, the call samples with temperature > 0) or
//! the greedy `argmax`. The head mix and the `result_norm` tap before it are `q_rows` (seam code
//! over S-q-2's fragments). Buffers are the call's io (see `mk/q_head.rs`): `lgb` = `c.l.logits`,
//! `amb` = `c.l.chosen`, `uni` / `sdr` / `sacc` = `c.l.uni` / `c.l.drafts` / `c.l.kept`; the
//! engine's `self.act.sdr.write(&drafts)` is the device decode's write of `Io::Drafts`, and `any`
//! (a row checks a draft) is the step's `drafts` with a wanted row that has a next row. Accept:
//! `cargo test -p konyok-exec --test mk_q_head_seam`.
//!
//! Neighbouring rows with one chain are one launch of the pick, after `mask_tokens` took the
//! chain's banned tokens out of their logits; a call of several chains makes one per chain.

use super::q::{self, Cx, QEnc};
use super::q_head::{self, PickW};
use super::q_mm;
use konyok_core::Result;

pub(crate) fn emit(c: &mut Cx<PickW>, e: &mut QEnc<'_>) -> Result<()> {
    let want = q_head::want(e);
    let nw = want.len();
    if nw == 0 {
        return Ok(());
    }
    let (n, nt) = (c.hp.n_embd, c.st.nt);
    let cur = c.a.cur.clone();
    let lgb = c.l.logits.clone();
    let output = c.l.output.clone();
    q_mm::mm(c, e, &output, &cur, n, &lgb, nw)?;
    let amb = c.l.chosen.clone();
    let vocab = c.hp.n_vocab;
    let (uniforms, drafts, kept) = (c.l.uni.clone(), c.l.drafts.clone(), c.l.kept.clone());
    let any = e.step().drafts && want.iter().any(|&r| r + 1 < nt);
    for run in e.step().sampling.runs(&e.step().want) {
        let grid = (run.count, 1, 1);
        let (logits, chosen) = (lgb.of_run(&run, vocab * 4), amb.of_run(&run, 4));
        if let Some(chain) = run.chain.filter(|chain| chain.has_ban()) {
            let mask = e.pso("mask_tokens")?;
            let mut info = vec![vocab as u64, chain.banned().count() as u64];
            info.extend(chain.banned().map(u64::from));
            let threads = super::mask_tokens::THREADS as usize;
            e.dispatch("mask", &mask, &[&logits], &info, grid, threads);
        }
        if let Some(sm) = run.sampled() {
            let ps = e.pso("q_sample")?;
            let info = [
                vocab as u64,
                sm.top_k as u64,
                q::fb(sm.top_p),
                q::fb(sm.min_p),
                q::fb(sm.temperature),
                u64::from(any),
            ];
            let (uniforms, drafts, kept) = (
                uniforms.of_run(&run, 8),
                drafts.of_run(&run, 4),
                kept.of_run(&run, 4),
            );
            let buffers = [&logits, &chosen, &uniforms, &drafts, &kept];
            e.dispatch("sample", &ps, &buffers, &info, grid, 1024);
        } else {
            let pa = e.pso("q_argmax")?;
            let info = [vocab as u64];
            e.dispatch("argmax", &pa, &[&logits, &chosen], &info, grid, 1024);
        }
    }
    Ok(())
}
