// SPDX-License-Identifier: Apache-2.0

//! Fragment F-hy-09 (T-M, stub of seam S-hy-4): ← `hy:metal.rs` `1111–1112` ([`embed`]: the
//! `ds_embed` launch over `c.a.toks` into `c.a.x`, table `c.l.tok_embd`) and `1130–1163`
//! ([`head`]: per row of `c.st.want` `hy_hc_f::hc_mix(c, e, .., &c.l.head, &c.l.output_norm,
//! .., 1, true)` into `c.a.hcur`, then `hy_mm::mm` over `c.l.output` into `c.a.logits` and
//! the pick of every wanted row into `Io::Chosen`), both in `forward_chunk` on the base. Substitutions: `mk/hy.rs`.
//!
//! Locals of the moved lines, bound at the top of each fn (nothing else changes):
//!
//! ```ignore
//! let (n, hc, nt) = (c.hp.n_embd, c.hp.hc, c.nt);
//! let (x, part, ssp) = (c.a.x.clone(), c.a.part.clone(), c.a.ssp.clone());
//! let want = c.st.want.clone(); // the engine's `want: &[usize]` slice
//! ```
//!
//! [`head`] moves `1130–1148` (the launches); the engine's finish and bookkeeping of
//! `1149–1163` (`e.finish`, profile, `Stats`, `pos`, the logits read-back) stay in the engine.

use super::hy::{self, Cx, HyEnc, Src};
use super::hy_head::{EmbedW, HeadSt, HeadW};
use super::shared_ds::embed_words;
use super::{hy_hc_f, hy_mm};
use konyok_core::Result;

/// `forward_chunk`'s `embed` launch (`hy:metal.rs` `1111–1112`).
pub(crate) fn embed(c: &mut Cx<EmbedW, ()>, e: &mut HyEnc<'_>) -> Result<()> {
    let (n, hc, nt) = (c.hp.n_embd, c.hp.hc, c.nt);
    let x = c.a.x.clone();
    let p = e.pso("ds_embed")?;
    e.dispatch(
        "embed",
        &p,
        &[&c.l.tok_embd.buf, &c.a.toks, &x],
        &embed_words(&c.l.tok_embd, n, hc),
        (n.div_ceil(256), nt, 1),
        256,
    );
    Ok(())
}

/// `forward_chunk`'s head (`hy:metal.rs` `1130–1148`).
pub(crate) fn head(c: &mut Cx<HeadW, HeadSt>, e: &mut HyEnc<'_>) -> Result<()> {
    let (n, hc) = (c.hp.n_embd, c.hp.hc);
    let want = c.st.want.clone();
    let (x, part, ssp) = (c.a.x.clone(), c.a.part.clone(), c.a.ssp.clone());
    let nw = want.len();
    let (hcur, logits, argmax) = (c.a.hcur.clone(), c.a.logits.clone(), c.a.argmax.clone());
    let head = c.l.head.clone();
    let onorm = c.l.output_norm.clone();
    let np = n.div_ceil(256);
    for (i, &r) in want.iter().enumerate() {
        let xr = x.at(r * hc * n * 4, hc * n * 4);
        let pr = part.at(r * np * 9 * 4, np * 9 * 4);
        let cr = hcur.at(i * n * 4, n * 4);
        let sr = ssp.at(i * np * 4, np * 4);
        hy_hc_f::hc_mix(c, e, &xr, &pr, &head, &onorm, &cr, &sr, 1, true)?;
    }
    if nw > 0 {
        let out = c.l.output.clone();
        hy_mm::mm(c, e, &out, &hcur, Src::Rows { xs: n }, &logits, nw)?;
        let vocab = c.hp.n_vocab;
        let [uniforms, drafts, kept] = c.l.sample_io.clone();
        for run in c.st.picks.clone() {
            let grid = (run.count, 1, 1);
            let (logits, chosen) = (logits.of_run(&run, vocab * 4), argmax.of_run(&run, 4));
            if let Some(sampling) = run.sampled() {
                let p = e.pso("ds_sample")?;
                let info = [
                    vocab as u64,
                    sampling.top_k as u64,
                    hy::fb(sampling.top_p),
                    hy::fb(sampling.min_p),
                    hy::fb(sampling.temperature),
                    u64::from(c.st.drafts),
                ];
                let (uniforms, drafts) = (uniforms.of_run(&run, 8), drafts.of_run(&run, 4));
                let buffers = [&logits, &chosen, &uniforms, &drafts, &kept.of_run(&run, 4)];
                e.dispatch("sample", &p, &buffers, &info, grid, 1024);
            } else {
                let p = e.pso("ds_argmax")?;
                let info = [vocab as u64];
                e.dispatch("argmax", &p, &[&logits, &chosen], &info, grid, 1024);
            }
        }
    }
    Ok(())
}
