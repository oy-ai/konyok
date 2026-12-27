// SPDX-License-Identifier: Apache-2.0

//! Task S-ds-6 (S, T-S): the ds output head (`ds:metal/mod.rs` `forward_chunk` at `4c1df10`,
//! lines `2081–2116`):
//!
//! - `ds_logits` (root `linear(select_rows)`): the output GEMV of the wanted rows (one launch
//!   over contiguous rows, else one per row; at most 64 rows);
//! - `ds_pick` (root `argmax`) and `ds_pick_sample` (root `sample`): the token of every wanted
//!   row on the device (`argmax`, or the request's sampling chain `sample`), into the chosen-ids
//!   io buffer, or a pipelined step's slot of it.
//!
//! Fragments (H, T-M): F-ds-17 `ds_logits_f` (`2081–2092`), F-ds-18 `ds_pick_f` (`2093–2116`).
//! The prologue ([`prologue`]) gives `nv`, `nw`, `contiguous` (`2081–2086`), `sampling`, `drafts`
//! (`2093–2097`) and the pipelined step's `k` and `am_out` (`GraphStep`, W2-16) as pure
//! functions of the step.
//!
//! Substitution table (`mk/ds.rs`) plus, for these kernels: `n` → `c.st.n`, `nv` / `nw` /
//! `contiguous` / `sampling` / `drafts` → `c.st.<name>`, `want` → `e.step().want`, `cur` →
//! `c.a.cur` (the rows `select_rows` reads), `self.act.logits` → `c.a.logits`, `self.output`
//! → `c.l.output`, `self.act.argmax` / `uni` / `sdr` / `sacc` → `c.a.<field>` (io), `gstep`
//! → `c.st.pipe_k` (`Some(k)` = a pipelined step; `g.k` → `k`, `g.am_out` → `c.st.am_out`),
//! `UNI_MAX` → `ds::UNI_MAX`, the pipeline `p_argmax` → `let p_argmax = e.pso("ds_argmax")?;`.

use super::ds::{self, Act, Cx, DsEnc, Hp, Knobs, ds_kernels};
use super::ds_attn::Frag;
use super::{ds_logits_f, ds_pick_f};
use crate::plan::cx::{B, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, PickRun, Prep, StepCx};
use konyok_ir::{Match, Pat, SelectCx};
use std::sync::Arc;

/// `linear(select_rows(x))`.
pub const P_LOGITS: Pat = Pat::Op {
    brick: "linear",
    args: &[Pat::Op {
        brick: "select_rows",
        args: &[Pat::Any("x")],
        bind: "select_rows",
        export: false,
    }],
    bind: "output",
    export: false,
};

/// `argmax(logits)`.
pub const P_ARGMAX: Pat = Pat::Op {
    brick: "argmax",
    args: &[Pat::Any("logits")],
    bind: "pick",
    export: false,
};

/// `sample(logits)`.
pub const P_SAMPLE: Pat = Pat::Op {
    brick: "sample",
    args: &[Pat::Any("logits")],
    bind: "pick",
    export: false,
};

ds_kernels! {
    K_LOGITS = "ds_logits", P_LOGITS, 10;
    K_PICK = "ds_pick", P_ARGMAX, 10;
    K_PICK_SAMPLE = "ds_pick_sample", P_SAMPLE, 10;
}

/// The head's parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadP {
    pub n_vocab: usize,
}

/// The output head (`Engine::output`; unset in `ds_pick`).
#[derive(Debug, Clone, PartialEq)]
pub struct HeadL {
    pub output: Wt,
}

/// The engine's locals of the head ([`prologue`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeadSt {
    pub n: usize,
    pub nv: usize,
    /// Wanted rows (at most 64) and whether they are contiguous.
    pub nw: usize,
    pub contiguous: bool,
    /// The wanted rows by sampling chain.
    pub picks: Vec<PickRun>,
    /// Draft acceptance on the device (`gstep.is_none() && self.samp_drafts`).
    pub drafts: bool,
    /// A pipelined step's index (`gstep`'s `k`), and its slot of the chosen ids (`am_out`).
    pub pipe_k: Option<usize>,
    pub am_out: Option<B>,
}

pub type HeadCx = Cx<HeadP, HeadL, HeadSt>;

/// The head's locals for step `st`; `argmax` is the chosen-ids io buffer.
pub fn prologue(hp: &Hp, st: &StepCx, argmax: &B) -> HeadSt {
    let want = &st.want;
    let nw = want.len();
    let contiguous = nw > 1 && want.windows(2).take(nw - 1).all(|w| w[1] == w[0] + 1);
    let pipe_k = st.pipe.map(|p| p.k);
    HeadSt {
        n: hp.n_embd,
        nv: hp.n_vocab,
        nw,
        contiguous,
        picks: st.sampling.runs(&want[..nw]),
        drafts: pipe_k.is_none() && st.drafts,
        pipe_k,
        am_out: pipe_k.map(|k| argmax.at((k % 2) * 4, 4)),
    }
}

fn guard(_k: &K, _m: &Match, cx: &SelectCx<'_>) -> bool {
    super::dsp::flavor(cx.g) == super::dsp::Flavor::Ds
}

fn prepare(k: &K, m: &Match, lc: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lc.g;
    let ld = ds::plan_load(lc)?;
    let hp = Arc::new(Hp::of(ld)?);
    let mut a = Act::default();
    a.io(ld);
    let mut l = HeadL {
        output: super::ds_attn::wt_unset(),
    };
    let logits_row = (hp.n_vocab * 4) as u64;
    if k.id == "ds_logits" {
        let w = ds::wt(ld, m.root, "w")?;
        super::ds_attn::need_gemv(ld, &w);
        l.output = w;
        a.cur = Act::val(ld, &hp, ds::val(m, "x")?, 0, "cur")?;
        let out = *ds::node(g, m.root)?
            .outs
            .first()
            .ok_or_else(|| Error::Internal("ds_logits: no output".into()))?;
        a.logits = ld.logits(out, logits_row);
    } else {
        a.logits = ld.logits(ds::val(m, "logits")?, logits_row);
    }
    let c: HeadCx = Cx {
        p: HeadP {
            n_vocab: hp.n_vocab,
        },
        hp,
        l,
        a,
        k: Knobs::from_env(),
        st: HeadSt::default(),
    };
    Ok(Prep(Box::new(c)))
}

/// The fragments of `ds_logits`.
pub const FRAGS_LOGITS: &[Frag<HeadCx>] = &[("F-ds-17", ds_logits_f::emit)];

/// The fragments of `ds_pick` and `ds_pick_sample`.
pub const FRAGS_PICK: &[Frag<HeadCx>] = &[("F-ds-18", ds_pick_f::emit)];

/// The MDF has both picks on the logits and each takes its rows: `ds_pick_sample` the sampled ones,
/// `ds_pick` the greedy ones.
fn emit(k: &K, _m: &Match, p: &Prep, e: &mut DsEnc<'_>) -> Result<()> {
    let mut c = ds::prep_of::<HeadCx>(p)?;
    c.st = prologue(&c.hp, e.step(), &c.a.argmax);
    match k.id {
        "ds_pick" => c.st.picks.retain(|run| run.sampled().is_none()),
        "ds_pick_sample" => c.st.picks.retain(|run| run.sampled().is_some()),
        _ => {}
    }
    let frags = if k.id == "ds_logits" {
        FRAGS_LOGITS
    } else {
        FRAGS_PICK
    };
    ds::run_frags(&mut c, e, frags)
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
mod tests {
    use super::*;
    use konyok_graph::DeviceSampling;
    use konyok_ir::kernel::{BufId, BufRef, Io, Pipe, RowChains};
    use konyok_ir::{CallClass, SeqBucket, TBucket};

    fn step(want: &[u32], samp: Option<f32>, drafts: bool, pipe: Option<usize>) -> StepCx {
        StepCx {
            class: CallClass {
                t: TBucket::One,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            nt: want.len().max(1),
            p0: 0,
            max_t: 640,
            max_ctx: 2048,
            want: want.iter().copied().collect(),
            sampling: RowChains::from(samp.map(|t| DeviceSampling {
                temperature: t,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.0,
                ban: [konyok_graph::NO_BAN; konyok_graph::BAN_MAX],
            })),
            drafts,
            fast: false,
            pipe: pipe.map(|k| Pipe {
                k,
                slot: k % 2,
                wait: 0,
                signal: 0,
            }),
            prefix: "",
        }
    }

    /// (want, temperature, drafts, pipelined k) → (nw, contiguous, sampling, drafts, slot)
    #[test]
    fn prologue_table() {
        let hp = Hp {
            n_embd: 4096,
            n_vocab: 1000,
            ..Hp::default()
        };
        let am = B(BufRef {
            id: BufId::Io(Io::Chosen),
            off: 0,
            len: 256,
        });
        let rows: [(
            &[u32],
            Option<f32>,
            bool,
            Option<usize>,
            (usize, bool, bool, bool, Option<u64>),
        ); 6] = [
            (&[0], None, false, None, (1, false, false, false, None)),
            (
                &[0, 1, 2, 3],
                None,
                false,
                None,
                (4, true, false, false, None),
            ),
            (&[0, 2], None, false, None, (2, false, false, false, None)),
            (&[0], Some(0.8), true, None, (1, false, true, true, None)),
            (&[0], Some(0.0), true, None, (1, false, false, true, None)),
            (
                &[0],
                Some(0.8),
                true,
                Some(3),
                (1, false, true, false, Some(4)),
            ),
        ];
        for (want, t, d, k, exp) in rows {
            let s = prologue(&hp, &step(want, t, d, k), &am);
            let got = (
                s.nw,
                s.contiguous,
                s.picks.iter().any(|run| run.sampled().is_some()),
                s.drafts,
                s.am_out.map(|b| b.0.off),
            );
            assert_eq!(got, exp, "{want:?} {t:?} {d} {k:?}");
        }
    }
}
