// SPDX-License-Identifier: Apache-2.0

//! Task S-q-4 (S, T-S;  §3.6): the gated attention block, kernel `q_attn` (root =
//! the block's `wo` linear over `gate(attend(rope(rms_norm(view(linear(h)))), index(h, linear(h))),
//! view(qg))`; `q_attn_d` the same without the QSA indexer): `Engine::attn` / `attn_x` (`kv_only`
//! on an MTP fill pass, `q_mtp::fills`) of `plugins/konyok-model-qwen4exp/src/metal/mod.rs`
//! (`1896–1989` at `4c1df10`, `@m 3929–4197`). The k / v side (`kv_append(rope(rms_norm(view(linear(h)))), view(linear(h)))`)
//! has no value edge to `attend` (konyok-m3 N07: the version value is M4-C0b), so kernel
//! `q_attn_kv` covers it without launches and `q_attn` emits the whole block, in the engine's
//! order (its `prepare` finds the k / v nodes through the block's `kv` state).
//!
//! `W` ([`AttnK`]): `mixer` (the engine's `Mixer::Attn`: `q`, `k`, `v`, `o`, `qn`, `kn`, `idx`), `il`.
//! State ([`Sq`]): `kc`, `vc` (parts 0, 1 of `kv`: `[ctx + 64][nkv][hd]` half), `ikr`, `pk`
//! (parts 0, 1 of `ix`, QSA layers only). The call's `pos0` is `c.st.pos0`.
//!
//! Fragments (each starts with the moved fn's header: `let Mixer::Attn { .. } = c.l.mixer.clone()
//! else { return Err(..) };`, `let il = c.l.il; let (nt, pos0) = (c.st.nt, c.st.pos0);
//! let kv_only = super::q_mtp::fills(&mut *e.e);`, the `hp` / `ac` lets): F-q-11 `q_attn_prep`
//! (the q GEMV, the k / v pair, `attn_prep`), F-q-12 `q_attn_idx` (the QSA indexer: keys, pools, scores, `keep`; guard
//! `idx.is_some()` as the engine's), F-q-13 `q_attn_run` (the attention variants, `wo`, the tap).

#![allow(dead_code)]

use super::attn_rows::{self, state_offset};
use super::q::{self, Act, Cx, Hp, IdxW, Knobs, Mixer, Pre, QEnc, QK, Sq, St};
use super::{index_rows, q_attn_idx, q_attn_prep, q_attn_run, q_mm, q_mm2};
use crate::plan::{frag::Frag, state::Tail};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Encoder, LoadCx, Prep};
use konyok_ir::{Graph, Match, NodeId, Pat, SelectCx};

const fn op(brick: &'static str, args: &'static [Pat], bind: &'static str) -> Pat {
    Pat::Op {
        brick,
        args,
        bind,
        export: false,
    }
}

const H: Pat = Pat::Any("h");

/// `rope(rms_norm(view(linear(h))))`, the q side (`wq` rows are [query | gate] per head).
const QR: Pat = op(
    "rope",
    &[
        op(
            "rms_norm",
            &[op("view", &[op("linear", &[H], "wq")], "q_view")],
            "q_norm",
        ),
        Pat::Rest,
    ],
    "rope_q",
);

/// `index(h, linear(h))`.
const IDX: Pat = op("index", &[H, op("linear", &[H], "idx_k")], "indexer");

/// `linear(gate(<att>, view(qg)))`.
macro_rules! block {
    ($att:expr) => {
        op(
            "linear",
            &[op(
                "gate",
                &[$att, op("view", &[Pat::Any("qg")], "g_view")],
                "attn_gated",
            )],
            "wo",
        )
    };
}

const ATT_IDX: Pat = op("attend", &[QR, IDX], "attn_pregate");
const ATT: Pat = op("attend", &[QR], "attn_pregate");

/// With the QSA indexer.
pub(crate) const PAT: Pat = block!(ATT_IDX);
/// Dense.
pub(crate) const PAT_D: Pat = block!(ATT);
/// The k / v side.
pub(crate) const PAT_KV: Pat = op(
    "kv_append",
    &[
        op(
            "rope",
            &[
                op(
                    "rms_norm",
                    &[op("view", &[op("linear", &[H], "wk")], "k_view")],
                    "k_norm",
                ),
                Pat::Rest,
            ],
            "rope_k",
        ),
        op("view", &[op("linear", &[H], "wv")], "v_view"),
    ],
    "kv_append",
);

static DECL: konyok_ir::KernelDecl = q::decl(&PAT, 10);
static DECL_D: konyok_ir::KernelDecl = q::decl(&PAT_D, 10);
static DECL_KV: konyok_ir::KernelDecl = q::decl(&PAT_KV, 10);

pub(crate) static Q_ATTN: QK = QK {
    id: "q_attn",
    decl: &DECL,
    guard,
    prepare,
    emit,
};
pub(crate) static Q_ATTN_D: QK = QK {
    id: "q_attn_d",
    decl: &DECL_D,
    guard,
    prepare,
    emit,
};
pub(crate) static Q_ATTN_KV: QK = QK {
    id: "q_attn_kv",
    decl: &DECL_KV,
    guard,
    prepare: prepare_kv,
    emit: emit_kv,
};
konyok_core::register!(konyok_ir::KernelRegistry, Q_ATTN);
konyok_core::register!(konyok_ir::KernelRegistry, Q_ATTN_D);
konyok_core::register!(konyok_ir::KernelRegistry, Q_ATTN_KV);

/// The kernel's part.
#[derive(Clone, Debug)]
pub(crate) struct AttnK {
    pub mixer: Mixer,
    pub il: usize,
    /// The decode rows of several sequences: the `wq`, `wk` / `wv`, `idx_k` and `wo` projections
    /// run once over every row ([`emit`]); the fragments run what lies between them.
    pub lifted: bool,
}

/// QPOS (qwen35 rev 2 / gemma4 V14-04): the eager lifts (f/attn.rs, f/qkn_attn.rs) read
/// `rope(q, pos)` and `attend(q, lim)` through `seams.rs` [`Pat::Rest`]; these kernels rope from
/// the call's `pos0` and mask causally, so a block whose ropes take a pos input or whose `attend`
/// takes anything beyond `q` (and the QSA indexer's `index`) is declined by all three kernels
/// (`q_attn_kv` too: its block would otherwise half-run on the plan) and the graph falls back to
/// eager. Text-only graphs (no such inputs) match as before.
fn guard(m: &Match, cx: &SelectCx<'_>) -> bool {
    let g = cx.g;
    let at = match q::bound(m, "attn_pregate") {
        Ok(at) => Some(at),
        Err(_) => q::bound(m, "kv_append").ok().and_then(|app| {
            let st = g.nodes.get(app as usize)?.state?;
            g.nodes
                .iter()
                .position(|n| n.op == "attend" && n.state == Some(st))
                .map(|i| i as NodeId)
        }),
    };
    at.is_some_and(|at| plain(g, at))
}

/// Whether the attention block of `attend` node `at` has none of the 3v pos / lim inputs:
/// `attend(rope(q)[, ver][, index(..)])`, its q and k ropes one input each.
pub(crate) fn plain(g: &Graph, at: NodeId) -> bool {
    let Some(n) = g.nodes.get(at as usize) else {
        return false;
    };
    let ver = n.ins.get(1).is_some_and(|&v| {
        g.vals.get(v as usize).is_some_and(|x| {
            x.ty.kind == konyok_ir::VKind::Ids && x.ty.dims[..] == [konyok_ir::Dim::C(1)]
        })
    });
    let Some(rest) = n.ins.get(1 + usize::from(ver)..) else {
        return false;
    };
    let att_ok = match rest {
        [] => true,
        [ix] => src(g, *ix).is_some_and(|w| q::op_of(g, w) == "index"),
        _ => false,
    };
    let one = |r: Result<NodeId>| {
        r.ok()
            .and_then(|r| g.nodes.get(r as usize))
            .is_some_and(|r| r.ins.len() == 1)
    };
    att_ok && one(input(g, at, 0, "rope")) && one(kv_rope(g, at))
}

/// The k `rope` of the block whose `attend` is `at` (input 0 of the `kv_append` of its state).
fn kv_rope(g: &Graph, at: NodeId) -> Result<NodeId> {
    let st = g.nodes.get(at as usize).and_then(|n| n.state);
    let app = g
        .nodes
        .iter()
        .position(|n| n.op == "kv_append" && n.state.is_some() && n.state == st)
        .ok_or_else(|| Error::Format(format!("q_attn: no kv_append of the state of node {at}")))?
        as NodeId;
    input(g, app, 0, "rope")
}

/// The writer of `v`.
fn src(g: &Graph, v: u32) -> Option<NodeId> {
    g.vals.get(v as usize)?.src
}

/// The writer of input `i` of node `n`, if it is a `op` node.
fn input(g: &Graph, n: NodeId, i: usize, op: &str) -> Result<NodeId> {
    g.nodes
        .get(n as usize)
        .and_then(|x| x.ins.get(i))
        .and_then(|&v| src(g, v))
        .filter(|&w| q::op_of(g, w) == op)
        .ok_or_else(|| Error::Format(format!("q_attn: node {n}: input {i} is not a {op}")))
}

/// The k / v side of the block whose `attend` is `at`: (`wk`, `wv`, `k_norm`) through the
/// `kv_append` of the same state.
fn kv_side(g: &Graph, at: NodeId) -> Result<(NodeId, NodeId, NodeId)> {
    let st = g.nodes.get(at as usize).and_then(|n| n.state);
    let app = g
        .nodes
        .iter()
        .position(|n| n.op == "kv_append" && n.state.is_some() && n.state == st)
        .ok_or_else(|| Error::Format(format!("q_attn: no kv_append of the state of node {at}")))?
        as NodeId;
    let rope = kv_rope(g, at)?;
    let kn = input(g, rope, 0, "rms_norm")?;
    let kview = input(g, kn, 0, "view")?;
    let wk = input(g, kview, 0, "linear")?;
    let vview = input(g, app, 1, "view")?;
    let wv = input(g, vview, 0, "linear")?;
    Ok((wk, wv, kn))
}

fn prepare(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let at = q::bound(m, "attn_pregate")?;
    if !plain(g, at) {
        return Err(Error::Unsupported(format!(
            "q_attn: node {at}: rope pos / attend lim inputs (3v) run eager"
        )));
    }
    let il = q::layer(g, at);
    let (wk, wv, kn) = kv_side(g, at)?;
    let kv_st = g.nodes.get(at as usize).and_then(|n| n.state);
    let ix = q::bound(m, "indexer").ok();
    let ix_st = ix.and_then(|n| g.nodes.get(n as usize).and_then(|x| x.state));
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let a = Act::of(ld, &hp);
    let k = ld.wt(wk, "w")?;
    let v = ld.wt(wv, "w")?;
    q::matrix(ld, &k)?;
    q::matrix(ld, &v)?;
    let idx = match ix {
        Some(n) => {
            let iq = ld.wt(n, "q")?;
            q::matrix(ld, &iq)?;
            Some(IdxW {
                q: iq,
                k: q::wt(ld, m, "idx_k", "w")?,
                qn: ld.vec(n, "qn")?,
                kn: ld.vec(n, "kn")?,
            })
        }
        None => None,
    };
    let mixer = Mixer::Attn {
        q: q::wt(ld, m, "wq", "w")?,
        k,
        v,
        o: q::wt(ld, m, "wo", "w")?,
        qn: q::vec(ld, m, "q_norm", "g")?,
        kn: ld.vec(kn, "g")?,
        idx,
    };
    let (nkv, hd) = (hp.n_head_kv as u64, hp.head_dim as u64);
    let row = nkv * hd * 2;
    let p = q::state_parts(ld, kv_st, &[(row, 64 * row), (row, 64 * row)])?;
    q::tails(ld, kv_st, &[(0, Tail::Unused), (1, Tail::Unused)]);
    let mut s = Sq::none(&a);
    s.kc = p[0].clone();
    s.vc = p[1].clone();
    if ix.is_some() {
        let d = hp.idx_dim as u64 * 4;
        let pools = (ld.max_ctx() / hp.kpool.max(1) + 1) as u64 * d;
        let p = q::state_parts(ld, ix_st, &[(d, 0), (0, pools)])?;
        let ratio = hp.kpool.max(1);
        q::tails(ld, ix_st, &[(1, Tail::Pooled { ratio, row: d })]);
        s.ikr = p[0].clone();
        s.pk = p[1].clone();
    }
    let k = Knobs::of(ld);
    Ok(Pre(Cx {
        hp,
        l: AttnK {
            mixer,
            il,
            lifted: false,
        },
        a,
        s,
        k,
        st: St {
            il: il as i32,
            ..St::default()
        },
    })
    .prep())
}

pub(crate) fn frags<'a>() -> [Frag<Cx<AttnK>, QEnc<'a>>; 3] {
    [
        Frag {
            id: "F-q-11",
            emit: q_attn_prep::emit,
        },
        Frag {
            id: "F-q-12",
            emit: q_attn_idx::emit,
        },
        Frag {
            id: "F-q-13",
            emit: q_attn_run::emit,
        },
    ]
}

/// Per sequence (BAT-06,  §2: `attn_prep` appends to the slot's caches,
/// `attend` reads `p0 + nt` keys): the whole block, `cur` / `bo` from the sequence's first row.
///
/// Decode rows of several sequences: the projections (`wq`, `wk` / `wv`, `idx_k`, `wo`) run once
/// over every row (a decode row's sums do not depend on the call's other rows), and so do the
/// cache append, the indexer's caches and the attention where [`Rows::of`] can place every
/// sequence; else those run per sequence. An MTP fill pass ends with the caches. One sequence keeps the launch list of the per-sequence
/// form.
fn emit(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let mut c = Pre::<AttnK>::of(p, e)?;
    if e.seqs().len() <= 1 || e.only().is_some() {
        return q::per_seq(&c, e, &q::at_mixer, &mut |c, e| q::run(&frags(), c, e));
    }
    c.l.lifted = true;
    let fills = super::q_mtp::fills(e);
    let mut all = c.clone();
    proj_in(&mut all, &mut QEnc::new(&mut *e))?;
    match Rows::of(&c, e)? {
        Some(rows) => {
            rows.prepare(&all, &mut QEnc::new(&mut *e))?;
            if matches!(&c.l.mixer, Mixer::Attn { idx: Some(_), .. })
                && !rows.index(&all, &mut QEnc::new(&mut *e))?
            {
                q::per_seq(&c, e, &at_lifted, &mut |c, e| q_attn_idx::emit(c, e))?;
            }
            if fills {
                return Ok(());
            }
            rows.attend(&all, &mut QEnc::new(&mut *e))?;
        }
        None => q::per_seq(&c, e, &at_lifted, &mut |c, e| q::run(&frags(), c, e))?,
    }
    if fills {
        return Ok(());
    }
    proj_out(&mut all, &mut QEnc::new(e))
}

/// The rows of a decode call as the tables of the one-launch kernels ([`attn_rows`],
/// [`index_rows`]).
struct Rows {
    /// [`attn_rows::ROW_WORDS`] words per row.
    attention: Vec<u64>,
    /// The most key splits of a row (1: no row is split).
    splits: usize,
    /// [`index_rows::STORE_WORDS`] words per row, [`index_rows::POOL_WORDS`] per completed block;
    /// `None`: the index kernels cannot place a sequence's keys.
    index: Option<(Vec<u64>, Vec<u64>)>,
}

impl Rows {
    /// The tables of the call `e` encodes, or `None` when the kernels cannot take one of its
    /// sequences: another head size, a sequence that attends to selected pools, or a slot whose
    /// caches the encoder cannot place ([`state_offset`]). Each row runs the kernel its sequence
    /// runs alone ([`q_attn_run`]).
    fn of(c: &Cx<AttnK>, e: &mut dyn Encoder) -> Result<Option<Rows>> {
        let Mixer::Attn { idx, .. } = &c.l.mixer else {
            return Ok(None);
        };
        let hp = &c.hp;
        if hp.head_dim != attn_rows::HEAD_DIM || q_attn_run::whole_entry() != "q_attn" {
            return Ok(None);
        }
        let sequences = e.seqs().to_vec();
        let mut attention = Vec::with_capacity(c.st.nt * attn_rows::ROW_WORDS);
        let mut most = 1;
        let mut index = idx
            .as_ref()
            .filter(|_| hp.idx_dim == index_rows::INDEX_DIM)
            .map(|_| (Vec::new(), Vec::new()));
        for (place, sequence) in sequences.iter().enumerate() {
            let (rows, first) = (sequence.rows.len(), sequence.pos0);
            if q_attn_run::selects(hp, idx.is_some(), first + rows) {
                return Ok(None);
            }
            e.focus(Some(place))?;
            let caches =
                [&c.s.kc, &c.s.vc].map(|part| state_offset(e, part, size_of::<half::f16>()));
            let keys = [&c.s.ikr, &c.s.pk].map(|part| {
                index
                    .is_some()
                    .then(|| state_offset(e, part, size_of::<f32>()))
            });
            e.focus(None)?;
            let [Some(key_offset), Some(value_offset)] = caches else {
                return Ok(None);
            };
            let splits = q_attn_run::splits(c, rows, first + rows);
            most = most.max(splits);
            for position in first..first + rows {
                attention.extend([position as u64, key_offset, splits as u64, value_offset]);
            }
            index = match (index, keys) {
                (Some((mut store, mut pool)), [Some(Some(raw)), Some(Some(pooled))]) => {
                    for position in first..first + rows {
                        store.extend([position as u64, raw]);
                    }
                    for block in q_attn_idx::completed_blocks(first, rows, hp.kpool.max(1)) {
                        pool.extend([block as u64, raw, pooled]);
                    }
                    Some((store, pool))
                }
                _ => None,
            };
        }
        let partials = hp.n_head * c.st.nt * most * attn_rows::PARTIAL * 4;
        if most > 1 && partials > c.a.apart.len() {
            return Ok(None);
        }
        Ok(Some(Rows {
            attention,
            splits: most,
            index,
        }))
    }

    /// The words of a launch: `constants`, then `table`.
    fn words(constants: &[u64], table: &[u64]) -> Vec<u64> {
        let mut words = constants.to_vec();
        words.resize(attn_rows::TABLE, 0);
        words.extend_from_slice(table);
        words
    }

    /// Norm, rotary position and cache append of every row.
    fn prepare(&self, c: &Cx<AttnK>, e: &mut QEnc<'_>) -> Result<()> {
        let Mixer::Attn {
            qn: query_norm,
            kn: key_norm,
            ..
        } = &c.l.mixer
        else {
            return Err(not_attention());
        };
        let (hp, a) = (&c.hp, &c.a);
        let constants = [
            hp.n_head as u64,
            hp.n_head_kv as u64,
            hp.head_dim as u64,
            hp.n_rot as u64,
            q::fb(hp.rope_base),
            q::fb(hp.eps),
        ];
        let pipeline = e.pso("attn_prep_rows")?;
        e.dispatch(
            "seq_attn_prep",
            &pipeline,
            &[
                &a.qf, &a.kr, &a.vr, query_norm, key_norm, &a.q, &c.s.kc, &c.s.vc, &a.qh,
            ],
            &Self::words(&constants, &self.attention),
            (hp.n_head + hp.n_head_kv, c.st.nt, 1),
            attn_rows::THREADS as usize,
        );
        Ok(())
    }

    /// The raw index keys of every row and the pooled keys of the blocks they complete; `false`:
    /// not placed, nothing launched.
    fn index(&self, c: &Cx<AttnK>, e: &mut QEnc<'_>) -> Result<bool> {
        let Mixer::Attn { idx: Some(ix), .. } = &c.l.mixer else {
            return Err(not_attention());
        };
        let Some((store, pool)) = &self.index else {
            return Ok(false);
        };
        let hp = &c.hp;
        let threads = index_rows::THREADS as usize;
        let pipeline = e.pso("index_store_rows")?;
        e.dispatch(
            "seq_idx_store",
            &pipeline,
            &[&c.a.ik, &c.s.ikr],
            &Self::words(&[], store),
            (c.st.nt, 1, 1),
            threads,
        );
        if pool.is_empty() {
            return Ok(true);
        }
        let constants = [
            hp.kpool.max(1) as u64,
            q::fb(hp.eps),
            hp.n_rot as u64,
            q::fb(hp.rope_base),
        ];
        let pipeline = e.pso("index_pool_rows")?;
        e.dispatch(
            "seq_idx_pool",
            &pipeline,
            &[&c.s.ikr, &ix.kn, &c.s.pk],
            &Self::words(&constants, pool),
            (pool.len() / index_rows::POOL_WORDS, 1, 1),
            threads,
        );
        Ok(true)
    }

    /// The attention of every row: the whole rows, then the split ones in two launches.
    fn attend(&self, c: &Cx<AttnK>, e: &mut QEnc<'_>) -> Result<()> {
        let (hp, a, state) = (&c.hp, &c.a, &c.s);
        let threads = attn_rows::THREADS as usize;
        let (heads, rows) = (hp.n_head, c.st.nt);
        let pool = hp.kpool.max(1);
        let constants = [
            heads as u64,
            hp.n_head_kv as u64,
            0,
            q::fb(1.0f32 / (hp.head_dim as f32).sqrt()),
            0,
            pool as u64,
            (c.k.max_ctx / pool + 1) as u64,
            q_attn_run::SPLIT_KEYS as u64,
            self.splits as u64,
        ];
        let splits = self.attention.iter().skip(2).step_by(attn_rows::ROW_WORDS);
        if splits.clone().any(|&splits| splits < 2) {
            let pipeline = e.pso("attn_rows")?;
            e.dispatch(
                "seq_attn",
                &pipeline,
                &[&a.q, &state.kc, &state.vc, &a.qf, &a.ao, &a.keep],
                &Self::words(&constants[..7], &self.attention),
                (heads, rows, 1),
                threads,
            );
        }
        if self.splits < 2 {
            return Ok(());
        }
        let pipeline = e.pso("attn_split_rows")?;
        e.dispatch(
            "seq_attn_split",
            &pipeline,
            &[&a.q, &state.kc, &state.vc, &a.apart, &a.keep],
            &Self::words(&constants, &self.attention),
            (heads, rows, self.splits),
            threads,
        );
        let pipeline = e.pso("attn_combine_rows")?;
        e.dispatch(
            "seq_attn_combine",
            &pipeline,
            &[&a.apart, &a.qf, &a.ao],
            &Self::words(&[heads as u64, self.splits as u64], &self.attention),
            (heads, rows, 1),
            threads,
        );
        Ok(())
    }
}

fn not_attention() -> Error {
    Error::Internal("q_attn: the layer's mixer is not Attn".into())
}

/// The input projections over the call's rows (the lifted decode of [`emit`]).
fn proj_in(c: &mut Cx<AttnK>, e: &mut QEnc<'_>) -> Result<()> {
    let Mixer::Attn { q, k, v, idx, .. } = c.l.mixer.clone() else {
        return Err(not_attention());
    };
    let (embed, rows) = (c.hp.n_embd, c.st.nt);
    let a = c.a.clone();
    q_mm::mm(c, e, &q, &a.cur, embed, &a.qf, rows)?;
    q_mm2::mm2(c, e, &k, &v, &a.cur, embed, &a.kr, &a.vr, rows)?;
    if let Some(ix) = &idx {
        q_mm::mm(c, e, &ix.k, &a.cur, embed, &a.ik, rows)?;
    }
    Ok(())
}

/// `wo` over the call's rows and the tap (the lifted decode of [`emit`]).
fn proj_out(c: &mut Cx<AttnK>, e: &mut QEnc<'_>) -> Result<()> {
    let Mixer::Attn { o, .. } = c.l.mixer.clone() else {
        return Err(not_attention());
    };
    let (embed, rows) = (c.hp.n_embd, c.st.nt);
    let width = c.hp.n_head * c.hp.head_dim;
    let (ao, bo) = (c.a.ao.clone(), c.a.bo.clone());
    q_mm::mm(c, e, &o, &ao, width, &bo, rows)?;
    let tapped = rows.min(c.k.tap_rows);
    e.tap("attn_output", c.l.il as i32, &bo, embed, tapped)
}

/// [`q::per_seq`]'s `at` of the lifted decode: [`q::at_mixer`], and the projections' rows
/// (`qf`, `kr`, `vr`, `ik`: the weight's rows per row; `ao [T][nh·hd]`) from row `first_row`.
fn at_lifted(c: &mut Cx<AttnK>, first_row: usize) {
    q::at_mixer(c, first_row);
    let Mixer::Attn { q, k, v, idx, .. } = &c.l.mixer else {
        return;
    };
    let bytes = |weight: &crate::plan::cx::Wt| weight.rows * weight.n_expert * 4;
    let a = &mut c.a;
    a.qf = q::from_row(&a.qf, first_row, bytes(q));
    a.kr = q::from_row(&a.kr, first_row, bytes(k));
    a.vr = q::from_row(&a.vr, first_row, bytes(v));
    if let Some(ix) = idx {
        a.ik = q::from_row(&a.ik, first_row, bytes(&ix.k));
    }
    a.ao = q::from_row(&a.ao, first_row, c.hp.n_head * c.hp.head_dim * 4);
}

/// The k / v side: nothing of its own (`q_attn` emits the block).
fn prepare_kv(_m: &Match, _lx: &mut LoadCx<'_>) -> Result<Prep> {
    Ok(Prep(Box::new(())))
}

fn emit_kv(_m: &Match, _p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    Ok(())
}
