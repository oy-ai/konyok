// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-2 (T-S): hy attention (`hy:metal.rs` `attention`), the MDF block `attn`.
//!
//! A state effect has no value edge (`kv_append` → `attend`), so the block is two kernels:
//! - `hy_attn_kv` (root `kv_append(concat(rms_norm(view(linear(h))), rope(view(..))))`): the k
//!   side. It emits nothing: the engine writes the cache in the `qkv` launch together with
//!   `q_a`'s norm, which is `hy_attn`'s first fragment (the tiler orders the `kv_append` step
//!   first, and that step is empty).
//! - `hy_attn` (root the block's `linear` `wo`, `attend(q, ..)` with any further inputs: dense,
//!   or the previous layer's selection) and `hy_attn_idx` (rank above: `attend(q,
//!   index(qan, h, layer_norm(linear(h))))`, the layer's own indexer, exported since later
//!   layers reuse its selection). Both emit the whole engine function: their weights are the
//!   engine's `LayerW` names, the k side (`wkv`, `kv_norm`) found from the `kv_append` on the
//!   `attend`'s state, the caches `kc` (`kv` state) and `kci` (the indexer's `ix` state).
//!
//! Prologue ([`attn_st`], pure in `P`, `p0`, `nt`): `sparse`, `kflag`, `nk_max`, `chunk`, `ns`,
//! `split` (`hy:metal.rs` `attention`). Fragments: F-hy-04 `hy_attn_qkv` (`902–935`), F-hy-05
//! `hy_attn_idx` (`936–962`), F-hy-06 `hy_attn_run` (`963–989`).

#![allow(dead_code)]

use super::hy::{self, ATTN_SPLIT_MAX, Cx, GEMV_T, Hp, HyEnc, Idx, Knobs};
use super::seam::{self, PK, decl, node, node_opt, op, opx, val};
use super::shared_ds::prelude::*;
use super::{hy_attn_idx, hy_attn_qkv, hy_attn_run};

const H: Pat = Pat::Any("h");

/// `q_a_norm(wq_a(h))`, read by `wq_b` and the indexer.
const QAN: Pat = opx("rms_norm", &[op("linear", &[H], "wq_a")], "q_a_norm");
/// `concat(view(wk_b(view(wq_b(qan)))), rope(view(q)))`.
const Q3: Pat = op(
    "concat",
    &[
        op(
            "view",
            &[op(
                "linear",
                &[op("view", &[op("linear", &[QAN], "wq_b")], "q_nope")],
                "wk_b",
            )],
            "ql_view",
        ),
        op("rope", &[op("view", &[Pat::Any("q")], "q_rope")], "rope_q"),
    ],
    "q_row",
);

const INDEX: Pat = opx(
    "index",
    &[
        Pat::Any("qan"),
        H,
        op("layer_norm", &[op("linear", &[H], "idx_k")], "idx_k_norm"),
    ],
    "indexer",
);

const ATTEND: Pat = op("attend", &[Q3, Pat::Rest], "attn");
const ATTEND_IDX: Pat = op("attend", &[Q3, INDEX], "attn");

/// `wo(gate(wv_b(view(attend)), wgate(h)))`.
macro_rules! block {
    ($att:expr) => {
        op(
            "linear",
            &[op(
                "gate",
                &[
                    op("linear", &[op("view", &[$att], "o_latent")], "wv_b"),
                    op("linear", &[H], "wgate"),
                ],
                "gate_mul",
            )],
            "wo",
        )
    };
}

pub(crate) const P_ATTN: Pat = block!(ATTEND);
pub(crate) const P_ATTN_IDX: Pat = block!(ATTEND_IDX);

/// The k side: `kv_append(concat(kv_norm(view(wkv_a(h))), rope(view(kv))))`.
pub(crate) const P_KV: Pat = op(
    "kv_append",
    &[op(
        "concat",
        &[
            op(
                "rms_norm",
                &[op("view", &[op("linear", &[H], "wkv_a")], "kl_view")],
                "kv_norm",
            ),
            op(
                "rope",
                &[op("view", &[Pat::Any("kv")], "kr_view")],
                "rope_k",
            ),
        ],
        "k_row",
    )],
    "kv_append",
);

/// A layer's attention weights (`hy:metal.rs` `LayerW` names) and caches.
#[derive(Debug, Clone)]
pub(crate) struct AttnW {
    pub idx: Option<Idx>,
    pub sinks: B,
    pub wq_a: Wt,
    pub q_a_norm: B,
    pub wq_b: Wt,
    pub wkv: Wt,
    pub kv_norm: B,
    pub wk_b: Wt,
    pub wv_b: Wt,
    pub wo: Wt,
    pub wgate: Wt,
    /// The latent KV cache `[ctx][kv_lora + n_rot]` half (`self.kc[il]`).
    pub kc: B,
    /// The indexer key cache `[ctx][idx_dim]` half of a layer that owns one (`self.kci[il]`).
    pub kci: Option<B>,
}

/// The prologue of a step (`hy:metal.rs` `attention`'s locals).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnSt {
    /// Attend over the indexer's top-k (`idx_topk > 0 && p0 + nt > idx_topk`, not forced dense).
    pub sparse: bool,
    pub kflag: usize,
    pub nk_max: usize,
    pub chunk: usize,
    pub ns: usize,
    /// Split-key decode attention.
    pub split: bool,
}

/// The context of the attention fragments.
pub(crate) type AttnCx = Cx<AttnW, AttnSt>;

/// The prologue: pure in the hparams, knobs, `p0` and `nt`.
pub(crate) fn attn_st(hp: &Hp, k: &Knobs, p0: usize, nt: usize) -> AttnSt {
    let kk = hp.idx_topk;
    let sparse = kk > 0 && p0 + nt > kk && !k.force_dense;
    let kflag = if sparse { kk } else { 0 };
    let nk_max = if sparse { kk } else { p0 + nt };
    let chunk = nk_max.div_ceil(ATTN_SPLIT_MAX).max(k.attn_chunk);
    let ns = nk_max.div_ceil(chunk);
    let split = k.split_attn && nt <= GEMV_T && ns > 1;
    AttnSt {
        sparse,
        kflag,
        nk_max,
        chunk,
        ns,
        split,
    }
}

fn guard_kv(_m: &Match, cx: &SelectCx<'_>) -> bool {
    hy::is_hy(cx.g)
}

fn guard_attn(m: &Match, cx: &SelectCx<'_>) -> bool {
    hy::is_hy(cx.g) && q_is_wq_b(cx.g, m)
}

/// Dense, or a selection of an earlier layer (a layer's own indexer is `hy_attn_idx`).
fn guard_reuse(m: &Match, cx: &SelectCx<'_>) -> bool {
    let g = cx.g;
    let own = node(m, "attn").ok().and_then(|a| {
        let sel = *g.nodes[a as usize].ins.get(1)?;
        let ix = seam::src(g, sel)?;
        Some(g.nodes[ix as usize].op == "index" && seam::layer(g, ix) == seam::layer(g, a))
    });
    guard_attn(m, cx) && own != Some(true)
}

/// The rope side reads `wq_b`'s output.
fn q_is_wq_b(g: &Graph, m: &Match) -> bool {
    node(m, "wq_b").ok().and_then(|n| seam::out(g, n)) == val(m, "q")
}

/// The indexer is this layer's (else an earlier layer's selection is reused: `hy_attn`).
fn guard_idx(m: &Match, cx: &SelectCx<'_>) -> bool {
    let g = cx.g;
    guard_attn(m, cx)
        && node_opt(m, "indexer").is_some_and(|ix| seam::layer(g, ix) == seam::layer(g, m.root))
        && node(m, "q_a_norm").ok().and_then(|n| seam::out(g, n)) == val(m, "qan")
}

/// The `kv_append` on the state of `attend`.
fn kv_append_of(g: &Graph, attend: NodeId) -> Result<NodeId> {
    let st = g.nodes[attend as usize].state;
    g.nodes
        .iter()
        .position(|n| n.op == "kv_append" && st.is_some() && n.state == st)
        .map(|i| i as NodeId)
        .ok_or_else(|| Error::Format(format!("attend {attend}: no kv_append on its state")))
}

/// The writer of input `i` of node `n`, checked to be `op`.
fn arg(g: &Graph, n: NodeId, i: usize, op: &str) -> Result<NodeId> {
    g.nodes[n as usize]
        .ins
        .get(i)
        .and_then(|&v| seam::src(g, v))
        .filter(|&w| g.nodes[w as usize].op == op)
        .ok_or_else(|| Error::Format(format!("node {n}: input {i} is not a {op}")))
}

fn prep_attn(m: &Match, g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, k, a) = hy::base(ld)?;
    let att = node(m, "attn")?;
    let ap = kv_append_of(g, att)?;
    let cat = arg(g, ap, 0, "concat")?;
    let kvn = arg(g, cat, 0, "rms_norm")?;
    let wkv = arg(g, arg(g, kvn, 0, "view")?, 0, "linear")?;
    let st = g.nodes[att as usize]
        .state
        .ok_or_else(|| Error::Format("attend without a state".into()))?;
    let kc = ld.state(st, 0, (hp.kv_row() * 2) as u64, 0);
    let (idx, kci) = match node_opt(m, "indexer") {
        Some(ix) => {
            let i = Idx {
                q_b: ld.wt(ix, "q")?,
                k: ld.wt(node(m, "idx_k")?, "w")?,
                k_norm_w: ld.vec(node(m, "idx_k_norm")?, "g")?,
                k_norm_b: ld.vec(node(m, "idx_k_norm")?, "b")?,
                proj: ld.wt(ix, "proj")?,
            };
            let state = g.nodes[ix as usize]
                .state
                .ok_or_else(|| Error::Format("index without a state".into()))?;
            (
                Some(i),
                Some(ld.state(state, 0, (hp.idx_dim * 2) as u64, 0)),
            )
        }
        None => (None, None),
    };
    let w = AttnW {
        idx,
        sinks: ld.vec(att, "sinks")?,
        wq_a: ld.wt(node(m, "wq_a")?, "w")?,
        q_a_norm: ld.vec(node(m, "q_a_norm")?, "g")?,
        wq_b: ld.wt(node(m, "wq_b")?, "w")?,
        wkv: ld.wt(wkv, "w")?,
        kv_norm: ld.vec(kvn, "g")?,
        wk_b: ld.wt(node(m, "wk_b")?, "w")?,
        wv_b: ld.wt(node(m, "wv_b")?, "w")?,
        wo: ld.wt(node(m, "wo")?, "w")?,
        wgate: ld.wt(node(m, "wgate")?, "w")?,
        kc,
        kci,
    };
    let mut ws = vec![&w.wq_a, &w.wq_b, &w.wkv, &w.wk_b, &w.wv_b, &w.wo, &w.wgate];
    if let Some(ix) = &w.idx {
        ws.extend([&ix.q_b, &ix.k, &ix.proj]);
    }
    hy::add_gemv(ld, &ws)?;
    let il = seam::layer(g, m.root).map_or(0, |l| l as usize);
    let mc = ld.max_ctx();
    Ok(Prep(Box::new(hy::prepared(hp, k, a, w, il, mc))))
}

fn prep_kv(_m: &Match, _g: &Graph, _ld: &mut PlanLoad) -> Result<Prep> {
    Ok(Prep(Box::new(())))
}

fn frags<'e>() -> [Frag<AttnCx, HyEnc<'e>>; 3] {
    [
        Frag {
            id: "hy_attn_qkv",
            emit: hy_attn_qkv::emit,
        },
        Frag {
            id: "hy_attn_idx",
            emit: hy_attn_idx::emit,
        },
        Frag {
            id: "hy_attn_run",
            emit: hy_attn_run::emit,
        },
    ]
}

fn emit_attn(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    hy::emit_with(
        "hy_attn",
        p,
        e,
        |c, s| attn_st(&c.hp, &c.k, s.p0, s.nt),
        &frags(),
    )
}

/// The k side's launches are `hy_attn`'s (`qkv`).
fn emit_kv(_m: &Match, _p: &Prep, _e: &mut dyn Encoder) -> Result<()> {
    Ok(())
}

pub(crate) static HY_ATTN: PK = PK {
    id: "hy_attn",
    decl: &decl(&P_ATTN, 10),
    guard: guard_reuse,
    prepare: prep_attn,
    emit: emit_attn,
};
konyok_core::register!(KernelRegistry, HY_ATTN);

pub(crate) static HY_ATTN_IDX: PK = PK {
    id: "hy_attn_idx",
    decl: &decl(&P_ATTN_IDX, 11),
    guard: guard_idx,
    prepare: prep_attn,
    emit: emit_attn,
};
konyok_core::register!(KernelRegistry, HY_ATTN_IDX);

pub(crate) static HY_ATTN_KV: PK = PK {
    id: "hy_attn_kv",
    decl: &decl(&P_KV, 10),
    guard: guard_kv,
    prepare: prep_kv,
    emit: emit_kv,
};
konyok_core::register!(KernelRegistry, HY_ATTN_KV);

#[cfg(test)]
mod tests {
    use super::*;

    fn hp(topk: usize) -> Hp {
        Hp {
            idx_topk: topk,
            ..hy::tests::hp()
        }
    }

    fn k() -> Knobs {
        Knobs {
            split_attn: true,
            q8_nr: 4,
            q8_nr_small: 8,
            attn_chunk: 32,
            force_dense: false,
        }
    }

    fn st(
        sparse: bool,
        kflag: usize,
        nk_max: usize,
        chunk: usize,
        ns: usize,
        split: bool,
    ) -> AttnSt {
        AttnSt {
            sparse,
            kflag,
            nk_max,
            chunk,
            ns,
            split,
        }
    }

    /// The prologue over the calls of `hy-t4` (`fixtures/m3/hy-t4/calls.jsonl`: top-k 2048).
    #[test]
    fn prologue_table() {
        let (h, k) = (hp(2048), k());
        for (p0, nt, want) in [
            (0, 1050, st(false, 0, 1050, 32, 33, false)),
            (1050, 1050, st(true, 2048, 2048, 32, 64, false)),
            (2100, 1, st(true, 2048, 2048, 32, 64, true)),
            (2108, 4, st(true, 2048, 2048, 32, 64, true)),
            (0, 1, st(false, 0, 1, 32, 1, false)),
            (40, 1, st(false, 0, 41, 32, 2, true)),
        ] {
            assert_eq!(attn_st(&h, &k, p0, nt), want, "p0 {p0} nt {nt}");
        }
        assert_eq!(
            attn_st(&hp(0), &k, 4095, 1),
            st(false, 0, 4096, 64, 64, true)
        );
        let k2 = Knobs {
            split_attn: false,
            force_dense: true,
            attn_chunk: 128,
            ..k
        };
        assert_eq!(
            attn_st(&h, &k2, 2100, 1),
            st(false, 0, 2101, 128, 17, false)
        );
    }
}
