// SPDX-License-Identifier: Apache-2.0

//! Task S-q-6 (S, T-S;  §3.6): the q FFN, three kernels over the blocks `moe` and
//! `dense` of `models/qwen4exp.mdf.yaml` (`Engine::moe`, `Engine::moe_prefill`, `dense_ffn` of
//! `plugins/konyok-model-qwen4exp/src/metal/{mod,dense}.rs`; `2013–2167` at `4c1df10`, `@m 4258–4671`):
//!
//! - `q_router` (root `route(linear(p))`): the routing of `moe` (`rr`: the fused router + route,
//!   else the `[router | shared gate]` GEMM, else the pair GEMV; then `route`). It also computes
//!   the shared expert's sigmoid gate (`act.sgate`), whose `linear` node belongs to `q_moe`'s
//!   match (the engine computes both in one launch). Fragment F-q-15 `q_router_f`.
//! - `q_moe` (root `add(combine(linear_id(glu(..))), gate(linear(glu(..)), linear(p)))`): the
//!   experts and the shared expert. Prologue: the decode / prefill choice ([`prefill`]); in decode
//!   the expert sync point of a streamed layer (S-q-10 `q_sync::sync_decode`, nothing when the
//!   layer is resident) before F-q-16 `q_moe_dec` (`glu2`, `down`); in prefill F-q-17
//!   `q_moe_pre` (bucketing, gather, the tile choice: its locals go to `c.l.tile`) and F-q-18
//!   `q_moe_tiles` (tiles, gate/up GEMM-id, SwiGLU, down GEMM-id, shared expert, combine; it calls
//!   `q_sync::sync_prefill` where the engine calls `self.sync_prefill`). Epilogue (seam code): the
//!   `ffn_out` tap.
//! - `q_dense` (root `linear(glu(linear(p), linear(p)))`, dense Qwen4 only: a graph without
//!   `route`): F-q-19 `q_dense` (`dense_ffn`).
//!
//! `W`: [`RouterW`], [`MoeW`], [`DenseW`] (the engine's `LayerW` names). Fragments follow the
//! substitution table of `mk/q.rs`; `self.layers[il].<f>` → `c.l.<f>`.

use super::q::{self, Cx, GEMV_T, Hp, Pre, Q8_0, QEnc};
use super::shared_matmul::{ExpertWeights, product_formats, same_formats};
use super::shared_q::{context, emit_one, register_kernel};
use super::{q_dense, q_moe_dec, q_moe_pre, q_moe_tiles, q_router_f, q_sync};
use crate::plan::cx::{PlanLoad, Wt};
use crate::plan::frag::Frag;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Encoder, LoadCx, Prep};
use konyok_ir::{Graph, Match, NodeId, Pat, SelectCx, ValId};

/// `route(linear(p))`.
pub(crate) const PAT_ROUTER: Pat = Pat::Op {
    brick: "route",
    args: &[Pat::Op {
        brick: "linear",
        args: &[Pat::Any("p")],
        bind: "ffn_gate_inp",
        export: false,
    }],
    bind: "route",
    export: true,
};

const P: Pat = Pat::Any("p");

/// `linear(glu(linear(p), linear(p)))` with the given binds.
macro_rules! swiglu_ffn {
    ($down:literal, $glu:literal, $gate:literal, $up:literal) => {
        Pat::Op {
            brick: "linear",
            args: &[Pat::Op {
                brick: "glu",
                args: &[
                    Pat::Op {
                        brick: "linear",
                        args: &[P],
                        bind: $gate,
                        export: false,
                    },
                    Pat::Op {
                        brick: "linear",
                        args: &[P],
                        bind: $up,
                        export: false,
                    },
                ],
                bind: $glu,
                export: false,
            }],
            bind: $down,
            export: false,
        }
    };
}

const SHEXP: Pat = swiglu_ffn!(
    "ffn_down_shexp",
    "glu_shexp",
    "ffn_gate_shexp",
    "ffn_up_shexp"
);

/// `add(combine(linear_id(glu(linear_id(p, s), linear_id(p, s)), s), s),
/// gate(linear(glu(linear(p), linear(p))), linear(p)))`.
pub(crate) const PAT_MOE: Pat = Pat::Op {
    brick: "add",
    args: &[
        Pat::Op {
            brick: "combine",
            args: &[
                Pat::Op {
                    brick: "linear_id",
                    args: &[
                        Pat::Op {
                            brick: "glu",
                            args: &[
                                Pat::Op {
                                    brick: "linear_id",
                                    args: &[P, Pat::Any("s")],
                                    bind: "ffn_gate_exps",
                                    export: false,
                                },
                                Pat::Op {
                                    brick: "linear_id",
                                    args: &[P, Pat::Any("s")],
                                    bind: "ffn_up_exps",
                                    export: false,
                                },
                            ],
                            bind: "glu_exp",
                            export: false,
                        },
                        Pat::Any("s"),
                    ],
                    bind: "ffn_down_exps",
                    export: false,
                },
                Pat::Any("s"),
            ],
            bind: "combine",
            export: false,
        },
        Pat::Op {
            brick: "gate",
            args: &[
                SHEXP,
                Pat::Op {
                    brick: "linear",
                    args: &[P],
                    bind: "ffn_gate_inp_shexp",
                    export: false,
                },
            ],
            bind: "gate_shexp",
            export: false,
        },
    ],
    bind: "add_shexp",
    export: true,
};

/// `linear(glu(linear(p), linear(p)))` (the dense FFN).
pub(crate) const PAT_DENSE: Pat = swiglu_ffn!("ffn_down", "glu", "ffn_gate", "ffn_up");

register_kernel!(
    Q_ROUTER,
    "q_router",
    PAT_ROUTER,
    guard_any,
    prepare_router,
    emit_router
);
register_kernel!(Q_MOE, "q_moe", PAT_MOE, guard_any, prepare_moe, emit_moe);
register_kernel!(
    Q_DENSE,
    "q_dense",
    PAT_DENSE,
    guard_dense,
    prepare_dense,
    emit_dense
);

/// `q_router`'s part: the router and the shared expert's gate row as stored, their F32 concat.
#[derive(Clone, Debug)]
pub(crate) struct RouterW {
    pub router: Wt,
    pub sgate: Wt,
    /// Router rows then the shared-gate row in one F32 copy (prefill: one GEMM).
    pub rs_cat: Option<Wt>,
}

/// The tile choice of the prefill MoE (F-q-17's locals that F-q-18 reads).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeTile {
    pub tile: konyok_quant::cube::tensor_ops::TopsTile,
    pub gx: usize,
    pub fg: konyok_quant::cube::kq::KqFmt,
    pub fd: konyok_quant::cube::kq::KqFmt,
    pub tiled: bool,
    pub mtl_n: usize,
}

/// `q_moe`'s part.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct MoeW {
    pub gate_exps: Wt,
    pub up_exps: Wt,
    pub down_exps: Wt,
    pub gate_sh: Wt,
    pub up_sh: Wt,
    pub down_sh: Wt,
    /// The shared expert's gate rows then up rows in one Q8_0 copy (prefill: one GEMM).
    pub gu_sh: Option<Wt>,
    pub il: usize,
    /// The layer's expert streaming (S-q-10; `None`: resident).
    pub stream: Option<q_sync::StreamW>,
    /// Set by F-q-17 for F-q-18.
    pub tile: Option<MoeTile>,
}

/// `q_dense`'s part (`dense::DenseW`).
#[derive(Clone, Debug)]
pub(crate) struct DenseW {
    pub gate: Wt,
    pub up: Wt,
    pub down: Wt,
    /// gate rows then up rows in one Q8_0 copy: one GEMM for both in prefill.
    pub gu: Option<Wt>,
    pub il: usize,
}

fn guard_any(_m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

/// The dense FFN: a graph without routing (the MoE's shared expert has the same shape).
fn guard_dense(_m: &Match, cx: &SelectCx<'_>) -> bool {
    !cx.g.nodes.iter().any(|n| n.op == "route")
}

/// `moe`'s branch: the prefill path (GEMM-id over expert-sorted rows) for more than [`GEMV_T`]
/// rows unless `KONYOK_Q4X_NO_GEMM` is set; else the decode GEMVs.
pub(crate) fn prefill(nt: usize) -> bool {
    nt > GEMV_T && std::env::var("KONYOK_Q4X_NO_GEMM").map_or(true, |v| v == "0")
}

/// `moe`'s `rr`: the fused router + route launch (decode, F32 router and shared gate).
pub(crate) fn rr(hp: &Hp, l: &RouterW, nt: usize) -> bool {
    let (n, k, ne) = (hp.n_embd, hp.n_used, hp.n_expert);
    nt <= GEMV_T
        && l.router.ty == q::F32
        && l.sgate.ty == q::F32
        && ne <= 1024
        && k <= 16
        && n.is_multiple_of(4)
        && std::env::var("KONYOK_Q4X_NO_RR").map_or(true, |v| v == "0")
}

/// The `Any` value bound as `name`.
fn val(m: &Match, name: &str) -> Result<ValId> {
    m.vals
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, v)| v)
        .ok_or_else(|| Error::Internal(format!("q_ffn: no value bound as {name:?}")))
}

/// The shared expert's gate: the `linear` over `p` whose output is the second input of a `gate`.
fn sgate_node(g: &Graph, p: ValId) -> Option<NodeId> {
    g.nodes.iter().enumerate().find_map(|(i, n)| {
        let out = *n.outs.first()?;
        (n.op == "linear"
            && n.ins.first() == Some(&p)
            && g.nodes
                .iter()
                .any(|r| r.op == "gate" && r.ins.get(1) == Some(&out)))
        .then_some(i as NodeId)
    })
}

/// `cat_rows`: two Q8_0 weights of one width stacked into one buffer (rows of `a`, then of `b`),
/// `None` unless both are main-file Q8_0 weights (`KONYOK_Q4X_NO_GU_CAT`: never).
fn cat_rows(ld: &mut PlanLoad, key: &str, a: &Wt, b: &Wt) -> Result<Option<Wt>> {
    if a.ty != b.ty
        || a.k != b.k
        || a.ty != Q8_0
        || std::env::var("KONYOK_Q4X_NO_GU_CAT").is_ok_and(|v| v != "0")
    {
        return Ok(None);
    }
    let (Some(fa), Some(fb)) = (q::file_of(ld, a), q::file_of(ld, b)) else {
        return Ok(None);
    };
    if fa.0 != "main" || fb.0 != "main" {
        return Ok(None);
    }
    let (ra, rb) = (
        (a.buf.0.off as usize, a.rows * a.rb),
        (b.buf.0.off as usize, b.rows * b.rb),
    );
    let (k, rows) = (a.k, a.rows + b.rows);
    let d = ld.derived(key, &mut |src| {
        let (ta, tb) = (src.tensor(&fa.1)?, src.tensor(&fb.1)?);
        if ta.bytes.is_empty() || tb.bytes.is_empty() {
            return Ok((Vec::new(), Q8_0, k, rows));
        }
        let part = |t: &konyok_loader::source::RawTensor, (o, l): (usize, usize)| {
            t.bytes
                .as_slice()
                .get(o..o + l)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| Error::Format(format!("{}: rows past the tensor", t.name)))
        };
        let mut v = part(&ta, ra)?;
        v.extend_from_slice(&part(&tb, rb)?);
        Ok((v, Q8_0, k, rows))
    })?;
    Ok(Some(Wt {
        fmt: a.fmt,
        rb: a.rb,
        n_expert: 1,
        ..d
    }))
}

/// The node bound as `bind`, its layer, the plan's load and the model's hyper-parameters.
fn site<'load>(
    m: &Match,
    load: &'load mut LoadCx<'_>,
    bind: &str,
) -> Result<(NodeId, usize, &'load mut PlanLoad, Hp)> {
    let node = q::bound(m, bind)?;
    let layer = q::layer(load.g, node);
    let plan = q::plan_load(load)?;
    let params = Hp::of(plan)?;
    Ok((node, layer, plan, params))
}

fn prepare_router(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let lin = q::bound(m, "ffn_gate_inp")?;
    let il = q::layer(g, lin);
    let sg = sgate_node(g, val(m, "p")?)
        .ok_or_else(|| Error::Format(format!("q_router layer {il}: no shared expert gate")))?;
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let router = q::wt(ld, m, "ffn_gate_inp", "w")?;
    let sgate = ld.wt(sg, "w")?;
    q::matrix(ld, &sgate)?;
    let rs_cat = q::cat2(ld, &format!("q.rs_cat.{lin}"), &router, &sgate)?;
    let l = RouterW {
        router,
        sgate,
        rs_cat,
    };
    Ok(Pre(context(ld, hp, l, il as i32)).prep())
}

fn prepare_moe(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let (root, il, plan, hp) = site(m, lx, "add_shexp")?;
    let bank = |plan: &mut PlanLoad, b: &str| plan.wt(q::bound(m, b)?, "bank");
    let (gate_exps, up_exps, down_exps) = (
        bank(plan, "ffn_gate_exps")?,
        bank(plan, "ffn_up_exps")?,
        bank(plan, "ffn_down_exps")?,
    );
    let gate_sh = q::wt(plan, m, "ffn_gate_shexp", "w")?;
    let up_sh = q::wt(plan, m, "ffn_up_shexp", "w")?;
    let down_sh = q::wt(plan, m, "ffn_down_shexp", "w")?;
    let experts = ExpertWeights {
        gate: &gate_exps,
        up: &up_exps,
        down: &down_exps,
        shared_gate: &gate_sh,
        shared_up: &up_sh,
        shared_down: &down_sh,
    };
    same_formats(plan, experts)?;
    product_formats(plan, experts)?;
    let gu_sh = cat_rows(plan, &format!("q.gu_sh.{root}"), &gate_sh, &up_sh)?;
    if let (Some(fg), Some(fs), Some(fd), Some(fsd)) =
        (gate_exps.fmt, gate_sh.fmt, down_exps.fmt, down_sh.fmt)
    {
        let f = plan.fmts("q");
        if !f.glu2.contains(&(fg, fs)) {
            f.glu2.push((fg, fs));
        }
        if !f.down.contains(&(fd, fsd)) {
            f.down.push((fd, fsd));
        }
    }
    let stream = q_sync::StreamW::of(plan, &hp, il)?;
    let l = MoeW {
        gate_exps,
        up_exps,
        down_exps,
        gate_sh,
        up_sh,
        down_sh,
        gu_sh,
        il,
        stream,
        tile: None,
    };
    Ok(Pre(context(plan, hp, l, il as i32)).prep())
}

fn prepare_dense(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let (root, il, plan, hp) = site(m, lx, "ffn_down")?;
    let gate = q::wt(plan, m, "ffn_gate", "w")?;
    let up = q::wt(plan, m, "ffn_up", "w")?;
    let down = q::wt(plan, m, "ffn_down", "w")?;
    let gu = cat_rows(plan, &format!("q.gu.{root}"), &gate, &up)?;
    let l = DenseW {
        gate,
        up,
        down,
        gu,
        il,
    };
    Ok(Pre(context(plan, hp, l, il as i32)).prep())
}

fn emit_router(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    emit_one(p, e, "F-q-15", q_router_f::emit)
}

pub(crate) fn moe_frags<'a>() -> [Frag<Cx<MoeW>, QEnc<'a>>; 4] {
    [
        Frag {
            id: "sync",
            emit: sync,
        },
        Frag {
            id: "F-q-16",
            emit: q_moe_dec::emit,
        },
        Frag {
            id: "F-q-17",
            emit: q_moe_pre::emit,
        },
        Frag {
            id: "F-q-18",
            emit: q_moe_tiles::emit,
        },
    ]
}

/// The decode sync point of a streamed layer (`moe`: `let ep = self.sync_decode(e, il, nt)?`);
/// its pointer table goes to `c.l.stream`'s `ep`.
fn sync(c: &mut Cx<MoeW>, e: &mut QEnc<'_>) -> Result<()> {
    if prefill(c.st.expert_product(c.st.nt)) {
        return Ok(());
    }
    q_sync::sync_decode(c, e)
}

fn emit_moe(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let mut c = Pre::<MoeW>::of(p, e)?;
    let mut e = QEnc::new(e);
    q::run(&moe_frags(), &mut c, &mut e)?;
    if e.only().is_none() {
        let (n, nt, il) = (c.hp.n_embd, c.st.nt, c.l.il);
        let bo = c.a.bo.clone();
        e.tap("ffn_out", il as i32, &bo, n, nt.min(c.k.tap_rows))?;
    }
    Ok(())
}

fn emit_dense(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    emit_one(p, e, "F-q-19", q_dense::emit)
}
