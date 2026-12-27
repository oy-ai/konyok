// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-3 (T-S): the hy FFN blocks (`hy:metal.rs` `ffn`).
//!
//! - `hy_dense` (root `ffn_down(glu(ffn_gate(p), ffn_up(p)))`, the MDF block `dense`): the first
//!   `n_dense_lead` layers. Fragment F-hy-07 `hy_dense.rs` (`991–1009`).
//! - `hy_moe` (root `add(combine(linear_id(glu(linear_id(p, route(linear(p))), linear_id(p, s)),
//!   s), s), linear(glu(linear(p), linear(p))))`, the MDF block `moe`): the router launch, the
//!   route, then the experts with the shared expert fused (`glu2`, `down`) or, past `GEMV_T`
//!   rows, `moe_prefill`. Fragments F-hy-08 `hy_moe_dec.rs` (`1010–1048`) and F-hy-02
//!   `hy_moe_pre.rs` (`805–862`, called from it).
//!
//! The plan row named a third kernel `hy_router` (root `route(linear)`); the engine runs router
//! and experts in one function and the route is read only by this block, so `hy_moe` holds the
//! route (one kernel, the engine's order).

#![allow(dead_code)]

use super::hy::{self, Cx, HyEnc, Moe};
use super::seam::{self, PK, decl, node, op, out, val};
use super::shared_ds::prelude::*;
use super::shared_matmul::{expert_weights, product_formats, same_formats};
use super::{hy_dense, hy_moe_dec};

const P: Pat = Pat::Any("p");
const S: Pat = Pat::Any("s");

/// `ffn_down(glu(ffn_gate(p), ffn_up(p)))`.
pub(crate) const P_DENSE: Pat = op(
    "linear",
    &[op(
        "glu",
        &[op("linear", &[P], "ffn_gate"), op("linear", &[P], "ffn_up")],
        "glu",
    )],
    "ffn_down",
);

const ROUTE: Pat = op("route", &[op("linear", &[P], "ffn_gate_inp")], "route");

/// The routed experts: `combine(down(glu(gate(p, route), up(p, s)), s), s)`.
const EXPERTS: Pat = op(
    "combine",
    &[
        op(
            "linear_id",
            &[
                op(
                    "glu",
                    &[
                        op("linear_id", &[P, ROUTE], "ffn_gate_exps"),
                        op("linear_id", &[P, S], "ffn_up_exps"),
                    ],
                    "glu_exp",
                ),
                S,
            ],
            "ffn_down_exps",
        ),
        S,
    ],
    "combine",
);

const SHARED: Pat = op(
    "linear",
    &[op(
        "glu",
        &[
            op("linear", &[P], "ffn_gate_shexp"),
            op("linear", &[P], "ffn_up_shexp"),
        ],
        "glu_shexp",
    )],
    "ffn_down_shexp",
);

/// `add(experts, shared)`.
pub(crate) const P_MOE: Pat = op("add", &[EXPERTS, SHARED], "add_shexp");

/// A dense layer: `(gate, up, down)` (`hy:metal.rs` `LayerW::dense`).
#[derive(Debug, Clone)]
pub(crate) struct DenseW {
    pub dense: (Wt, Wt, Wt),
}

/// A MoE layer (`hy:metal.rs` `LayerW::moe`).
#[derive(Debug, Clone)]
pub(crate) struct MoeW {
    pub moe: Moe,
}

/// The block's output goes to its `hc_post` (not a MoE's shared expert, which an `add` reads).
fn guard_dense(m: &Match, cx: &SelectCx<'_>) -> bool {
    hy::is_hy(cx.g)
        && out(cx.g, m.root).is_some_and(|f| {
            seam::readers(cx.g, f)
                .iter()
                .any(|&r| cx.g.nodes[r as usize].op == "hc_post")
        })
}

/// Every `s` is the route's output.
fn guard_moe(m: &Match, cx: &SelectCx<'_>) -> bool {
    hy::is_hy(cx.g) && node(m, "route").ok().and_then(|n| out(cx.g, n)) == val(m, "s")
}

fn il_of(g: &Graph, m: &Match) -> usize {
    seam::layer(g, m.root).map_or(0, |l| l as usize)
}

fn prep_dense(m: &Match, g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, k, a) = hy::base(ld)?;
    let w = |ld: &mut PlanLoad, b: &str| node(m, b).and_then(|n| ld.wt(n, "w"));
    let dense = (w(ld, "ffn_gate")?, w(ld, "ffn_up")?, w(ld, "ffn_down")?);
    hy::add_gemv(ld, &[&dense.2])?;
    let p = (dense.0.fmt()?, dense.1.fmt()?);
    let f = ld.fmts(hy::FLAVOR);
    if !f.glu.contains(&p) {
        f.glu.push(p);
    }
    let mc = ld.max_ctx();
    Ok(Prep(Box::new(hy::prepared(
        hp,
        k,
        a,
        DenseW { dense },
        il_of(g, m),
        mc,
    ))))
}

fn prep_moe(m: &Match, g: &Graph, ld: &mut PlanLoad) -> Result<Prep> {
    let (hp, k, a) = hy::base(ld)?;
    let w = |ld: &mut PlanLoad, b: &str, slot: &str| node(m, b).and_then(|n| ld.wt(n, slot));
    let route = node(m, "route")?;
    let mo = Moe {
        gate_inp: w(ld, "ffn_gate_inp", "w")?,
        exp_b: ld.vec(route, "bias")?,
        gate_exps: w(ld, "ffn_gate_exps", "bank")?,
        up_exps: w(ld, "ffn_up_exps", "bank")?,
        down_exps: w(ld, "ffn_down_exps", "bank")?,
        gate_sh: w(ld, "ffn_gate_shexp", "w")?,
        up_sh: w(ld, "ffn_up_shexp", "w")?,
        down_sh: w(ld, "ffn_down_shexp", "w")?,
    };
    let il = il_of(g, m);
    same_formats(ld, expert_weights!(mo))?;
    product_formats(ld, expert_weights!(mo))?;
    hy::add_gemv(ld, &[&mo.gate_inp, &mo.gate_sh, &mo.down_sh])?;
    let (glu2, glu, down) = (
        (mo.gate_exps.fmt()?, mo.gate_sh.fmt()?),
        (mo.gate_sh.fmt()?, mo.up_sh.fmt()?),
        (mo.down_exps.fmt()?, mo.down_sh.fmt()?),
    );
    let f = ld.fmts(hy::FLAVOR);
    if !f.glu2.contains(&glu2) {
        f.glu2.push(glu2);
    }
    if !f.glu.contains(&glu) {
        f.glu.push(glu);
    }
    if !f.down.contains(&down) {
        f.down.push(down);
    }
    let mc = ld.max_ctx();
    Ok(Prep(Box::new(hy::prepared(
        hp,
        k,
        a,
        MoeW { moe: mo },
        il,
        mc,
    ))))
}

fn frags_dense<'e>() -> [Frag<Cx<DenseW, ()>, HyEnc<'e>>; 1] {
    [Frag {
        id: "hy_dense",
        emit: hy_dense::emit,
    }]
}

fn frags_moe<'e>() -> [Frag<Cx<MoeW, ()>, HyEnc<'e>>; 1] {
    [Frag {
        id: "hy_moe_dec",
        emit: hy_moe_dec::emit,
    }]
}

fn emit_dense(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    hy::emit_with("hy_dense", p, e, |_, _| (), &frags_dense())
}

fn emit_moe(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    hy::emit_with("hy_moe", p, e, |_, _| (), &frags_moe())
}

pub(crate) static HY_DENSE: PK = PK {
    id: "hy_dense",
    decl: &decl(&P_DENSE, 10),
    guard: guard_dense,
    prepare: prep_dense,
    emit: emit_dense,
};
konyok_core::register!(KernelRegistry, HY_DENSE);

pub(crate) static HY_MOE: PK = PK {
    id: "hy_moe",
    decl: &decl(&P_MOE, 10),
    guard: guard_moe,
    prepare: prep_moe,
    emit: emit_moe,
};
konyok_core::register!(KernelRegistry, HY_MOE);
