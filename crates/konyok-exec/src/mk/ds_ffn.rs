// SPDX-License-Identifier: Apache-2.0

//! Task S-ds-5 (S, T-S): the ds FFN kernels (`ds:metal/mod.rs` `forward_chunk` at `4c1df10`,
//! lines `1949–2035`):
//!
//! - `ds_router` (root `route(linear)`): the router logits and the top-k route (the fused
//!   `router_route`, the `gemv_f32ks_router` + `route`, or a GEMM + `route`);
//! - `ds_moe` (root `add(combine(linear_id(glu(..))), linear(glu(..)))`): the routed experts and
//!   the shared expert (`glu2` + `down` with the optional multi-token shared expert, or the
//!   prefill path `moe_prefill`).
//!
//! Fragments (H, T-M): F-ds-15 `ds_router_f` (`1949–1980`), F-ds-16 `ds_moe_dec` (`1981–2035`).
//! The prologue ([`prologue`]) gives `rr` (`1949`), `par` (`1969`) and `sh_t` (`1986`) as pure
//! functions of the layer's formats, the knobs and the step.
//!
//! Substitution table (`mk/ds.rs`) plus, for these kernels: `il` → `c.p.il`, `n` →
//! `c.st.n`, `fuse` → `c.st.fuse`, `rr` / `par` / `sh_t` → `c.st.rr` / `c.st.par` /
//! `c.st.sh_t`, `nt` → `e.step().nt`, the buffers the head of `forward_chunk` clones from
//! `self.act` (`cur`, `lg`, `ids`, `wts`, `mid`, `smid`, `ffo`) and `self.act.cnt` →
//! `c.a.<field>` (`ids`, `wts`: the route's selection, parts 0 and 1), `msl::NSG` →
//! `crate::metal::fmt::NSG`, the pipeline `p_route` → `let p_route = e.pso("ds_route")?;`.
//! The router's weights are `c.l.gate_inp`, `c.l.exp_b`; the experts' `c.l.gate_exps`, ..,
//! `c.l.down_sh` (the engine's `LayerW` names).

use super::ds::{self, Act, Cx, DsEnc, FfnW, Hp, Knobs, ds_kernels};
use super::ds_attn::Frag;
use super::seam::op;
use super::shared_ds::{expert_weights, out0};
use super::shared_matmul::{expert_weights, product_formats};
use super::{ds_moe_dec, ds_router_f};
use crate::metal::fmt::Fmt;
use crate::plan::cx::{PlanLoad, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, Prep};
use konyok_ir::{Match, Pat, SelectCx};
use std::sync::Arc;

const P_IN: Pat = Pat::Any("p");
const S: Pat = Pat::Any("s");

/// `route(linear(p), ..)` (the media ids input of the DeepSeek route is not bound).
pub const P_ROUTER: Pat = op(
    "route",
    &[op("linear", &[P_IN], "ffn_gate_inp"), Pat::Rest],
    "route",
);

/// `add(combine(down_exps(glu(gate_exps(p, s), up_exps(p, s)), s), s),
/// down_shexp(glu(gate_shexp(p), up_shexp(p))))`.
pub const P_MOE: Pat = op(
    "add",
    &[
        op(
            "combine",
            &[
                op(
                    "linear_id",
                    &[
                        op(
                            "glu",
                            &[
                                op("linear_id", &[P_IN, S], "ffn_gate_exps"),
                                op("linear_id", &[P_IN, S], "ffn_up_exps"),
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
        ),
        op(
            "linear",
            &[op(
                "glu",
                &[
                    op("linear", &[P_IN], "ffn_gate_shexp"),
                    op("linear", &[P_IN], "ffn_up_shexp"),
                ],
                "glu_shexp",
            )],
            "ffn_down_shexp",
        ),
    ],
    "add_shexp",
);

ds_kernels! {
    K_ROUTER = "ds_router", P_ROUTER, 10;
    K_MOE = "ds_moe", P_MOE, 10;
}

/// The layer's parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct FfnP {
    pub il: usize,
}

/// The layer's FFN weights: [`ds::FfnW`] (the engine's `LayerW` names; the router's in
/// `ds_router`, the experts' in `ds_moe`, the others unset), so the experts' fragment calls
/// `ds_moe_pre::moe_prefill` and `ds_glu1::glu` on its context as it stands.
pub fn ffn_unset() -> FfnW {
    let w = super::ds_attn::wt_unset;
    FfnW {
        gate_inp: w(),
        exp_b: ds::unset(),
        ffn_norm: ds::unset(),
        gate_exps: w(),
        up_exps: w(),
        down_exps: w(),
        gate_sh: w(),
        up_sh: w(),
        down_sh: w(),
    }
}

/// The engine's locals at this layer ([`prologue`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FfnSt {
    pub n: usize,
    pub fuse: bool,
    /// Router GEMV and route in one launch (`1949`).
    pub rr: bool,
    /// The 128-thread route (`1969`).
    pub par: bool,
    /// The shared expert as multi-token launches (`1986`).
    pub sh_t: bool,
}

pub type FfnCx = Cx<FfnP, FfnW, FfnSt>;

fn q8(f: Option<Fmt>) -> bool {
    f == Some(Fmt::Kq(konyok_quant::cube::kq::KqFmt::Q8_0))
}

/// `rr`, `par` and `sh_t` of a step of `nt` rows.
pub fn prologue(hp: &Hp, k: &Knobs, l: &FfnW, nt: usize) -> FfnSt {
    let small = hp.n_expert <= 384 && hp.n_used <= 32;
    let f32_router = l.gate_inp.ty == 0 && l.gate_inp.rows > 0;
    let sh_fmt = l.gate_sh.fmt;
    let same = |w: &Wt| w.fmt == sh_fmt;
    FfnSt {
        n: hp.n_embd,
        fuse: k.fuse,
        rr: k.fuse && nt == 1 && f32_router && small && k.router_route,
        par: small && k.route_par,
        sh_t: k.fuse && nt > 1 && k.gemvt && q8(sh_fmt) && same(&l.up_sh) && same(&l.down_sh),
    }
}

fn guard(_k: &K, _m: &Match, cx: &SelectCx<'_>) -> bool {
    super::dsp::flavor(cx.g) == super::dsp::Flavor::Ds
}

fn layer_of(m: &Match, g: &konyok_ir::Graph) -> Result<usize> {
    usize::try_from(ds::layer(ds::node(g, m.root)?))
        .map_err(|_| Error::Format("ds_ffn: a node outside the layers".into()))
}

/// Adds the expert pairs of the layer to the ds library (`ds:metal/mod.rs:607–622`).
fn need_pairs(ld: &mut PlanLoad, l: &FfnW) -> Result<()> {
    let f = |w: &Wt| -> Result<Fmt> { w.fmt() };
    let (gate, up, down, gate_shared, up_shared, down_shared) = (
        f(&l.gate_exps)?,
        f(&l.up_exps)?,
        f(&l.down_exps)?,
        f(&l.gate_sh)?,
        f(&l.up_sh)?,
        f(&l.down_sh)?,
    );
    let lib = ld.fmts("ds");
    for p in [(gate, up), (gate_shared, up_shared)] {
        if !lib.glu.contains(&p) {
            lib.glu.push(p);
        }
    }
    if !lib.glu2.contains(&(gate, gate_shared)) {
        lib.glu2.push((gate, gate_shared));
    }
    if !lib.down.contains(&(down, down_shared)) {
        lib.down.push((down, down_shared));
    }
    Ok(())
}

fn prepare(k: &K, m: &Match, lc: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lc.g;
    let ld = ds::plan_load(lc)?;
    let hp = Arc::new(Hp::of(ld)?);
    let kn = Knobs::from_env();
    let il = layer_of(m, g)?;
    let mut a = Act::default();
    a.io(ld);
    let mut l = ffn_unset();
    a.cur = Act::val(ld, &hp, ds::val(m, "p")?, 0, "cur")?;
    a.xa = Act::scratch(ld, &hp, "xa")?;
    if k.id == "ds_router" {
        let gi = ds::bound(m, "ffn_gate_inp")?;
        let w = ds::wt(ld, gi, "w")?;
        super::ds_attn::need_gemv(ld, &w);
        l.gate_inp = w;
        l.exp_b = ds::vecw(ld, m.root, "bias")?;
        a.lg = Act::val(ld, &hp, out0(g, gi)?, 0, "lg")?;
        let s = out0(g, m.root)?;
        a.ids = Act::val(ld, &hp, s, 0, "ids")?;
        a.wts = Act::val(ld, &hp, s, 1, "wts")?;
        a.cnt = Act::scratch(ld, &hp, "cnt")?;
    } else {
        let s = ds::val(m, "s")?;
        a.ids = Act::val(ld, &hp, s, 0, "ids")?;
        a.wts = Act::val(ld, &hp, s, 1, "wts")?;
        [
            l.gate_exps,
            l.up_exps,
            l.down_exps,
            l.gate_sh,
            l.up_sh,
            l.down_sh,
        ] = expert_weights(ld, m)?;
        product_formats(ld, expert_weights!(l))?;
        need_pairs(ld, &l)?;
        a.mid = Act::val(ld, &hp, out0(g, ds::bound(m, "glu_exp")?)?, 0, "mid")?;
        a.smid = Act::val(ld, &hp, out0(g, ds::bound(m, "glu_shexp")?)?, 0, "smid")?;
        a.ffo = Act::val(ld, &hp, out0(g, m.root)?, 0, "ffo")?;
        a.xg = Act::scratch(ld, &hp, "xg")?;
        a.g_out = Act::scratch(ld, &hp, "g_out")?;
        a.u_out = Act::scratch(ld, &hp, "u_out")?;
        a.act_h = Act::scratch(ld, &hp, "act_h")?;
        a.yg = Act::scratch(ld, &hp, "yg")?;
        a.xrows = Act::scratch(ld, &hp, "xrows")?;
        a.inv = Act::scratch(ld, &hp, "inv")?;
        a.tab = Act::scratch(ld, &hp, "tab")?;
        a.sh_g = Act::scratch(ld, &hp, "sh_g")?;
        a.sh_u = Act::scratch(ld, &hp, "sh_u")?;
        a.sh_out = Act::scratch(ld, &hp, "sh_out")?;
    }
    let c: FfnCx = Cx {
        hp,
        p: FfnP { il },
        l,
        a,
        k: kn,
        st: FfnSt::default(),
    };
    Ok(Prep(Box::new(c)))
}

/// The fragments of `ds_router`.
pub const FRAGS_ROUTER: &[Frag<FfnCx>] = &[("F-ds-15", ds_router_f::emit)];

/// The fragments of `ds_moe`.
pub const FRAGS_MOE: &[Frag<FfnCx>] = &[("F-ds-16", ds_moe_dec::emit)];

fn emit(k: &K, _m: &Match, p: &Prep, e: &mut DsEnc<'_>) -> Result<()> {
    let mut c = ds::prep_of::<FfnCx>(p)?;
    c.st = prologue(&c.hp, &c.k, &c.l, e.step().nt);
    let frags = if k.id == "ds_router" {
        FRAGS_ROUTER
    } else {
        FRAGS_MOE
    };
    ds::run_frags(&mut c, e, frags)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::cx::B;
    use konyok_ir::kernel::{BufId, BufRef};

    fn wt(ty: u32) -> Wt {
        Wt {
            buf: B(BufRef {
                id: BufId::W(0),
                off: 0,
                len: 0,
            }),
            fmt: Fmt::of_ggml(ty),
            ty,
            k: 0,
            rows: 1,
            n_expert: 1,
            rb: 0,
        }
    }

    /// (router type, shared type, nt) → (rr, par, sh_t)
    #[test]
    fn prologue_table() {
        let hp = Hp {
            n_embd: 4096,
            n_expert: 256,
            n_used: 6,
            ..Hp::default()
        };
        let mut k = Knobs::from_env();
        (k.fuse, k.router_route, k.route_par, k.gemvt) = (true, true, true, true);
        let (f32_, q8_0, q4k) = (0, 8, 12);
        let rows = [
            ((f32_, q8_0, 1), (true, true, false)),
            ((f32_, q8_0, 4), (false, true, true)),
            ((q8_0, q8_0, 1), (false, true, false)),
            ((f32_, q4k, 4), (false, true, false)),
            ((f32_, q8_0, 600), (false, true, true)),
        ];
        for ((rt, st, nt), want) in rows {
            let l = FfnW {
                gate_inp: wt(rt),
                gate_sh: wt(st),
                up_sh: wt(st),
                down_sh: wt(st),
                ..ffn_unset()
            };
            let s = prologue(&hp, &k, &l, nt);
            assert_eq!((s.rr, s.par, s.sh_t), want, "{rt} {st} {nt}");
        }
        k.fuse = false;
        let l = FfnW {
            gate_inp: wt(f32_),
            ..ffn_unset()
        };
        assert!(!prologue(&hp, &k, &l, 1).rr);
    }
}
