// SPDX-License-Identifier: Apache-2.0

//! Task S-ds-3 (S, T-S): the ds hyper-connection kernels (`ds:metal/mod.rs` `forward_chunk`
//! at `4c1df10`):
//!
//! - `ds_hc_mix` (root `hc_mix`): a mix no `hc_post` feeds (layer 0's and an Engram layer's
//!   attention mix; in the fused / unfused modes also an FFN mix the tiler left alone);
//! - `ds_hc_pre` (root `rms_norm(hc_collapse)`): the attention, FFN and output pre-norms;
//! - `ds_hc_post` (root `hc_post`): a post no mix follows (the last layer, before an Engram
//!   layer): `hc_post_d` with `has_next = 0` in the dots mode;
//! - `ds_hc_post_d` (root `hc_mix(hc_post)`, the post exported, rank 1): the post and the next
//!   mix in one launch (`hc_post_d` / `hc_post_dn`), or both apart in the other modes.
//!
//! Fragments (H, T-M): F-ds-06 `ds_hc_mix_f` (mix), F-ds-07 `ds_hc_pre_f` (pre-norm), F-ds-08
//! `ds_hc_post_f` (post). One context type ([`HcCx`]) for all four kernels; the prologue
//! ([`prologue`]) gives the engine's loop-carried locals as pure functions of the layer, the
//! mode and the step.
//!
//! Buffers, as the moved lines read them: the stream entering the node is `c.a.x[0]` for an
//! attention-side node and `c.a.x[1]` (`x2`) for an FFN-side node (the other one is the
//! post's output); the attention mix value is `c.a.pa` (dots) or `c.a.amix`, the FFN mix of
//! layer `j` is `c.a.pf[j % 2]` (dots) or `c.a.fmix[j % 2]`; the unfused mode's raw dots are
//! `c.a.m` (`m_b`); the post's branch output is `c.a.att` (attention) or `c.a.ffo` (FFN); the
//! pre-norm's output is `c.a.cur`; `pcnt` is `c.a.cnt.at(16, 16)`. Weights: `c.l` is the
//! node's own layer ([`HcL`]: `hc_attn`, `hc_ffn` as `[fn, scale, base]`, `attn_norm`,
//! `ffn_norm`; `self.output_norm` → `c.l.output_norm`); `prev_l` → `c.st.prev_l`, the next
//! layer (`self.layers[il + 1]`, `nl`) → `c.st.next`.

use super::ds::{self, Act, Cx, DsEnc, Hp, Knobs, ds_kernels};
use super::shared_ds::mix_w;
use super::{ds_hc_mix_f, ds_hc_post_f, ds_hc_pre_f};
use crate::plan::cx::{B, PlanLoad};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, Prep, StepCx};
use konyok_ir::{Graph, Match, NodeId, Pat, SelectCx, ValId};
use std::sync::Arc;

/// `hc_mix(x)`.
pub const P_MIX: Pat = Pat::Op {
    brick: "hc_mix",
    args: &[Pat::Any("x")],
    bind: "mix",
    export: false,
};

/// `rms_norm(hc_collapse(x, m))`.
pub const P_PRE: Pat = Pat::Op {
    brick: "rms_norm",
    args: &[Pat::Op {
        brick: "hc_collapse",
        args: &[Pat::Any("x"), Pat::Any("m")],
        bind: "collapse",
        export: false,
    }],
    bind: "norm",
    export: false,
};

/// `hc_post(x, a, m)`.
pub const P_POST: Pat = Pat::Op {
    brick: "hc_post",
    args: &[Pat::Any("x"), Pat::Any("a"), Pat::Any("m")],
    bind: "post",
    export: false,
};

/// `hc_mix(hc_post(x, a, m))`, the post's stream exported.
pub const P_POST_D: Pat = Pat::Op {
    brick: "hc_mix",
    args: &[Pat::Op {
        brick: "hc_post",
        args: &[Pat::Any("x"), Pat::Any("a"), Pat::Any("m")],
        bind: "post",
        export: true,
    }],
    bind: "mix",
    export: false,
};

ds_kernels! {
    K_HC_MIX = "ds_hc_mix", P_MIX, 0;
    K_HC_PRE = "ds_hc_pre", P_PRE, 0;
    K_HC_POST = "ds_hc_post", P_POST, 0;
    K_HC_POST_D = "ds_hc_post_d", P_POST_D, 1;
}

/// Which side of a layer a node is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// The attention side (`hc_attn` mix, attention pre-norm, attention post).
    Attn,
    /// The FFN side.
    Ffn,
    /// The output pre-norm (top level).
    Out,
}

/// The kernel's parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct HcP {
    /// The kernel's id (which fragments run).
    pub kernel: &'static str,
    /// Layer of the post / pre-norm / mix (the output pre-norm: `n_layer`).
    pub il: usize,
    /// Side of the post (post kernels), pre-norm (`ds_hc_pre`) or mix (`ds_hc_mix`).
    pub side: Side,
    /// `ds_hc_post_d`: the mix's side (the FFN mix of the same layer after an attention post,
    /// the next layer's attention mix after an FFN post).
    pub mix_side: Option<Side>,
    /// `ds_hc_pre` of the attention of layer 0 (`hc_collapse` lane 0: the engine's mode 0).
    pub lane0: bool,
    pub n: usize,
    pub hc: usize,
    /// `fb(hp.eps)`, `fb(hp.hc_eps)`, `hp.sinkhorn_iters`.
    pub eps: u64,
    pub heps: u64,
    pub iters: u64,
}

/// One layer's hyper-connection weights (the engine's `LayerW` fields).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HcL {
    /// `[fn, scale, base]` (`ds:metal/mod.rs:565–566`).
    pub hc_attn: [B; 3],
    pub hc_ffn: [B; 3],
    pub attn_norm: B,
    pub ffn_norm: B,
    /// `Engine::output_norm` (the output pre-norm only).
    pub output_norm: B,
}

impl Default for HcL {
    fn default() -> HcL {
        let u = ds::unset;
        HcL {
            hc_attn: [u(), u(), u()],
            hc_ffn: [u(), u(), u()],
            attn_norm: u(),
            ffn_norm: u(),
            output_norm: u(),
        }
    }
}

/// The engine's loop-carried locals at this node ([`prologue`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HcSt {
    /// `forward_chunk`'s `dots`, `fuse` and `post_pre`.
    pub dots: bool,
    pub fuse: bool,
    pub post_pre: bool,
    /// `fprev`: the `fmix` / `pf` buffer of the previous layer's FFN mix.
    pub fprev: Option<usize>,
    /// `fi` (= `fi_next`): this layer's FFN mix buffer.
    pub fi: usize,
    /// The attention mix partial dots are in `pa` already (the previous FFN post computed them).
    pub pa_ready: bool,
    /// The attention / FFN pre-norm already ran inside `hc_post_dn`.
    pub attn_cur_ready: bool,
    pub ffn_cur_ready: bool,
    /// An FFN post: the next layer's attention mix follows it (`has_next`).
    pub has_next: bool,
    /// `prev_l`: the previous layer (its FFN mix weights), for an attention pre-norm of layer
    /// > 0 and the output pre-norm.
    pub prev_l: Option<HcL>,
    /// The next layer (`nl`): its `attn_norm` and `hc_attn[0]`, after an FFN post.
    pub next: Option<HcL>,
}

/// The context of the four kernels.
pub type HcCx = Cx<HcP, HcL, HcSt>;

/// The engine's loop-carried locals as pure functions of the layer, the side, the mode and the
/// step (`forward_chunk`: `fprev` = `Some((il - 1) % 2)` from layer 1 on, `fi` = `il % 2`,
/// `pa_ready` = the previous FFN post had a next layer, `attn_cur_ready` = it also ran the
/// pre-norm (`post_pre`), `has_next` = `il + 1 < n_layer` and no Engram at `il + 1`).
pub fn prologue(hp: &Hp, k: &Knobs, p: &HcP, st: &StepCx) -> HcSt {
    let il = p.il;
    let dots = k.dots(hp);
    let post_pre = k.post_pre(hp, st);
    let prev_has_next = il > 0 && il < hp.n_layer && hp.engram_index(il).is_none();
    let has_next = il + 1 < hp.n_layer && hp.engram_index(il + 1).is_none();
    HcSt {
        dots,
        fuse: k.fuse,
        post_pre,
        fprev: (il > 0).then(|| (il - 1) % 2),
        fi: if il >= hp.n_layer {
            (hp.n_layer.max(1) - 1) % 2
        } else {
            il % 2
        },
        pa_ready: dots && prev_has_next,
        attn_cur_ready: dots && post_pre && prev_has_next,
        ffn_cur_ready: dots && post_pre,
        has_next: p.side == Side::Ffn && has_next,
        prev_l: None,
        next: None,
    }
}

fn hc_mix_ok(g: &Graph, n: NodeId) -> bool {
    g.nodes
        .get(n as usize)
        .is_some_and(|x| x.op == "hc_mix" && ds::attr_s(x, "kind") == Some("sinkhorn"))
}

/// The writer of `v`, when it is a sinkhorn `hc_mix`.
fn mix_of(g: &Graph, v: ValId) -> Option<NodeId> {
    let w = g.vals.get(v as usize)?.src?;
    hc_mix_ok(g, w).then_some(w)
}

/// A post that a mix reads, and that mix, are `ds_hc_post_d`'s (rank 1): `ds_hc_post` and
/// `ds_hc_mix` step aside, so a kernel's matches alone are its matches in a tiling.
fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let g = cx.g;
    let mixed = |name: &str| ds::val(m, name).ok().and_then(|v| mix_of(g, v)).is_some();
    let post_fed = |n: NodeId| {
        g.nodes[n as usize]
            .ins
            .first()
            .and_then(|&v| g.vals.get(v as usize)?.src)
            .is_some_and(|w| g.nodes[w as usize].op == "hc_post")
    };
    let mix_reads = |n: NodeId| {
        let out = g.nodes[n as usize].outs.first().copied();
        g.nodes
            .iter()
            .enumerate()
            .any(|(i, r)| hc_mix_ok(g, i as NodeId) && out.is_some_and(|o| r.ins.contains(&o)))
    };
    match k.id {
        "ds_hc_mix" => hc_mix_ok(g, m.root) && !post_fed(m.root),
        "ds_hc_pre" => mixed("m"),
        "ds_hc_post" => mixed("m") && !mix_reads(m.root),
        "ds_hc_post_d" => hc_mix_ok(g, m.root) && mixed("m"),
        _ => false,
    }
}

/// Side and layer of a mix node (`hc_attn` / `hc_ffn` by name).
fn mix_side(g: &Graph, n: NodeId) -> Result<(Side, usize)> {
    let x = ds::node(g, n)?;
    let il = usize::try_from(ds::layer(x))
        .map_err(|_| Error::Format(format!("{}: hc_mix outside the layers", x.name)))?;
    match ds::short(x) {
        "hc_attn" => Ok((Side::Attn, il)),
        "hc_ffn" => Ok((Side::Ffn, il)),
        o => Err(Error::Format(format!("hc_mix {o}: not hc_attn / hc_ffn"))),
    }
}

/// The node of op `op` named `<short>` in layer `il`.
fn find_node(g: &Graph, op: &str, short: &str, il: usize) -> Option<NodeId> {
    g.nodes
        .iter()
        .position(|n| n.op == op && n.layer == Some(il as u32) && ds::short(n) == short)
        .map(|i| i as NodeId)
}

/// Task FIX-ds-pa-bind (S;  row FIX-ds-pa-bind): the `pa` binding of a
/// `ds_hc_post` (an FFN post no mix follows in the same launch) when the next layer `il + 1`
/// runs its attention mix apart (`ds_hc_mix`, an Engram layer): that mix's partial-dots value.
/// The original engine binds one `pa` buffer for both launches (`ds:metal/mod.rs` at `4c1df10`
/// `2053` `hc_post_d` slot 7, then `1661–1663` `hc_dots_p` slots 2 and 7), so the recording
/// (oracle b) has the post's slot 7 and the next `hc_dots_p`'s slot 2 on one buffer; with a
/// scratch here the emitted trace reads another buffer there ("launch N: read" in `pipeline`
/// `stretch_call`, `trace_ds_v` `vision_and_embd`). `has_next` is 0 for this post, so the
/// kernel writes nothing to it (`msl.rs:1492`: `if (!has_next) return;`).
/// Do: `let Some(w) = find_node(g, "hc_mix", "hc_attn", il + 1) else { return Ok(None) };`
/// then `Ok(Some(Act::val(ld, hp, ds::node(g, w)?.outs[0], 0, "pa")?))` (the binding
/// `mix_buf` gives that mix's own `pa`). `Ok(None)` (no next attention mix: the last layer)
/// keeps the scratch.
/// The last layer's post binds layer 0's mix: the engine's one `pa` buffer spans the token
/// boundary, and its next reader is the first mix of the next forward.
fn next_attn_pa(ld: &mut PlanLoad, hp: &Hp, g: &Graph, il: usize) -> Result<Option<B>> {
    let Some(w) =
        find_node(g, "hc_mix", "hc_attn", il + 1).or_else(|| find_node(g, "hc_mix", "hc_attn", 0))
    else {
        return Ok(None);
    };
    Ok(Some(Act::val(ld, hp, ds::node(g, w)?.outs[0], 0, "pa")?))
}

/// Puts the mix value `v` (written by node `w`) where the moved lines read it.
fn mix_buf(
    ld: &mut PlanLoad,
    hp: &Hp,
    k: &Knobs,
    a: &mut Act,
    g: &Graph,
    w: NodeId,
    v: ValId,
) -> Result<()> {
    let dots = k.dots(hp);
    match mix_side(g, w)? {
        (Side::Attn, _) => {
            if dots {
                a.pa = Act::val(ld, hp, v, 0, "pa")?;
            } else {
                a.amix = Act::val(ld, hp, v, 0, "amix")?;
            }
        }
        (_, j) => {
            if dots {
                a.pf[j % 2] = Act::val(ld, hp, v, 0, "pf")?;
            } else {
                a.fmix[j % 2] = Act::val(ld, hp, v, 0, "fmix")?;
            }
        }
    }
    Ok(())
}

/// Puts the value the mix node `mix` writes where the moved lines read it; outside the dots mode
/// also the scratch of its raw dots.
fn own_mix(
    load: &mut PlanLoad,
    hparams: &Hp,
    knobs: &Knobs,
    act: &mut Act,
    graph: &Graph,
    mix: NodeId,
) -> Result<()> {
    let value = ds::node(graph, mix)?.outs[0];
    mix_buf(load, hparams, knobs, act, graph, mix, value)?;
    if !knobs.dots(hparams) {
        act.m = Act::scratch(load, hparams, "m")?;
    }
    Ok(())
}

/// Fills the own layer's mix weights of mix node `w` (`hc_attn` or `hc_ffn` of `l`).
fn put_mix_w(ld: &mut PlanLoad, g: &Graph, l: &mut HcL, w: NodeId) -> Result<()> {
    let ws = mix_w(ld, w)?;
    match mix_side(g, w)?.0 {
        Side::Attn => l.hc_attn = ws,
        _ => l.hc_ffn = ws,
    }
    Ok(())
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let g = ld.g;
    let ld = ds::plan_load(ld)?;
    let hp = Hp::of(ld)?;
    let kn = Knobs::from_env();
    let mut a = Act::default();
    let mut l = HcL::default();
    let mut prev_l = None;
    let mut next = None;
    let (il, side, mix_s, lane0) = match k.id {
        "ds_hc_mix" => {
            let (side, il) = mix_side(g, m.root)?;
            put_mix_w(ld, g, &mut l, m.root)?;
            let x = ds::val(m, "x")?;
            a.x[usize::from(side != Side::Attn)] = Act::val(ld, &hp, x, 0, "x")?;
            own_mix(ld, &hp, &kn, &mut a, g, m.root)?;
            (il, side, None, false)
        }
        "ds_hc_pre" => {
            let norm = ds::node(g, m.root)?;
            let collapse = ds::node(g, ds::bound(m, "collapse")?)?;
            let lane0 = ds::attr_i(collapse, "lane") == Some(0);
            let side = match ds::short(norm) {
                "attn_norm" => Side::Attn,
                "ffn_norm" => Side::Ffn,
                "output_norm" => Side::Out,
                o => return Err(Error::Format(format!("ds_hc_pre: norm {o}"))),
            };
            let il = match side {
                Side::Out => hp.n_layer,
                _ => usize::try_from(ds::layer(norm))
                    .map_err(|_| Error::Format("ds_hc_pre: layer".into()))?,
            };
            let gw = ld.wt(m.root, "g")?.buf;
            match side {
                Side::Attn => l.attn_norm = gw,
                Side::Ffn => l.ffn_norm = gw,
                Side::Out => l.output_norm = gw,
            }
            let mv = ds::val(m, "m")?;
            let w = mix_of(g, mv).ok_or_else(|| Error::Format("ds_hc_pre: mix".into()))?;
            mix_buf(ld, &hp, &kn, &mut a, g, w, mv)?;
            let (ms, j) = mix_side(g, w)?;
            if ms == Side::Ffn && j != il {
                prev_l = Some(HcL {
                    hc_ffn: mix_w(ld, w)?,
                    ..HcL::default()
                });
            } else {
                put_mix_w(ld, g, &mut l, w)?;
            }
            let x = ds::val(m, "x")?;
            a.x[usize::from(side == Side::Ffn)] = Act::val(ld, &hp, x, 0, "x")?;
            a.cur = Act::val(ld, &hp, ds::node(g, m.root)?.outs[0], 0, "cur")?;
            if !kn.fuse {
                a.m = Act::scratch(ld, &hp, "m")?;
            }
            (il, side, None, lane0)
        }
        _ => {
            let post = ds::bound(m, "post")?;
            let post_node = ds::node(g, post)?;
            let il = usize::try_from(ds::layer(post_node))
                .map_err(|_| Error::Format("ds_hc_post: layer".into()))?;
            let side = match ds::short(post_node) {
                "hc_attn_post" => Side::Attn,
                "hc_ffn_post" => Side::Ffn,
                o => return Err(Error::Format(format!("ds_hc_post: post {o}"))),
            };
            let mv = ds::val(m, "m")?;
            let w = mix_of(g, mv).ok_or_else(|| Error::Format("ds_hc_post: mix".into()))?;
            put_mix_w(ld, g, &mut l, w)?;
            mix_buf(ld, &hp, &kn, &mut a, g, w, mv)?;
            let (xin, xout) = if side == Side::Attn { (0, 1) } else { (1, 0) };
            a.x[xin] = Act::val(ld, &hp, ds::val(m, "x")?, 0, "x")?;
            a.x[xout] = Act::val(ld, &hp, post_node.outs[0], 0, "x")?;
            let br = ds::val(m, "a")?;
            if side == Side::Attn {
                a.att = Act::val(ld, &hp, br, 0, "att")?;
            } else {
                a.ffo = Act::val(ld, &hp, br, 0, "ffo")?;
            }
            a.cnt = Act::scratch(ld, &hp, "cnt")?;
            let mut ms = None;
            if k.id == "ds_hc_post_d" {
                let (s2, j) = mix_side(g, m.root)?;
                ms = Some(s2);
                own_mix(ld, &hp, &kn, &mut a, g, m.root)?;
                if s2 == Side::Attn {
                    let mut nl = HcL {
                        hc_attn: mix_w(ld, m.root)?,
                        ..HcL::default()
                    };
                    if let Some(nn) = find_node(g, "rms_norm", "attn_norm", j) {
                        nl.attn_norm = ld.wt(nn, "g")?.buf;
                    }
                    next = Some(nl);
                } else {
                    l.hc_ffn = mix_w(ld, m.root)?;
                }
            }
            if kn.dots(&hp) && kn.post_pre {
                if side == Side::Attn
                    && let Some(nn) = find_node(g, "rms_norm", "ffn_norm", il)
                {
                    l.ffn_norm = ld.wt(nn, "g")?.buf;
                    a.cur = Act::val(ld, &hp, ds::node(g, nn)?.outs[0], 0, "cur")?;
                } else if let Some(nn) = find_node(g, "rms_norm", "attn_norm", il + 1) {
                    a.cur = Act::val(ld, &hp, ds::node(g, nn)?.outs[0], 0, "cur")?;
                }
            }
            if k.id == "ds_hc_post" && kn.dots(&hp) {
                a.pa = match next_attn_pa(ld, &hp, g, il) {
                    Ok(Some(b)) => b,
                    _ => Act::scratch(ld, &hp, "pa")?,
                };
            }
            (il, side, ms, false)
        }
    };
    let p = HcP {
        kernel: k.id,
        il,
        side,
        mix_side: mix_s,
        lane0,
        n: hp.n_embd,
        hc: hp.hc,
        eps: ds::fb(hp.eps),
        heps: ds::fb(hp.hc_eps),
        iters: hp.sinkhorn_iters as u64,
    };
    let c: HcCx = Cx {
        hp: Arc::new(hp),
        p,
        l,
        a,
        k: kn,
        st: HcSt {
            prev_l,
            next,
            ..HcSt::default()
        },
    };
    Ok(Prep(Box::new(c)))
}

type FragFn = fn(&mut HcCx, &mut DsEnc<'_>) -> Result<()>;

/// The fragments of each kernel, in the engine's order.
fn frags(kernel: &str) -> &'static [(&'static str, FragFn)] {
    const MIX: (&str, FragFn) = ("F-ds-06", ds_hc_mix_f::emit);
    const PRE: (&str, FragFn) = ("F-ds-07", ds_hc_pre_f::emit);
    const POST: (&str, FragFn) = ("F-ds-08", ds_hc_post_f::emit);
    match kernel {
        "ds_hc_mix" => &[MIX],
        "ds_hc_pre" => &[PRE],
        "ds_hc_post" => &[POST],
        _ => &[POST, MIX],
    }
}

fn emit(k: &K, _m: &Match, p: &Prep, e: &mut DsEnc<'_>) -> Result<()> {
    let mut c: HcCx = ds::prep_of(p)?;
    let st = prologue(&c.hp, &c.k, &c.p, e.step());
    c.st = HcSt {
        prev_l: c.st.prev_l.take(),
        next: c.st.next.take(),
        ..st
    };
    ds::run_frags(&mut c, e, frags(k.id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_ir::{CallClass, SeqBucket, TBucket};

    fn hp4() -> Hp {
        Hp {
            n_layer: 4,
            n_embd: 5120,
            engram_layers: vec![1],
            ..Hp::default()
        }
    }

    fn knobs(post_pre: bool) -> Knobs {
        Knobs {
            fuse: true,
            dots_env: true,
            post_pre,
            ..Knobs::from_env()
        }
    }

    fn step(nt: usize) -> StepCx {
        StepCx {
            class: CallClass {
                t: if nt == 1 { TBucket::One } else { TBucket::Many },
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            nt,
            p0: 0,
            max_t: 640,
            max_ctx: 2048,
            want: Default::default(),
            sampling: Default::default(),
            drafts: false,
            fast: false,
            pipe: None,
            prefix: "",
        }
    }

    fn p(il: usize, side: Side) -> HcP {
        HcP {
            kernel: "ds_hc_post",
            il,
            side,
            mix_side: None,
            lane0: false,
            n: 5120,
            hc: 4,
            eps: 0,
            heps: 0,
            iters: 20,
        }
    }

    /// The loop-carried locals of `forward_chunk` per layer of a 4-layer model with Engram at
    /// layer 1 (`ds-t4`): (fprev, fi, pa_ready, has_next of the FFN post).
    #[test]
    fn prologue_table() {
        let (hp, k) = (hp4(), knobs(false));
        let want = [
            (None, 0, false, false),
            (Some(0), 1, false, true),
            (Some(1), 0, true, true),
            (Some(0), 1, true, false),
        ];
        for (il, w) in want.iter().enumerate() {
            let s = prologue(&hp, &k, &p(il, Side::Ffn), &step(1));
            assert_eq!((s.fprev, s.fi, s.pa_ready, s.has_next), *w, "layer {il}");
            assert!(s.dots && !s.post_pre && !s.attn_cur_ready && !s.ffn_cur_ready);
        }
        assert_eq!(prologue(&hp, &k, &p(4, Side::Out), &step(1)).fi, 1);
        assert!(!prologue(&hp, &k, &p(2, Side::Attn), &step(1)).has_next);
    }

    /// `post_pre`: one row and the knob; the pre-norms already ran where `hc_post_dn` did.
    #[test]
    fn prologue_post_pre() {
        let (hp, k) = (hp4(), knobs(true));
        let s = prologue(&hp, &k, &p(2, Side::Attn), &step(1));
        assert!(s.post_pre && s.attn_cur_ready && s.ffn_cur_ready);
        assert!(!prologue(&hp, &k, &p(1, Side::Attn), &step(1)).attn_cur_ready);
        let s = prologue(&hp, &k, &p(2, Side::Attn), &step(550));
        assert!(!s.post_pre && !s.attn_cur_ready && !s.ffn_cur_ready);
        let small = Hp {
            n_embd: 256,
            ..hp4()
        };
        let s = prologue(&small, &k, &p(2, Side::Attn), &step(1));
        assert!(!s.dots && !s.pa_ready && !s.post_pre);
    }
}
