// SPDX-License-Identifier: Apache-2.0

//! Task S-ds-7 (S, T-S): flavor `dsp`, the DSpark block drafter over the `dflash` graph
//! (`ds:metal/dspark.rs` at `4c1df10`: the drafter's weights `40–72` and its load `174–315` are
//! [`prepare`]; the draft `366–545` and the target-side features `323–360` are the fragments).
//! Also [`flavor`]: which ds-family graph a kernel sees (the ds kernels step aside on a
//! `dflash` graph, the dsp kernels on any other).
//!
//! Kernels (rank 20: above the ds hyper-connection kernels, whose patterns also match here):
//!
//! - `dsp_feat` (root `rms_norm(linear(port))`, `enc_norm(fc(feats))`): the target features
//!   (`dsp_capture`, `dsp_inject`); it runs only when the target call sets register
//!   [`REG_FEAT`] word 0 (the draft call itself encodes nothing here);
//! - `dsp_kv` (root `kv_append`): a stage's key paths (`wkv_main` of the features, `wkv` of the
//!   block); nothing to emit: `dsp_inject` and `dsp_qa_kv` write the caches;
//! - `dsp_mix` (root `hc_mix(Opt(embed))`, the stage's `hc_attn`): nothing to emit, see
//!   [`P_MIX`];
//! - `dsp_hc` (root `rms_norm(hc_collapse(x, m))`, the stage's `attn_norm`): stage 0 with the
//!   block's embedding, the attention mix (`dsp_hc_dots_p` unless the previous stage computed
//!   it) and the attention pre-norm;
//! - `dsp_attn` (root = the attention block's `wo_b`): q / kv, `dsp_qa_kv`, `dsp_attn`, `wo`;
//! - `dsp_ffn` (root = the stage's `hc_ffn_post`): the attention post (`dsp_hc_post_d`), the FFN
//!   pre-norm, router, route, experts and the FFN post with the next stage's mix;
//! - `dsp_head` (root `markov_head(output(output_norm(hc_collapse)))`): collapse, `output_norm`,
//!   the target's head, the Markov chain and the confidences; `dsp_conf` (root
//!   `act(linear(concat))`, the confidence head) emits nothing: `dsp_head` encodes it per slot.
//!
//! Fragments (H, T-M): F-ds-19 `dsp_feat` (`323–360`), F-ds-20 `dsp_hc` (`366–428`: the draft's
//! head locals are this prologue, the block writes `386–388` are the draft call's io (the
//! driver writes `[last, mask × (b - 1)]` into `Io::Tokens` and `last` into `Io::Drafts[0]`), the
//! embedding is stage 0's), F-ds-21 `dsp_attn` (`429–455`), F-ds-22 `dsp_ffn` (`456–494`),
//! F-ds-23 `dsp_head` (`495–545`; the host reads after `enc.finish()` are the driver's).
//!
//! Substitution table (`mk/ds.rs`) plus, for the dsp kernels: `d.<field>` / the draft's locals
//! of `d` → `c.p.<field>` (`fc`, `enc_norm`, `out_norm`, `w1`, `w2`, `conf` as `c.l.<field>`;
//! `n_used`, `n_expert`, `w_scale`, `w_norm`, `n_swa`, `rank`, `clamp`, `clamp_sh`,
//! `target_layers`, `mask_id` as `c.p.<field>`; `kcs[il]` → `c.p.kc`, the scratch `w1f`,
//! `bias`, `confv`, `raw`, `feat`, `dmain`, `dmain_n` → `c.p.<field>`), `toks_b` →
//! `c.a.toks`, `ids` (the drafts) → `c.a.sdr`, `idsb` → `c.a.ids`, `layers[il]` / `l` →
//! `c.l`, `layers[il - 1]` (`pl`) → `c.l.prev_ffn` (its `hc_ffn`), `layers[il + 1].hc_attn[0]`
//! → `c.l.next_attn0`, `self.output` → `c.l.output`, `self.tok_embd` → `c.l.tok_embd`, the
//! loop-carried `pa_ready`, `fprev`, `fi`, `has_next` → `c.st.<name>`, `il` → `c.p.il`,
//! `n_dl` → `c.p.n_dl`, `b` → `e.step().nt`, `p0` → `e.step().p0`, `x` / `x2` →
//! `c.a.x[0]` / `c.a.x[1]` except the FFN post's outputs (line 491: `&x` after `&ffo` →
//! `c.p.x_out`, the last `&pa` → `c.p.pa_next`), `ls` → `c.l.kvs`, `rw` → `c.p.rw`, the pipelines `p_*` → a `let p_x = e.pso("<entry>")?;` at the
//! top of the fragment (the entries of `396–408`).

use super::ds::{self, Act, Cx, DsEnc, Hp, Knobs, ds_kernels};
use super::ds_attn::{Frag, need_gemv, wt_unset};
use super::seam::{op, opx};
use super::shared_ds::{
    AttnNodes, expert_weights, mix_w, out0, required, required_count, required_number,
    shape_hparams,
};
use super::{dsp_attn, dsp_feat, dsp_ffn, dsp_hc, dsp_head};
use crate::metal::fmt::Fmt;
use crate::plan::cx::{B, PlanLoad, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, Prep};
use konyok_ir::{Graph, Match, NodeId, Pat, SelectCx};
use konyok_mdf::resolved::Val;
use std::sync::Arc;

/// Which ds-family graph: DeepSeek V4.1 (`deepseek41`), its DSpark drafter (`dflash`), or
/// neither (no sinkhorn hyper-connections).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    Ds,
    Dsp,
    Other,
}

/// The flavor of `g`: sinkhorn mixes make it ds, a Markov head on top a drafter.
pub fn flavor(g: &Graph) -> Flavor {
    let sink = g
        .nodes
        .iter()
        .any(|n| n.op == "hc_mix" && ds::attr_s(n, "kind") == Some("sinkhorn"));
    if !sink {
        Flavor::Other
    } else if g.nodes.iter().any(|n| n.op == "markov_head") {
        Flavor::Dsp
    } else {
        Flavor::Ds
    }
}

/// Per-call register: word 0 set = the target call captures and injects DSpark features.
pub const REG_FEAT: &str = "dsp_feat";

/// `enc_norm(fc(feats))`.
pub const P_FEAT: Pat = op(
    "rms_norm",
    &[op("linear", &[op("port", &[], "taps")], "fc")],
    "enc_norm",
);

/// The stage's attention mix (and stage 0's block embedding, exported: the pre-collapse and the
/// attention post read it). Its own step, encoding nothing: the pre-collapse of stage 0 and the
/// attention post and FFN pre-collapse of every stage read the mix, while from stage 1 on the
/// pre-collapse mixes with the previous stage's FFN mix (`dsp_ffn`'s), so no larger tile
/// around the mix stays acyclic. `dsp_hc` encodes the embedding and the mix.
pub const P_MIX: Pat = op(
    "hc_mix",
    &[Pat::Opt(&opx("embed", &[Pat::Any("tokens")], "tok_embd"))],
    "hc_attn",
);

/// The stage's attention pre-collapse and pre-norm.
pub const P_HC: Pat = op(
    "rms_norm",
    &[op(
        "hc_collapse",
        &[Pat::Any("x"), Pat::Any("m")],
        "hc_attn_pre",
    )],
    "attn_norm",
);

const GN: Pat = Pat::Any("gn");
const S: Pat = Pat::Any("s");

/// The stage's routed and shared experts over the FFN pre-norm.
const MOE: Pat = op(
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
                                op(
                                    "linear_id",
                                    &[
                                        op(
                                            "rms_norm",
                                            &[op(
                                                "hc_collapse",
                                                &[Pat::Any("xm"), Pat::Any("ma")],
                                                "hc_ffn_pre",
                                            )],
                                            "ffn_norm",
                                        ),
                                        op(
                                            "route",
                                            &[op("linear", &[GN], "ffn_gate_inp"), Pat::Rest],
                                            "route",
                                        ),
                                    ],
                                    "ffn_gate_exps",
                                ),
                                op("linear_id", &[GN, S], "ffn_up_exps"),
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
                    op("linear", &[GN], "ffn_gate_shexp"),
                    op("linear", &[GN], "ffn_up_shexp"),
                ],
                "glu_shexp",
            )],
            "ffn_down_shexp",
        ),
    ],
    "add_shexp",
);

/// `hc_ffn_post(hc_attn_post(x, a, am), moe, hc_ffn(xm))` (`am`: the stage's attention mix,
/// `dsp_hc`'s).
pub const P_FFN: Pat = op(
    "hc_post",
    &[
        op(
            "hc_post",
            &[Pat::Any("x"), Pat::Any("a"), Pat::Any("am")],
            "hc_attn_post",
        ),
        MOE,
        opx("hc_mix", &[Pat::Any("xm")], "hc_ffn"),
    ],
    "hc_ffn_post",
);

/// `markov_head(output(output_norm(hc_out(x, mf))), tokens)`.
pub const P_HEAD: Pat = op(
    "markov_head",
    &[
        op(
            "linear",
            &[op(
                "rms_norm",
                &[opx(
                    "hc_collapse",
                    &[Pat::Any("x"), Pat::Any("mf")],
                    "hc_out",
                )],
                "output_norm",
            )],
            "output",
        ),
        Pat::Any("tokens"),
    ],
    "markov",
);

/// The confidence head `sigmoid(conf_proj(concat(xc, feat)))`.
pub const P_CONF: Pat = op(
    "act",
    &[op(
        "linear",
        &[op("concat", &[Pat::Any("xc"), Pat::Any("feat")], "conf_in")],
        "conf_proj",
    )],
    "conf_act",
);

ds_kernels! {
    K_FEAT = "dsp_feat", P_FEAT, 20;
    K_KV = "dsp_kv", super::ds_attn::P_KV, 20;
    K_MIX = "dsp_mix", P_MIX, 20;
    K_HC = "dsp_hc", P_HC, 20;
    K_ATTN = "dsp_attn", super::ds_attn::P_ATTN_WIN, 20;
    K_FFN = "dsp_ffn", P_FFN, 20;
    K_HEAD = "dsp_head", P_HEAD, 20;
    K_CONF = "dsp_conf", P_CONF, 20;
}

/// The drafter's parameters (`DsparkW`'s plain fields) and buffers, and the stage's.
#[derive(Debug, Clone, PartialEq)]
pub struct DspP {
    /// The stage (`il`), the stage count (`n_dl`); the head: `n_dl`.
    pub il: usize,
    pub n_dl: usize,
    pub block_size: usize,
    pub mask_id: i32,
    pub target_layers: Vec<usize>,
    pub n_used: usize,
    pub n_expert: usize,
    pub w_scale: f32,
    pub w_norm: bool,
    pub clamp: Vec<f32>,
    pub clamp_sh: Vec<f32>,
    pub n_swa: usize,
    pub rank: usize,
    /// `rope_words(&d.rope)`.
    pub rw: [u64; 7],
    /// The stage's key cache (`d.kc[il]`).
    pub kc: B,
    /// The FFN post's outputs: the stream (the next stage's `x`) and the next stage's attention
    /// mix (`pa` after the FFN; this stage's own is `c.a.pa`).
    pub x_out: B,
    pub pa_next: B,
    pub w1f: B,
    pub bias: B,
    pub confv: B,
    pub raw: B,
    pub feat: B,
    pub dmain: B,
    pub dmain_n: B,
}

/// The stage's weights (`LayerW`) and the drafter's own (`DsparkW`); unset where the kernel
/// reads none.
#[derive(Debug, Clone, PartialEq)]
pub struct DspL {
    pub attn_norm: B,
    pub sinks: B,
    pub wq_a: Wt,
    pub q_a_norm: B,
    pub wq_b: Wt,
    pub wkv: Wt,
    pub kv_norm: B,
    pub wo_a: Wt,
    pub wo_b: Wt,
    /// `[fn, scale, base]`.
    pub hc_attn: [B; 3],
    pub hc_ffn: [B; 3],
    pub gate_inp: Wt,
    pub exp_b: B,
    pub ffn_norm: B,
    pub gate_exps: Wt,
    pub up_exps: Wt,
    pub down_exps: Wt,
    pub gate_sh: Wt,
    pub up_sh: Wt,
    pub down_sh: Wt,
    /// The previous stage's `hc_ffn` (`pl`), the next stage's `hc_attn[0]` (`fnn`).
    pub prev_ffn: [B; 3],
    pub next_attn0: B,
    pub fc: Wt,
    pub enc_norm: B,
    pub out_norm: B,
    pub w1: B,
    pub w2: Wt,
    pub conf: Option<B>,
    /// Every stage's `(wkv, kv_norm, kc)` (`dsp_inject`'s `ls`).
    pub kvs: Vec<(Wt, B, B)>,
    /// The target's embedding table and output head (source `host`).
    pub tok_embd: Wt,
    pub output: Wt,
}

impl Default for DspL {
    fn default() -> DspL {
        let (u, w) = (ds::unset, wt_unset);
        DspL {
            attn_norm: u(),
            sinks: u(),
            wq_a: w(),
            q_a_norm: u(),
            wq_b: w(),
            wkv: w(),
            kv_norm: u(),
            wo_a: w(),
            wo_b: w(),
            hc_attn: [u(), u(), u()],
            hc_ffn: [u(), u(), u()],
            gate_inp: w(),
            exp_b: u(),
            ffn_norm: u(),
            gate_exps: w(),
            up_exps: w(),
            down_exps: w(),
            gate_sh: w(),
            up_sh: w(),
            down_sh: w(),
            prev_ffn: [u(), u(), u()],
            next_attn0: u(),
            fc: w(),
            enc_norm: u(),
            out_norm: u(),
            w1: u(),
            w2: w(),
            conf: None,
            kvs: Vec::new(),
            tok_embd: w(),
            output: w(),
        }
    }
}

/// The draft's loop-carried locals at a stage ([`prologue`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DspSt {
    pub n: usize,
    pub hc: usize,
    pub hd: usize,
    pub nh: usize,
    pub nv: usize,
    /// `fb(hp.eps)`, `fb(hp.hc_eps)`, `hp.sinkhorn_iters`.
    pub eps: u64,
    pub heps: u64,
    pub iters: u64,
    /// The previous stage's FFN mix buffer (`fprev`), this stage's (`fi`).
    pub fprev: Option<usize>,
    pub fi: usize,
    /// The attention mix's partial dots are in `pa` (the previous FFN post computed them).
    pub pa_ready: bool,
    /// A stage follows this one (the FFN post computes its mix).
    pub has_next: bool,
    /// `self.gemvt`.
    pub gemvt: bool,
    /// The target call captures and injects features ([`REG_FEAT`]).
    pub feat_on: bool,
}

pub type DspCx = Cx<DspP, DspL, DspSt>;

/// The draft's loop-carried locals at stage `il` of `n_dl` (`dspark_draft`: `fprev` =
/// `Some((il - 1) % 2)` from stage 1 on, `fi` = `il % 2`, `pa_ready` = a stage before this one,
/// `has_next` = a stage after it).
pub fn prologue(hp: &Hp, k: &Knobs, il: usize, n_dl: usize, feat_on: bool) -> DspSt {
    DspSt {
        n: hp.n_embd,
        hc: hp.hc,
        hd: hp.head_dim,
        nh: hp.n_head,
        nv: hp.n_vocab,
        eps: ds::fb(hp.eps),
        heps: ds::fb(hp.hc_eps),
        iters: hp.sinkhorn_iters as u64,
        fprev: (il > 0).then(|| (il - 1) % 2),
        fi: if il >= n_dl {
            (n_dl.max(1) - 1) % 2
        } else {
            il % 2
        },
        pa_ready: il > 0 && il < n_dl,
        has_next: il + 1 < n_dl,
        gemvt: k.gemvt,
        feat_on,
    }
}

fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let short = |want: &str| ds::node(cx.g, m.root).is_ok_and(|n| ds::short(n) == want);
    flavor(cx.g) == Flavor::Dsp
        && match k.id {
            "dsp_hc" => short("attn_norm"),
            "dsp_mix" => short("hc_attn"),
            _ => true,
        }
}

fn hv<'a>(ld: &'a PlanLoad, k: &str) -> Result<&'a Val> {
    required(ld, "dsp", k)
}

fn hu(ld: &PlanLoad, k: &str) -> Result<usize> {
    required_count(ld, "dsp", k)
}

fn hf(ld: &PlanLoad, k: &str) -> Result<f32> {
    required_number(ld, "dsp", k)
}

fn hlist(ld: &PlanLoad, k: &str) -> Vec<Val> {
    ld.hp(k)
        .and_then(Val::as_list)
        .map(<[Val]>::to_vec)
        .unwrap_or_default()
}

fn hlf(ld: &PlanLoad, k: &str) -> Vec<f32> {
    hlist(ld, k)
        .iter()
        .filter_map(Val::as_f64)
        .map(|x| x as f32)
        .collect()
}

/// The target's `Hparams` fields the draft reads, from the `dflash` hparams (`attach_dspark`
/// checks they equal the target's).
pub fn hp_of(ld: &PlanLoad) -> Result<Hp> {
    let clamp = hlf(ld, "clamp_exp");
    let sh = hlf(ld, "sh_clamp");
    let shape = shape_hparams(ld, "dsp")?;
    let hp = Hp {
        cand_src: -1,
        cand_bs: 1,
        rope_base: hf(ld, "rope_theta")?,
        w_scale: hf(ld, "w_scale")?,
        w_norm: hv(ld, "w_norm")?.as_bool().unwrap_or(true),
        clamp_shexp: if sh.is_empty() { clamp.clone() } else { sh },
        clamp_exp: clamp,
        ..shape
    };
    hp.check_fixed("dsp")?;
    Ok(hp)
}

/// The node of op `op` named `<short>` in stage `il` (`None`: top level).
fn find(g: &Graph, op: &str, short: &str, il: Option<usize>) -> Option<NodeId> {
    g.nodes
        .iter()
        .position(|n| n.op == op && n.layer == il.map(|l| l as u32) && ds::short(n) == short)
        .map(|i| i as NodeId)
}

fn need(g: &Graph, op: &str, short: &str, il: Option<usize>) -> Result<NodeId> {
    find(g, op, short, il)
        .ok_or_else(|| Error::Format(format!("dflash: no {op} {short} at {il:?}")))
}

/// The stage of a matched node (`None`: top level).
fn stage(g: &Graph, n: NodeId) -> Result<Option<usize>> {
    Ok(ds::node(g, n)?.layer.map(|l| l as usize))
}

/// The weight of `fc`, the encoder norm of `root` and the scratch row that `dsp_feat` runs on.
fn encoder_input(
    load: &mut PlanLoad,
    hp: &Hp,
    (fc, root): (NodeId, NodeId),
    l: &mut DspL,
    a: &mut Act,
) -> Result<()> {
    l.fc = ds::wt(load, fc, "w")?;
    l.enc_norm = ds::vecw(load, root, "g")?;
    a.xa = Act::scratch(load, hp, "xa")?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn prepare(k: &K, m: &Match, lc: &mut LoadCx<'_>) -> Result<Prep> {
    if matches!(k.id, "dsp_kv" | "dsp_conf" | "dsp_mix") {
        return Ok(Prep(Box::new(())));
    }
    let g = lc.g;
    let ld = super::ds::plan_load(lc)?;
    let hp = Arc::new(hp_of(ld)?);
    let kn = Knobs::from_env();
    let n_dl = hp.n_layer;
    let (n, nv) = (hp.n_embd, hp.n_vocab);
    let f4 = 4u64;
    let rank = ld
        .hp("mk_rank")
        .and_then(Val::as_i64)
        .map_or(0, |v| v as usize);
    let tl: Vec<usize> = hlist(ld, "target_layers")
        .iter()
        .filter_map(Val::as_i64)
        .map(|v| v as usize)
        .collect();
    let u = ds::unset;
    let il = match k.id {
        "dsp_feat" | "dsp_head" => n_dl,
        _ => stage(g, m.root)?.unwrap_or(n_dl),
    };
    let mut a = Act::default();
    a.io(ld);
    let mut l = DspL::default();
    let mut p = DspP {
        il,
        n_dl,
        block_size: hu(ld, "block")?,
        mask_id: ld.hp("mask_id").and_then(Val::as_i64).unwrap_or(128_799) as i32,
        target_layers: tl.clone(),
        n_used: hp.n_used,
        n_expert: hp.n_expert,
        w_scale: hp.w_scale,
        w_norm: hp.w_norm,
        clamp: hp.clamp_exp.clone(),
        clamp_sh: hp.clamp_shexp.clone(),
        n_swa: hp.n_swa,
        rank,
        rw: ds::rope_words(&ds::Rope::new(
            hp.n_rot,
            0,
            hp.rope_base,
            1.0,
            0.0,
            0.0,
            0.0,
        )),
        kc: u(),
        x_out: u(),
        pa_next: u(),
        w1f: ld.scratch("dsp_w1f", rank as u64 * f4),
        bias: ld.scratch("dsp_bias", nv as u64 * f4),
        confv: ld.scratch("dsp_confv", 64),
        raw: ld.scratch("dsp_raw", 8 * n as u64 * f4),
        feat: u(),
        dmain: u(),
        dmain_n: u(),
    };
    match k.id {
        "dsp_feat" => {
            let fc = ds::bound(m, "fc")?;
            let taps = ds::bound(m, "taps")?;
            encoder_input(ld, &hp, (fc, m.root), &mut l, &mut a)?;
            let fs = (tl.len() * n) as u64 * f4;
            p.feat = ld.val(out0(g, taps)?, 0, "feat", fs);
            p.dmain = ld.val(out0(g, fc)?, 0, "dmain", n as u64 * f4);
            p.dmain_n = ld.val(out0(g, m.root)?, 0, "dmain_n", n as u64 * f4);
            a.kvr = Act::scratch(ld, &hp, "kvr")?;
            need_gemv(ld, &l.fc);
            for j in 0..n_dl {
                let wkv = need(g, "linear", "wkv_main", Some(j))?;
                let norm = need(g, "rms_norm", "kvm_norm", Some(j))?;
                let at = need(g, "attend", "attn", Some(j))?;
                let st = ds::node(g, at)?
                    .state
                    .ok_or_else(|| Error::Format("dsp_feat: no kv state".into()))?;
                let kc = ld.state(st, 0, (hp.head_dim * 2) as u64, 0);
                let w = ds::wt(ld, wkv, "w")?;
                need_gemv(ld, &w);
                l.kvs.push((w, ds::vecw(ld, norm, "g")?, kc));
            }
        }
        "dsp_hc" => {
            let il = stage(g, m.root)?.ok_or_else(|| Error::Format("dsp_hc: stage".into()))?;
            l.attn_norm = ds::vecw(ld, m.root, "g")?;
            let mix = need(g, "hc_mix", "hc_attn", Some(il))?;
            l.hc_attn = mix_w(ld, mix)?;
            a.pa = Act::val(ld, &hp, out0(g, mix)?, 0, "pa")?;
            let x = ds::val(m, "x")?;
            if let Some(e) = g.vals[x as usize]
                .src
                .filter(|&e| ds::node(g, e).is_ok_and(|n| n.op == "embed"))
            {
                l.tok_embd = ds::wt(ld, e, "table")?;
            }
            a.x[0] = Act::val(ld, &hp, x, 0, "x")?;
            if il > 0 {
                let pm = need(g, "hc_mix", "hc_ffn", Some(il - 1))?;
                l.prev_ffn = mix_w(ld, pm)?;
                a.pf[(il - 1) % 2] = Act::val(ld, &hp, out0(g, pm)?, 0, "pf")?;
            }
            a.cur = Act::val(ld, &hp, out0(g, m.root)?, 0, "cur")?;
        }
        "dsp_attn" => {
            let nodes = AttnNodes::of(g, m)?;
            l.wq_a = ds::wt(ld, nodes.query_down, "w")?;
            l.q_a_norm = ds::vecw(ld, nodes.query_norm, "g")?;
            l.wq_b = ds::wt(ld, nodes.query_up, "w")?;
            l.wkv = ds::wt(ld, nodes.key, "w")?;
            l.kv_norm = ds::vecw(ld, nodes.key_norm, "g")?;
            l.sinks = ds::vecw(ld, nodes.attend, "sinks")?;
            l.wo_a = ds::wt(ld, nodes.output_down, "w")?;
            l.wo_b = ds::wt(ld, nodes.output_up, "w")?;
            for w in [&l.wq_a, &l.wq_b, &l.wkv, &l.wo_a, &l.wo_b] {
                need_gemv(ld, w);
            }
            let st = ds::node(g, nodes.attend)?
                .state
                .ok_or_else(|| Error::Format("dsp_attn: no kv state".into()))?;
            p.kc = ld.state(st, 0, (hp.head_dim * 2) as u64, 0);
            nodes.bind_values(ld, &hp, g, m, &mut a)?;
        }
        "dsp_ffn" => {
            let il = stage(g, m.root)?.ok_or_else(|| Error::Format("dsp_ffn: stage".into()))?;
            let post_a = ds::bound(m, "hc_attn_post")?;
            let am = need(g, "hc_mix", "hc_attn", Some(il))?;
            l.hc_attn = mix_w(ld, am)?;
            let fm = ds::bound(m, "hc_ffn")?;
            l.hc_ffn = mix_w(ld, fm)?;
            a.pa = Act::val(ld, &hp, out0(g, am)?, 0, "pa")?;
            if let Some(nm) = find(g, "hc_mix", "hc_attn", Some(il + 1)) {
                l.next_attn0 = ld.wt(nm, "fn")?.buf;
                p.pa_next = Act::val(ld, &hp, out0(g, nm)?, 0, "pa")?;
            }
            l.ffn_norm = ds::vecw(ld, ds::bound(m, "ffn_norm")?, "g")?;
            let gi = ds::bound(m, "ffn_gate_inp")?;
            l.gate_inp = ds::wt(ld, gi, "w")?;
            l.exp_b = ds::vecw(ld, ds::bound(m, "route")?, "bias")?;
            [
                l.gate_exps,
                l.up_exps,
                l.down_exps,
                l.gate_sh,
                l.up_sh,
                l.down_sh,
            ] = expert_weights(ld, m)?;
            need_gemv(ld, &l.gate_inp);
            let f = |w: &Wt| -> Result<Fmt> { w.fmt() };
            let (p2, pd) = (
                (f(&l.gate_exps)?, f(&l.gate_sh)?),
                (f(&l.down_exps)?, f(&l.down_sh)?),
            );
            let lib = ld.fmts("ds");
            if !lib.glu2.contains(&p2) {
                lib.glu2.push(p2);
            }
            if !lib.down.contains(&pd) {
                lib.down.push(pd);
            }
            a.x[0] = Act::val(ld, &hp, ds::val(m, "x")?, 0, "x")?;
            a.att = Act::val(ld, &hp, ds::val(m, "a")?, 0, "att")?;
            a.x[1] = Act::val(ld, &hp, out0(g, post_a)?, 0, "x")?;
            a.pf[il % 2] = Act::val(ld, &hp, out0(g, fm)?, 0, "pf")?;
            a.cur = Act::val(ld, &hp, out0(g, ds::bound(m, "ffn_norm")?)?, 0, "cur")?;
            a.lg = Act::val(ld, &hp, out0(g, gi)?, 0, "lg")?;
            let s = out0(g, ds::bound(m, "route")?)?;
            a.ids = Act::val(ld, &hp, s, 0, "ids")?;
            a.wts = Act::val(ld, &hp, s, 1, "wts")?;
            a.mid = Act::val(ld, &hp, out0(g, ds::bound(m, "glu_exp")?)?, 0, "mid")?;
            a.smid = Act::val(ld, &hp, out0(g, ds::bound(m, "glu_shexp")?)?, 0, "smid")?;
            a.ffo = Act::val(ld, &hp, out0(g, ds::bound(m, "add_shexp")?)?, 0, "ffo")?;
            p.x_out = Act::val(ld, &hp, out0(g, m.root)?, 0, "x")?;
        }
        _ => {
            let coll = ds::bound(m, "hc_out")?;
            let last = n_dl
                .checked_sub(1)
                .ok_or_else(|| Error::Format("dflash: no stages".into()))?;
            let pm = need(g, "hc_mix", "hc_ffn", Some(last))?;
            l.prev_ffn = mix_w(ld, pm)?;
            a.x[0] = Act::val(ld, &hp, ds::val(m, "x")?, 0, "x")?;
            a.pf[last % 2] = Act::val(ld, &hp, ds::val(m, "mf")?, 0, "pf")?;
            p.raw = ld.val(out0(g, coll)?, 0, "raw", n as u64 * f4);
            let on = ds::bound(m, "output_norm")?;
            l.out_norm = ds::vecw(ld, on, "g")?;
            a.cur = Act::val(ld, &hp, out0(g, on)?, 0, "cur")?;
            let ow = ds::bound(m, "output")?;
            l.output = ds::wt(ld, ow, "w")?;
            need_gemv(ld, &l.output);
            a.logits = ld.logits(out0(g, ow)?, nv as u64 * f4);
            l.w1 = ld.wt(m.root, "w1")?.buf;
            l.w2 = ds::wt(ld, m.root, "w2")?;
            need_gemv(ld, &l.w2);
            if let Some(cp) = find(g, "linear", "conf_proj", None) {
                l.conf = Some(ld.wt(cp, "w")?.buf);
            }
        }
    }
    let c: DspCx = Cx {
        hp,
        p,
        l,
        a,
        k: kn,
        st: DspSt::default(),
    };
    Ok(Prep(Box::new(c)))
}

fn frags(id: &str) -> &'static [Frag<DspCx>] {
    match id {
        "dsp_feat" => &[("F-ds-19", dsp_feat::emit)],
        "dsp_hc" => &[("F-ds-20", dsp_hc::emit)],
        "dsp_attn" => &[("F-ds-21", dsp_attn::emit)],
        "dsp_ffn" => &[("F-ds-22", dsp_ffn::emit)],
        "dsp_head" => &[("F-ds-23", dsp_head::emit)],
        _ => &[],
    }
}

fn emit(k: &K, _m: &Match, p: &Prep, e: &mut DsEnc<'_>) -> Result<()> {
    if matches!(k.id, "dsp_kv" | "dsp_conf" | "dsp_mix") {
        return Ok(());
    }
    let feat_on = e.regs(REG_FEAT)[0] != 0;
    if k.id == "dsp_feat" && !feat_on {
        return Ok(());
    }
    let mut c = ds::prep_of::<DspCx>(p)?;
    c.st = prologue(&c.hp, &c.k, c.p.il, c.p.n_dl, feat_on);
    ds::run_frags(&mut c, e, frags(k.id))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// stage → (fprev, fi, pa_ready, has_next), 3 stages and the head
    #[test]
    fn prologue_table() {
        let hp = Hp {
            n_embd: 4096,
            hc: 4,
            ..Hp::default()
        };
        let k = Knobs::from_env();
        let rows = [
            (0, (None, 0, false, true)),
            (1, (Some(0), 1, true, true)),
            (2, (Some(1), 0, true, false)),
            (3, (Some(0), 0, false, false)),
        ];
        for (il, want) in rows {
            let s = prologue(&hp, &k, il, 3, false);
            assert_eq!((s.fprev, s.fi, s.pa_ready, s.has_next), want, "stage {il}");
        }
    }
}
