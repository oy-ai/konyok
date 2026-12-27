// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-0 (T-S): the hy family (`hy_v4.mdf.yaml`; the Hy4 engine `hy:metal.rs`). Its
//! library is the ds library + `HY` + the Q8 row GEMVs (flavor `hy`, the `L-hy-*` parts).
//!
//! What every hy kernel and fragment shares: [`Hp`] (the `Hparams` names), the weight structs
//! ([`Moe`], [`Idx`]; `hy:metal.rs` `46–99`), [`Src`], [`Act`] (the engine's buffers: one
//! scratch buffer per field, sized as `Engine::new` allocates them; `105–154`), [`Knobs`] (the
//! `KONYOK_HY4_*` env reads of `164–196`, moved with their code), [`Cx`] (a fragment's context) and
//! [`HyEnc`] (the family wrapper over `&mut dyn Encoder`: `wmask::ds`, `StepCx.prefix`).
//!
//! Every `Act` field is a scratch buffer, not a value hint: the engine updates the residual
//! streams `x` in place across layers (`hc_post_dots` reads and writes `x`), and its
//! intermediates (`part`, `ssp`, `post`, ...) live across kernels, so one buffer per field is
//! the engine's own layout (and the trace comparison is alias-insensitive anyway).
//!
//! Fragment substitution table (T-M): `self.ctx.pso(` → `e.pso(`, `self.ctx.pso_src(` →
//! `e.pso_src(`, `self.act.` → `c.a.`, `self.layers[il]` → `c.l`, `self.m.hp` / `hp.` → `c.hp` /
//! `c.hp.`, `self.<knob>` → `c.k.<knob>`, `self.max_ctx` → `c.max_ctx`, `self.kc[il]` → `c.l.kc`,
//! `self.kci[il]` → `c.l.kci`, `self.mm(e,` → `hy_mm::mm(c, e,`, `self.gemv(e,` →
//! `hy_mm::gemv(c, e,`, `self.glu(e,` → `hy_mm::glu(c, e,`, `self.moe_prefill(e,` →
//! `hy_moe_pre::moe_prefill(c, e,`, `self.post_dots(e,` / `self.hc_mix(e,` → `hy_hc_f::post_dots(c,
//! e,` / `hy_hc_f::hc_mix(c, e,`, `Buf` → `B`, `dmsl::NSG` → `NSG`; the engine's arguments `il`,
//! `nt`, `p0` → `c.il`, `c.nt`, `c.p0`; loop-carried locals → `c.st.<name>`.

#![allow(dead_code)]

use super::seam::{self, hp_b, hp_f, hp_us, hp_us0};
use super::shared_ds::named_scratch;
use crate::metal::wmask;
use crate::plan::{B, PlanLoad, Pso, Wt};
use konyok_core::Result;
use konyok_ir::kernel::{Encoder, Io, Launch, StepCx};
use konyok_ir::ty::Graph;
use konyok_mdf::resolved::Val;

pub(crate) use crate::metal::fmt::Fmt;

/// The library flavor of the hy kernels.
pub(crate) const FLAVOR: &str = "hy";

pub(crate) fn fb(v: f32) -> u64 {
    u64::from(v.to_bits())
}

/// Largest batch the GEMVs take; larger batches run the GEMMs.
pub(crate) const GEMV_T: usize = 8;
pub(crate) const ATTN_SPLIT_MAX: usize = 64;

/// Activation layout of a matmul input (`hy:metal.rs` `Src`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Src {
    /// rows of `xs` floats
    Rows { xs: usize },
    /// rows of `xs` floats that may leave half's range (unnormalised FFN / attention outputs):
    /// each row is scaled into it before the half GEMM and the output row scaled back
    Scaled { xs: usize },
    /// per weight group of `gr` rows, `K` values at `goff * group` of each row of `xs` floats
    Grouped { xs: usize, gr: usize, goff: usize },
}

/// A MoE layer's weights (`hy:metal.rs` `Moe`).
#[derive(Debug, Clone)]
pub(crate) struct Moe {
    pub gate_inp: Wt,
    pub exp_b: B,
    pub gate_exps: Wt,
    pub up_exps: Wt,
    pub down_exps: Wt,
    pub gate_sh: Wt,
    pub up_sh: Wt,
    pub down_sh: Wt,
}

/// Lightning-indexer weights of a layer that owns one (`hy:metal.rs` `Idx`).
#[derive(Debug, Clone)]
pub(crate) struct Idx {
    pub q_b: Wt,
    pub k: Wt,
    pub k_norm_w: B,
    pub k_norm_b: B,
    pub proj: Wt,
}

/// The hparams the engine reads (`hy:hparams.rs` names, from the MDF's `hparams`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Hp {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_k: usize,
    pub head_v: usize,
    pub n_rot: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub n_dense_lead: usize,
    pub eps: f32,
    pub hc: usize,
    pub hc_eps: f32,
    pub hc_mag: f32,
    pub rope_base: f32,
    pub w_scale: f32,
    pub w_norm: bool,
    pub clamp_exp: Vec<f32>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub n_vocab: usize,
}

impl Hp {
    pub fn of(ld: &PlanLoad) -> Result<Hp> {
        let clamp_exp = match ld.hp("clamp_exp") {
            Some(Val::List(v)) => v.iter().filter_map(Val::as_f64).map(|x| x as f32).collect(),
            Some(v) => v.as_f64().map(|x| vec![x as f32]).unwrap_or_default(),
            None => Vec::new(),
        };
        let hp = Hp {
            n_layer: hp_us(ld, "n_layer")?,
            n_embd: hp_us(ld, "n_embd")?,
            n_head: hp_us(ld, "n_head")?,
            head_k: hp_us(ld, "head_k")?,
            head_v: hp_us(ld, "head_v")?,
            n_rot: hp_us(ld, "n_rot")?,
            q_lora: hp_us(ld, "q_lora")?,
            kv_lora: hp_us(ld, "kv_lora")?,
            n_ff: hp_us(ld, "n_ff")?,
            n_expert: hp_us(ld, "n_expert")?,
            n_used: hp_us(ld, "n_used")?,
            n_ff_exp: hp_us(ld, "n_ff_exp")?,
            n_dense_lead: hp_us0(ld, "n_dense_lead"),
            eps: hp_f(ld, "eps")?,
            hc: hp_us(ld, "hc")?,
            hc_eps: hp_f(ld, "hc_eps")?,
            hc_mag: hp_f(ld, "hc_mag")?,
            rope_base: hp_f(ld, "rope_theta")?,
            w_scale: hp_f(ld, "w_scale").unwrap_or(1.0),
            w_norm: hp_b(ld, "w_norm"),
            clamp_exp,
            idx_heads: hp_us0(ld, "idx_heads"),
            idx_dim: hp_us0(ld, "idx_dim"),
            idx_topk: hp_us0(ld, "idx_topk"),
            n_vocab: hp_us(ld, "n_vocab")?,
        };
        hp.check_fixed()?;
        Ok(hp)
    }

    /// The sizes `msl/hy_*.rs` have fixed in their code ([`super::fixed`]).
    fn check_fixed(&self) -> Result<()> {
        let indexed = self.idx_heads > 0 || self.idx_topk > 0;
        super::fixed::check(
            "hy",
            &[
                ("kv_lora", self.kv_lora, self.kv_lora == 512, "512"),
                ("n_rot", self.n_rot, self.n_rot == 64, "64"),
                ("head_k", self.head_k, self.head_k >= 64, "64 or more"),
                (
                    "n_head",
                    self.n_head,
                    self.n_head > 0 && self.n_head.is_multiple_of(4),
                    "a multiple of 4",
                ),
                (
                    "n_embd",
                    self.n_embd,
                    self.n_embd > 0 && self.n_embd.is_multiple_of(32),
                    "a multiple of 32",
                ),
                ("hc", self.hc, (1..=4).contains(&self.hc), "1 to 4"),
                (
                    "n_expert",
                    self.n_expert,
                    self.n_expert <= 512,
                    "up to 512",
                ),
                (
                    "n_used",
                    self.n_used,
                    self.n_used <= self.n_expert.min(16),
                    "up to 16, and no more than n_expert",
                ),
                (
                    "idx_heads",
                    self.idx_heads,
                    !indexed || (1..=32).contains(&self.idx_heads),
                    "1 to 32",
                ),
                (
                    "idx_dim",
                    self.idx_dim,
                    !indexed || (self.n_rot..=128).contains(&self.idx_dim) && self.idx_dim.is_multiple_of(4),
                    "a multiple of 4 from n_rot to 128",
                ),
            ],
        )
    }
    pub fn kv_row(&self) -> usize {
        self.kv_lora + self.n_rot
    }
    pub fn is_moe(&self, il: usize) -> bool {
        il >= self.n_dense_lead
    }
}

/// The engine's knobs (`KONYOK_HY4_*`; `hy:metal.rs` `Engine` fields, read in `Engine::new`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Knobs {
    /// Split-key decode attention (`KONYOK_HY4_ATTN_SPLIT=0` off).
    pub split_attn: bool,
    /// Rows per threadgroup of the Q8_0 GEMV for K <= 4096 (`KONYOK_HY4_Q8_NR`, 1/2/4/8).
    pub q8_nr: usize,
    /// The same for K <= 512 (`KONYOK_HY4_Q8_NR_SMALL`).
    pub q8_nr_small: usize,
    /// Least keys per split of the decode attention (`KONYOK_HY4_ATTN_CHUNK`, default 32).
    pub attn_chunk: usize,
    /// `KONYOK_HY4_DENSE=1`: attend to every key past the indexer's top-k (a diagnostic).
    pub force_dense: bool,
}

impl Knobs {
    /// The knobs as `Engine::new` reads them.
    pub fn env() -> Knobs {
        Knobs {
            split_attn: std::env::var("KONYOK_HY4_ATTN_SPLIT").map_or(true, |v| v != "0"),
            force_dense: std::env::var("KONYOK_HY4_DENSE").is_ok_and(|v| v == "1"),
            attn_chunk: std::env::var("KONYOK_HY4_ATTN_CHUNK")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v: &usize| v >= 8)
                .unwrap_or(32),
            q8_nr_small: std::env::var("KONYOK_HY4_Q8_NR_SMALL")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v| [1, 2, 4, 8].contains(v))
                .unwrap_or(8),
            q8_nr: std::env::var("KONYOK_HY4_Q8_NR")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v| [1, 2, 4, 8].contains(v))
                .unwrap_or(4),
        }
    }
}

/// The engine's activation buffers (`hy:metal.rs` `Act`), each a scratch buffer of the plan
/// named by its field, sized as `Engine::new` allocates it (`max_t`, `max_ctx`).
#[derive(Debug, Clone)]
pub(crate) struct Act {
    pub toks: B,
    /// per-row scale of a scaled half GEMM input
    pub rscale: B,
    /// Lightning indexer: queries, key, head weights, scores, picks and their counts.
    pub iq: B,
    pub ik: B,
    pub iw: B,
    pub score: B,
    pub sel: B,
    pub scnt: B,
    /// iHC partials: dots + squares `[T][np][9]`, squares of cur `[T][np]`
    pub part: B,
    pub ssp: B,
    pub x: B,
    pub cur: B,
    pub post: B,
    pub qa: B,
    pub kv: B,
    pub q: B,
    pub qlat: B,
    pub ao: B,
    pub apart: B,
    pub aml: B,
    pub av: B,
    pub gt: B,
    pub aout: B,
    pub lg: B,
    pub ids: B,
    pub wts: B,
    pub mid: B,
    pub smid: B,
    pub ffo: B,
    pub hcur: B,
    pub logits: B,
    pub argmax: B,
    /// Prefill: the half-precision input rows of a GEMM.
    pub xa: B,
    pub xg: B,
    pub g_out: B,
    pub u_out: B,
    pub act_h: B,
    pub yg: B,
    pub xrows: B,
    pub inv: B,
    pub tab: B,
    pub sh_g: B,
    pub sh_u: B,
    pub sh_out: B,
}

/// Bytes of each [`Act`] field (`hy:metal.rs` `Engine::new`), by name.
pub(crate) fn act_sizes(hp: &Hp, mt: usize, max_ctx: usize) -> Vec<(&'static str, usize)> {
    let (n, hc, nh, k, ffe) = (hp.n_embd, hp.hc, hp.n_head, hp.n_used, hp.n_ff_exp);
    let f4 = 4usize;
    let mt = mt.max(1);
    let z = mt * k;
    let ffmax = hp.n_ff.max(ffe);
    vec![
        ("toks", mt * 4),
        ("rscale", mt * 4),
        ("iq", mt * hp.idx_heads.max(1) * hp.idx_dim.max(1) * f4),
        ("ik", mt * hp.idx_dim.max(1) * f4),
        ("iw", mt * hp.idx_heads.max(1) * f4),
        (
            "score",
            if hp.idx_topk > 0 && max_ctx > hp.idx_topk {
                mt * max_ctx * f4
            } else {
                16
            },
        ),
        ("sel", mt * hp.idx_topk.max(1) * 4),
        ("scnt", mt * 4),
        ("part", mt.max(64) * n.div_ceil(256) * 9 * f4),
        ("ssp", mt.max(64) * n.div_ceil(256) * f4),
        ("x", mt * hc * n * f4),
        ("cur", mt * n * f4),
        ("post", mt * hc * f4),
        ("qa", mt * hp.q_lora * f4),
        ("kv", mt * hp.kv_row() * f4),
        ("q", mt * nh * hp.head_k * f4),
        ("qlat", mt * nh * hp.kv_lora * f4),
        ("ao", mt * nh * hp.kv_lora * f4),
        ("apart", GEMV_T * ATTN_SPLIT_MAX * nh * hp.kv_lora * f4),
        ("aml", GEMV_T * ATTN_SPLIT_MAX * nh * 2 * f4),
        ("av", mt * nh * hp.head_v * f4),
        ("gt", mt * nh * hp.head_v * f4),
        ("aout", mt * n * f4),
        ("lg", mt * hp.n_expert * f4),
        ("ids", z * 4),
        ("wts", z * f4),
        ("mid", (z * ffe).max(mt * hp.n_ff) * f4),
        ("smid", mt * ffe * f4),
        ("ffo", mt * n * f4),
        ("hcur", mt * n * f4),
        ("logits", mt.min(64) * hp.n_vocab * f4),
        ("argmax", mt * 4),
        ("xa", mt * (nh * hp.kv_lora).max(ffmax).max(n * hc) * 2),
        ("xg", z * n * 2),
        ("g_out", (z * ffe).max(mt * hp.n_ff) * f4),
        ("u_out", (z * ffe).max(mt * hp.n_ff) * f4),
        ("act_h", z * ffe * 2),
        ("yg", z * n * f4),
        ("xrows", z * 4),
        ("inv", z * 4),
        ("tab", hp.n_expert * 3 * 4),
        ("sh_g", mt * ffe * f4),
        ("sh_u", mt * ffe * f4),
        ("sh_out", mt * n * f4),
    ]
}

impl Act {
    /// Every field as a scratch buffer of `ld` (tokens: the io buffer).
    pub fn declare(ld: &mut PlanLoad, hp: &Hp) -> Result<Act> {
        let sizes = act_sizes(hp, ld.max_t(), ld.max_ctx());
        let toks = ld.io(Io::Tokens);
        let mut s = |name: &str| named_scratch(ld, &sizes, name, "hy Act: no field");
        Ok(Act {
            toks,
            rscale: s("rscale")?,
            iq: s("iq")?,
            ik: s("ik")?,
            iw: s("iw")?,
            score: s("score")?,
            sel: s("sel")?,
            scnt: s("scnt")?,
            part: s("part")?,
            ssp: s("ssp")?,
            x: s("x")?,
            cur: s("cur")?,
            post: s("post")?,
            qa: s("qa")?,
            kv: s("kv")?,
            q: s("q")?,
            qlat: s("qlat")?,
            ao: s("ao")?,
            apart: s("apart")?,
            aml: s("aml")?,
            av: s("av")?,
            gt: s("gt")?,
            aout: s("aout")?,
            lg: s("lg")?,
            ids: s("ids")?,
            wts: s("wts")?,
            mid: s("mid")?,
            smid: s("smid")?,
            ffo: s("ffo")?,
            hcur: s("hcur")?,
            logits: s("logits")?,
            argmax: s("argmax")?,
            xa: s("xa")?,
            xg: s("xg")?,
            g_out: s("g_out")?,
            u_out: s("u_out")?,
            act_h: s("act_h")?,
            yg: s("yg")?,
            xrows: s("xrows")?,
            inv: s("inv")?,
            tab: s("tab")?,
            sh_g: s("sh_g")?,
            sh_u: s("sh_u")?,
            sh_out: s("sh_out")?,
        })
    }
}

/// A fragment's context: the family's [`Hp`], [`Knobs`] and [`Act`]; the kernel's weights `l`
/// (the `LayerW` names) and per-step state `st`; the engine's arguments `il`, `nt`, `p0`.
#[derive(Debug, Clone)]
pub(crate) struct Cx<W, S> {
    pub hp: Hp,
    pub k: Knobs,
    pub a: Act,
    pub l: W,
    pub st: S,
    pub il: usize,
    pub nt: usize,
    pub p0: usize,
    pub max_ctx: usize,
}

/// The parts every hy kernel prepares: hparams, knobs, buffers.
pub(crate) fn base(ld: &mut PlanLoad) -> Result<(Hp, Knobs, Act)> {
    let hp = Hp::of(ld)?;
    let a = Act::declare(ld, &hp)?;
    Ok((hp, Knobs::env(), a))
}

/// A prepared context (`st` empty, no step yet) made ready for step `s` with prologue `st`.
pub(crate) fn at<W: Clone, S>(p: &Cx<W, ()>, st: S, s: &StepCx) -> Cx<W, S> {
    Cx {
        hp: p.hp.clone(),
        k: p.k.clone(),
        a: p.a.clone(),
        l: p.l.clone(),
        st,
        il: p.il,
        nt: s.nt,
        p0: s.p0,
        max_ctx: s.max_ctx,
    }
}

/// A prepared context of layer `il` with weights `l`.
pub(crate) fn prepared<W>(hp: Hp, k: Knobs, a: Act, l: W, il: usize, max_ctx: usize) -> Cx<W, ()> {
    Cx {
        hp,
        k,
        a,
        l,
        st: (),
        il,
        nt: 0,
        p0: 0,
        max_ctx,
    }
}

/// Emit a prepared hy kernel: the context at this step (prologue `st`), then its fragments
/// (or only the one `e.only()` names) through [`HyEnc`].
pub(crate) fn emit_with<'e, W: Clone + 'static, S>(
    id: &str,
    p: &konyok_ir::kernel::Prep,
    e: &'e mut dyn Encoder,
    st: impl FnOnce(&Cx<W, ()>, &StepCx) -> S,
    frags: &[crate::plan::Frag<Cx<W, S>, HyEnc<'e>>],
) -> Result<()> {
    let pc: &Cx<W, ()> = seam::cx_of(id, p)?;
    let step = e.step().clone();
    let only = e.only().map(str::to_owned);
    let s = st(pc, &step);
    let mut c = at(pc, s, &step);
    let mut he = HyEnc { e };
    seam::run_frags(frags, &mut c, &mut he, only.as_deref())
}

/// Add the GEMV formats of `ws` to the hy library (`hy:metal.rs` `Engine::new` `gemv_f`).
pub(crate) fn add_gemv(ld: &mut PlanLoad, ws: &[&Wt]) -> Result<()> {
    let f = ld.fmts(FLAVOR);
    for d in [
        Fmt::Kq(konyok_quant::cube::kq::KqFmt::Q8_0),
        Fmt::Kq(konyok_quant::cube::kq::KqFmt::F32),
    ] {
        if !f.gemv.contains(&d) {
            f.gemv.push(d);
        }
    }
    for w in ws {
        let x = w.fmt()?;
        if !f.gemv.contains(&x) {
            f.gemv.push(x);
        }
    }
    Ok(())
}

/// The family's wrapper over `&mut dyn Encoder` (the signatures of `mtl::Enc` and `Ctx`):
/// every launch is named with `StepCx.prefix` and carries `wmask::ds`.
pub(crate) struct HyEnc<'e> {
    pub e: &'e mut dyn Encoder,
}

impl std::fmt::Debug for HyEnc<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HyEnc")
    }
}

fn u32_of(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

impl HyEnc<'_> {
    pub fn pso(&mut self, entry: &str) -> Result<Pso> {
        self.e.pso(entry).map(Pso)
    }
    pub fn pso_src(&mut self, entry: &str, src: &str) -> Result<Pso> {
        self.e.pso_src(entry, src).map(Pso)
    }
    /// One dispatch (`mtl::Enc::dispatch`): a 0 in `grid` is no launch.
    pub fn dispatch(
        &mut self,
        name: &str,
        pso: &Pso,
        bufs: &[&B],
        info: &[u64],
        grid: (usize, usize, usize),
        threads: usize,
    ) {
        let pre = self.e.step().prefix;
        self.e.launch(Launch {
            name: format!("{pre}{name}"),
            pso: pso.0,
            bufs: bufs.iter().map(|b| b.0).collect(),
            writes: if bufs.is_empty() {
                0
            } else {
                wmask::ds(name, bufs.len())
            },
            params: info.iter().copied().collect(),
            grid: [u32_of(grid.0), u32_of(grid.1), u32_of(grid.2)],
            threads: u32_of(threads),
        });
    }
    pub fn commit(&mut self) {
        self.e.commit();
    }
    pub fn barrier(&mut self) {
        self.e.barrier();
    }
    pub fn wait_event(&mut self, ev: u8, v: u64) {
        self.e.wait(ev, v);
    }
    pub fn signal_event(&mut self, ev: u8, v: u64) {
        self.e.signal(ev, v);
    }
    pub fn step(&self) -> &StepCx {
        self.e.step()
    }
    pub fn only(&self) -> Option<&str> {
        self.e.only()
    }
    pub fn tap(&mut self, base: &str, layer: i32, b: &B, ne0: usize, rows: usize) -> Result<()> {
        self.e.tap(base, layer, b.0, ne0, rows)
    }
    /// Host bytes into a shared buffer (`Buf::write`).
    pub fn write(&mut self, to: &B, bytes: &[u8]) -> Result<()> {
        self.e.write(to.0, bytes)
    }
}

/// The graph is a hy one: its hyper-connection mixes are `indep` (deepseek41's are `sinkhorn`,
/// qwen4exp's `lowrank`).
pub(crate) fn is_hy(g: &Graph) -> bool {
    g.nodes
        .iter()
        .enumerate()
        .any(|(i, n)| n.op == "hc_mix" && seam::lit(g, i as u32, "kind") == Some("indep"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod tests {
    use super::*;

    /// The hparams of the recorded `hy-t4` calls.
    pub(crate) fn hp() -> Hp {
        Hp {
            n_layer: 4,
            n_embd: 6144,
            n_head: 64,
            head_k: 256,
            head_v: 256,
            n_rot: 64,
            q_lora: 2048,
            kv_lora: 512,
            n_ff: 18432,
            n_expert: 256,
            n_used: 8,
            n_ff_exp: 2048,
            n_dense_lead: 1,
            eps: 1e-5,
            hc: 4,
            hc_eps: 1e-6,
            hc_mag: 2.0,
            rope_base: 1e7,
            w_scale: 2.827,
            w_norm: true,
            clamp_exp: vec![10.0; 4],
            idx_heads: 32,
            idx_dim: 128,
            idx_topk: 2048,
            n_vocab: 120832,
        }
    }

    /// `Engine::new`'s sizes at hy-t4's limits (max_t 1050, max_ctx 4096).
    #[test]
    fn act_sizes_of_hy_t4() {
        let s = act_sizes(&hp(), 1050, 4096);
        let get = |n: &str| s.iter().find(|e| e.0 == n).unwrap().1;
        assert_eq!(s.len(), 44);
        assert_eq!(get("x"), 1050 * 4 * 6144 * 4);
        assert_eq!(get("part"), 1050 * 24 * 9 * 4);
        assert_eq!(get("score"), 1050 * 4096 * 4);
        assert_eq!(get("apart"), 8 * 64 * 64 * 512 * 4);
        assert_eq!(get("mid"), 1050 * 18432 * 4);
        assert_eq!(get("logits"), 64 * 120832 * 4);
        assert_eq!(get("xa"), 1050 * 64 * 512 * 2);
        assert_eq!(act_sizes(&hp(), 1, 4096)[8], ("part", 64 * 24 * 9 * 4));
    }

    #[test]
    fn knob_defaults() {
        let k = Knobs::env();
        if std::env::vars().any(|(k, _)| k.starts_with("KONYOK_HY4_")) {
            return;
        }
        assert_eq!(
            k,
            Knobs {
                split_attn: true,
                q8_nr: 4,
                q8_nr_small: 8,
                attn_chunk: 32,
                force_dense: false
            }
        );
    }
}
