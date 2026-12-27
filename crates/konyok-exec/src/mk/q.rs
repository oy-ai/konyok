// SPDX-License-Identifier: Apache-2.0

//! Task S-q-0 (S, T-S;  §3.6): the q family of plan kernels (Qwen3.8-Flash-Next,
//! Qwen4 MoE and dense: `models/qwen4exp.mdf.yaml`, the old engine `plugins/konyok-model-qwen4exp/src/
//! metal/mod.rs`, cited by function name on an earlier branch). Everything the q seams and fragments share:
//!
//! - the engine's constants and knob reads (`GEMV_T`, `HC_SPL`, `hc_spl`, `tmulti`,
//!   `fb`, ...; moved with their `KONYOK_Q4X_*` env reads, rule 7);
//! - the weight structs [`HcW`], [`Mixer`], [`IdxW`], [`PleW`] (the engine's `LayerW` parts,
//!   `Wt` / `Buf` = [`Wt`] / [`B`]);
//! - [`Hp`] (the engine's `Hparams` names, from the MDF's hyper-parameters);
//! - [`Act`] (the engine's scratch, one shared scratch buffer per field: the fragments of every
//!   q kernel read and write the same buffers as the engine did, so the planned launches alias
//!   exactly like the recorded ones), [`Sq`] (the engine's `Seq` parts of one layer), [`Knobs`]
//!   (`EngineOpts` and the engine's own switches);
//! - [`QEnc`], the family wrapper over `&mut dyn Encoder` (the methods of `mtl::Enc` and
//!   `Engine::pso`; it adds the q write mask [`crate::metal::wmask::q`] and `StepCx.prefix`) with
//!   the per-call registers `xi`, `flip`, `xa_key`, `xa_ext`;
//! - [`Cx`], the context every fragment gets, and [`QK`], the kernel type every q seam
//!   registers.
//!
//! # Substitution table (T-M: a fragment is the cited lines plus these edits, nothing else)
//!
//! | engine | fragment |
//! |---|---|
//! | `self.pso(` / `self.ctx.pso(` | `e.pso(` |
//! | `self.ctx.pso_src(` | `e.pso_src(` |
//! | `self.act.` (and `let a = &self.act;`) | `c.a.` (`let a = &c.a;`) |
//! | `self.layers[il].<f>` | `c.l.<f>` (the kernel's `W`, see its seam) |
//! | `self.hp.` / `hp.` | `c.hp.` / `hp.` with `let hp = &c.hp;` (`hp.conv_ch()` stays) |
//! | `self.seq.<x>[&il]` | `c.s.<x>` (`conv` is the pair) |
//! | `self.seq.sslot.is_empty()` | `c.s.sslot.is_none()` (also `qsave`); `self.seq.hslot` → `c.s.hslot` |
//! | `self.placeholder` | `c.a.placeholder` |
//! | `self.snap`, `self.tap_rows`, `self.max_ctx`, `self.max_t`, `self.ctx.tops` | `c.k.undo_rows`, `c.k.tap_rows`, `c.k.max_ctx`, `c.k.max_t`, `c.k.tops` |
//! | `self.tap(e, ` | `e.tap(` |
//! | `self.mm(e, ` / `self.mm_act(e, ` | `q_mm::mm(c, e, ` / `q_mm::mm_act(c, e, ` |
//! | `self.mm2(e, ` / `self.gemm_upmix(e, ` | `q_mm2::mm2(c, e, ` / `q_mm2::gemm_upmix(c, e, ` |
//! | `self.xi` (read / `self.xi = v`) | `e.xi()` / `e.set_xi(v)` |
//! | `self.flip` (read / write) | `e.flip()` / `e.set_flip(v)` |
//! | `self.xa_key` (read / `= v`) | `e.xa_key()` / `e.set_xa_key(v)` |
//! | `self.xa_ext = Some((key, b))` / `self.xa_ext.take()` | `e.set_xa_ext(Some(key))` / `e.take_xa_ext()` (the buffer is always `c.a.xnh`) |
//! | `objc2::rc::Retained::as_ptr(&b.raw) as usize, b.off` | `buf_key(&b), b.0.off as usize` |
//! | `crate::quant::Q8_0` | `Q8_0` (this file) |
//! | the moved function's arguments and loop-carried locals | the fields its seam lists (`c.l.<arg>`, `c.st.<name>`) |
//!
//! A fragment starts with the guard its stub names (a fragment of a branch returns `Ok(())`
//! when the prologue chose another branch) and ends where the cited lines end.

#![allow(dead_code)]

use super::half_matmul::SPARE_ROWS;
use crate::metal::fmt::Fmt;
use crate::metal::wmask;
use crate::plan::cx::{B, PlanLoad, Pso, Wt};
use crate::plan::frag::Frag;
use crate::plan::load::Entry;
use crate::plan::state::Tail;
use konyok_core::{Error, Plugin, Result};
use konyok_ir::kernel::{
    Backend, BufRef, Encoder, HostJob, Io, KernelDecl, Launch, LoadCx, Numerics, Prep, Ran, RunCx,
    StepCx,
};
use konyok_ir::{Graph, Kernel, Match, NodeId, Pat, SelectCx};
use konyok_mdf::resolved::{AttrVal, Val};

/// Largest batch the GEMVs take (weights re-read per token); larger batches run the GEMMs.
pub(crate) const GEMV_T: usize = 8;
/// Most rows of a call of several sequences: every row still runs the decode kernels
/// ([`St::pick`]), those built for [`GEMV_T`] rows over groups of rows ([`row_groups`]).
pub(crate) const CALL_ROWS: usize = crate::plan::opts::CALL_ROWS;
/// Rows from which a call that may round its products ([`StepCx::fast`]) runs the matrix products of
/// a prompt: there a step on them is faster than one on the kernels of a one-row call.
pub(crate) const PRODUCT_ROWS: usize = 24;
/// [`PRODUCT_ROWS`] for the weights of the experts, of which each serves only some of the rows.
pub(crate) const EXPERT_PRODUCT_ROWS: usize = 40;
/// Columns of a split of the matrix products of such a call, whose few rows leave most of the GPU
/// without work otherwise: a product goes over the splits at once and adds their sums up.
pub(crate) const SPLIT_COLUMNS: usize = 512;
/// Rows from which a decode call runs its experts for two rows at once (`mk/experts_by_two.rs`): among
/// fewer rows too few choose the same expert.
pub(crate) const PAIRED_ROWS: usize = 16;
/// Values per token the partial sums of a split product of a prompt may take; it runs whole beyond that.
pub(crate) const PROMPT_SPLIT_VALUES: usize = 4096;
/// Threadgroups per HC stream in the pre-mix kernel (the inject partial dots per stream).
pub(crate) const HC_SPL: usize = 10;
/// Largest split of the decode pre-mix (sizes the inject partials).
pub(crate) const HC_SPL_MAX: usize = 40;
/// ggml types the engine names (`crate::quant::*` of the plugin).
pub(crate) const F32: u32 = 0;
pub(crate) const F16: u32 = 1;
pub(crate) const Q8_0: u32 = 8;
pub(crate) const IQ4_NL: u32 = 20;

/// Threadgroups per stream of the decode pre-mix for width `n` (<= HC_SPL; 1: one per stream):
/// 10 for Flash-Next's 2560, 8 for Qwen4-35B-A3B's 2048 (256 columns each).
pub(crate) fn hc_spl(n: usize) -> usize {
    static OVR: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let ovr = *OVR.get_or_init(|| {
        std::env::var("KONYOK_Q4X_HC_SPL")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|s: &usize| (1..=HC_SPL_MAX).contains(s))
    });
    if let Some(s) = ovr.filter(|&s| n.is_multiple_of(s) && (n / s).is_multiple_of(32)) {
        return s;
    }
    [HC_SPL, 8]
        .into_iter()
        .find(|&s| n.is_multiple_of(s) && (n / s).is_multiple_of(32))
        .unwrap_or(1)
}

/// Floats per (chunk, v head) block of the chunked delta rule (`GBLK` in the MSL).
pub(crate) const GDN_GBLK: usize = 2 * 64 * 128 + 64 * 64 + 2 * 64 + 64;

/// Multi-token decode kernels (verify batches): read each weight row once for all `nt` tokens.
/// `KONYOK_Q4X_TMIN` (default 1): smallest batch that takes them.
pub(crate) fn tmulti(nt: usize) -> bool {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let m = *MIN.get_or_init(|| {
        std::env::var("KONYOK_Q4X_TMIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    });
    m > 0 && nt >= m && nt <= GEMV_T
}

/// A half-activation cache key: (source buffer ([`buf_key`]), offset, K, rows, stride).
pub(crate) type XaKey = (usize, usize, usize, usize, usize);

pub(crate) fn fb(v: f32) -> u64 {
    u64::from(v.to_bits())
}

/// The engine's `Retained::as_ptr(&b.raw) as usize` of a plan buffer: its id, hashed.
pub(crate) fn buf_key(b: &B) -> usize {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    b.0.id.hash(&mut h);
    h.finish() as usize
}

/// A hyper-connection mixer.
#[derive(Clone, Debug)]
pub(crate) struct HcW {
    pub norm: B,
    pub down: Wt,
    pub up: Wt,
    pub inject: Option<Wt>,
    /// The up weight with its rows interleaved by stream (row i hc + s = row s n + i): a GEMM row
    /// tile then holds whole stream groups and its epilogue does the mix (prefill).
    pub up_il: Option<Wt>,
}

#[derive(Clone, Debug)]
pub(crate) enum Mixer {
    Gdn {
        qkv: Wt,
        gate: Wt,
        beta: Wt,
        alpha: Wt,
        beta_alpha: Option<Wt>,
        conv: B,
        dt: B,
        a: B,
        norm: B,
        out: Wt,
    },
    Attn {
        q: Wt,
        k: Wt,
        v: Wt,
        o: Wt,
        qn: B,
        kn: B,
        idx: Option<IdxW>,
    },
}

/// The QSA indexer of an attention layer.
#[derive(Clone, Debug)]
pub(crate) struct IdxW {
    pub q: Wt,
    pub k: Wt,
    pub qn: B,
    pub kn: B,
}

#[derive(Clone, Debug)]
pub(crate) struct PleW {
    pub key: Wt,
    pub value: Wt,
    pub nk: B,
    pub nq: B,
    pub nc: B,
    pub conv: B,
}

/// The engine's `Hparams` (`q:hparams.rs`), read from the MDF's hyper-parameters.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Hp {
    /// Trunk layers (`n_layer - n_layer_nextn` of the MDF).
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_ff: usize,
    pub ssm_conv: usize,
    pub ssm_state: usize,
    pub ssm_groups: usize,
    pub ssm_vheads: usize,
    pub ssm_inner: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    /// The largest compression ratio (the engine's single `kpool`).
    pub kpool: usize,
    pub ratios: Vec<u32>,
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_conv: usize,
    pub ple_eos: i64,
    pub ple_dim: usize,
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_vocab: Vec<u64>,
}

impl Hp {
    /// `Hparams::conv_ch`: the conv channels (q, k, v of every group / head).
    pub fn conv_ch(&self) -> usize {
        2 * self.ssm_groups * self.ssm_state + self.ssm_vheads * self.ssm_state
    }
    pub fn ple_heads(&self) -> usize {
        self.ple_ngram.saturating_sub(1) * self.ple_per_gram
    }
    pub fn dense(&self) -> bool {
        self.n_expert == 0
    }

    /// From the MDF hyper-parameters (`models/qwen4exp.mdf.yaml` names).
    pub fn of(ld: &PlanLoad) -> Result<Hp> {
        let u = |k: &str| -> Result<usize> {
            ld.hp(k)
                .and_then(Val::as_i64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| Error::Format(format!("q: hyper-parameter {k} missing")))
        };
        let uo = |k: &str| u(k).unwrap_or(0);
        let f = |k: &str| -> Result<f32> {
            ld.hp(k)
                .and_then(Val::as_f64)
                .map(|v| v as f32)
                .ok_or_else(|| Error::Format(format!("q: hyper-parameter {k} missing")))
        };
        let list = |k: &str| -> Vec<u64> {
            ld.hp(k)
                .and_then(Val::as_list)
                .map(|l| {
                    l.iter()
                        .filter_map(|v| v.as_i64().and_then(|x| u64::try_from(x).ok()))
                        .collect()
                })
                .unwrap_or_default()
        };
        let ratios: Vec<u32> = list("compress_ratios")
            .into_iter()
            .map(|r| u32::try_from(r).unwrap_or(u32::MAX))
            .collect();
        let hp = Hp {
            n_layer: u("n_layer")?.saturating_sub(uo("n_layer_nextn")),
            n_embd: u("n_embd")?,
            n_vocab: u("n_vocab")?,
            n_head: u("n_head")?,
            n_head_kv: u("n_head_kv")?,
            head_dim: u("head_dim")?,
            n_rot: u("n_rot")?,
            rope_base: f("rope_theta")?,
            eps: f("rms_eps")?,
            n_expert: uo("n_expert"),
            n_used: uo("n_expert_used"),
            n_ff_exp: uo("n_ff_exp"),
            n_ff_shexp: uo("n_ff_shexp"),
            n_ff: uo("n_ff"),
            ssm_conv: u("ssm_d_conv")?,
            ssm_state: u("ssm_d_state")?,
            ssm_groups: u("ssm_n_group")?,
            ssm_vheads: u("ssm_dt_rank")?,
            ssm_inner: u("ssm_d_inner")?,
            hc: u("hc")?,
            hc_lr: u("hc_lr")?,
            idx_heads: u("idx_heads")?,
            idx_dim: u("idx_dim")?,
            idx_topk: u("idx_top_k")?,
            kpool: ratios.iter().copied().max().unwrap_or(0) as usize,
            ratios,
            ple_layer: list("ple_layers")
                .first()
                .and_then(|&l| usize::try_from(l).ok()),
            ple_ngram: uo("ple_ngram"),
            ple_per_gram: uo("ple_per_gram"),
            ple_conv: uo("ple_conv"),
            ple_eos: ld.hp("ple_eos").and_then(Val::as_i64).unwrap_or(-1),
            ple_dim: uo("ple_dim"),
            ple_mult: list("ple_mult"),
            ple_off: list("ple_off"),
            ple_vocab: list("ple_vocab"),
        };
        hp.check_fixed()?;
        Ok(hp)
    }

    /// The sizes `msl/q_*.rs` have fixed in their code ([`super::fixed`]).
    fn check_fixed(&self) -> Result<()> {
        let moe = self.n_expert > 0;
        let kv = self.n_head_kv;
        let pools = self
            .ratios
            .iter()
            .all(|&r| r == 0 || r as usize == self.kpool);
        let history = self
            .ple_conv
            .saturating_sub(1)
            .saturating_mul(self.ple_ngram);
        super::fixed::check(
            "q",
            &[
                ("head_dim", self.head_dim, self.head_dim == 256, "256"),
                (
                    "n_head_kv",
                    kv,
                    kv > 0 && self.n_head.is_multiple_of(kv),
                    "a divisor of n_head",
                ),
                (
                    "n_rot",
                    self.n_rot,
                    self.n_rot.is_multiple_of(2) && self.n_rot <= self.head_dim.min(self.idx_dim),
                    "an even count up to head_dim and idx_dim",
                ),
                ("ssm_d_state", self.ssm_state, self.ssm_state == 128, "128"),
                ("ssm_d_conv", self.ssm_conv, self.ssm_conv == 4, "4"),
                (
                    "ssm_n_group",
                    self.ssm_groups,
                    (1..=self.ssm_vheads).contains(&self.ssm_groups),
                    "1 to ssm_dt_rank",
                ),
                (
                    "ssm_d_inner",
                    self.ssm_inner,
                    Some(self.ssm_inner) == self.ssm_vheads.checked_mul(self.ssm_state),
                    "ssm_dt_rank * ssm_d_state",
                ),
                ("hc", self.hc, (1..=4).contains(&self.hc), "1 to 4"),
                (
                    "hc_lr",
                    self.hc_lr,
                    self.hc_lr > 0 && self.hc_lr.is_multiple_of(32),
                    "a multiple of 32",
                ),
                (
                    "idx_dim",
                    self.idx_dim,
                    matches!(self.idx_dim, 128 | 256),
                    "128 or 256",
                ),
                (
                    "idx_heads",
                    self.idx_heads,
                    self.idx_heads.saturating_mul(self.idx_dim) <= 4096,
                    "up to 4096 / idx_dim",
                ),
                (
                    "compress_ratios",
                    self.kpool,
                    pools,
                    "one ratio for every compressed layer",
                ),
                (
                    "n_expert",
                    self.n_expert,
                    self.n_expert <= 1024,
                    "up to 1024",
                ),
                (
                    "n_expert_used",
                    self.n_used,
                    !moe || (1..=self.n_expert.min(16)).contains(&self.n_used),
                    "1 to 16, and no more than n_expert",
                ),
                (
                    "(ple_conv - 1) * ple_ngram",
                    history,
                    history <= 16,
                    "up to 16",
                ),
            ],
        )
    }
}

/// The engine's scratch for up to `max_t` tokens: one named scratch buffer (`q.<field>`) per field,
/// sized as `with_opts` allocates it, shared by every q kernel. `toks` is the io buffer.
#[derive(Clone, Debug)]
pub(crate) struct Act {
    pub toks: B,
    /// The residual streams `[T][hc][n]`, ping-pong (register `xi`: which one holds x).
    pub xs: [B; 2],
    pub xn: B,
    pub lo: B,
    pub inj_a: B,
    pub inj_f: B,
    pub gate: B,
    pub cur: B,
    pub bo: B,
    pub qkv: B,
    pub z: B,
    pub beta: B,
    pub alpha: B,
    pub gy: B,
    pub conv_out: B,
    pub go: B,
    pub abc: B,
    pub gb: B,
    pub gck: B,
    pub lgc: B,
    pub skpart: B,
    pub qf: B,
    pub kr: B,
    pub vr: B,
    pub q: B,
    pub qh: B,
    pub ao: B,
    pub iq: B,
    pub iqo: B,
    pub ik: B,
    pub iscore: B,
    pub keep: B,
    /// The key pools listed per group of rows ([`super::attn_lists`]).
    pub lists: B,
    pub apart: B,
    pub lg: B,
    pub sgl: B,
    pub sgate: B,
    pub ids: B,
    pub wts: B,
    pub mid: B,
    pub smid: B,
    pub pemb: B,
    pub pkey: B,
    pub pval: B,
    pub pgated: B,
    pub pnorm: B,
    pub pgate: B,
    pub rcnt: B,
    pub xw: B,
    pub logits: B,
    pub argmax: B,
    pub uni: B,
    pub sdr: B,
    pub sacc: B,
    pub xa: B,
    pub xnh: B,
    pub xg: B,
    pub g_out: B,
    pub u_out: B,
    pub act_h: B,
    pub yg: B,
    pub xrows: B,
    pub inv: B,
    pub tab: B,
    pub tl: B,
    pub sh_g: B,
    pub sh_u: B,
    /// `Engine::placeholder` (16 bytes).
    pub placeholder: B,
}

impl Act {
    /// `with_opts`' `Act { .. }` (wanted rows: `max_wanted` 256, the engine's default).
    pub fn of(ld: &mut PlanLoad, hp: &Hp) -> Act {
        let (max_t, max_ctx) = (ld.max_t(), ld.max_ctx());
        let decode_rows = ld.call_rows();
        let lists = super::attn_lists::scratch(hp, max_t, ld.tops());
        super::attn_lists::preload(ld, hp);
        let (n, hc) = (hp.n_embd, hp.hc);
        let hd_all = hc * n;
        let f4 = 4usize;
        let ch = hp.conv_ch();
        let vin = hp.ssm_vheads * hp.ssm_state;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let (ne, k, ff) = (hp.n_expert, hp.n_used, hp.n_ff_exp);
        let maxw = max_t.min(256);
        let mut sh = |name: &'static str, len: usize| ld.scratch(name, len.max(16) as u64);
        Act {
            toks: B(ld_io(max_t)),
            xs: [
                sh("q.xs0", max_t * hd_all * f4),
                sh("q.xs1", max_t * hd_all * f4),
            ],
            xn: sh("q.xn", max_t * hd_all * f4),
            xnh: sh(
                "q.xnh",
                if max_t > GEMV_T {
                    (max_t + SPARE_ROWS) * hd_all * 2
                } else {
                    16
                },
            ),
            lo: sh("q.lo", max_t * hp.hc_lr * f4),
            inj_a: sh("q.inj_a", max_t * hc * hc * HC_SPL_MAX * f4),
            inj_f: sh("q.inj_f", max_t * hc * hc * HC_SPL_MAX * f4),
            gate: sh("q.gate", max_t * hd_all.max(2 * hp.n_ff) * f4),
            cur: sh("q.cur", max_t * n * f4),
            bo: sh("q.bo", max_t * n * f4),
            qkv: sh("q.qkv", max_t * ch * f4),
            z: sh("q.z", max_t * vin * f4),
            beta: sh("q.beta", max_t * hp.ssm_vheads * f4),
            alpha: sh("q.alpha", max_t * hp.ssm_vheads * f4),
            gy: sh("q.gy", max_t * vin * f4),
            conv_out: sh("q.conv_out", (max_t + 64) * ch * f4),
            go: sh("q.go", (max_t + 64) * vin * f4),
            abc: sh("q.abc", max_t * 2 * hp.ssm_vheads * f4),
            gb: sh("q.gb", max_t * 2 * hp.ssm_vheads * f4),
            gck: sh(
                "q.gck",
                if max_t > GEMV_T {
                    max_t.div_ceil(64) * hp.ssm_vheads * GDN_GBLK * f4
                } else {
                    16
                },
            ),
            lgc: sh("q.lgc", max_t * (ne + 1) * f4),
            skpart: sh(
                "q.skpart",
                (max_t * PROMPT_SPLIT_VALUES)
                    .max(decode_rows * hd_all.max(hp.n_ff) * n / SPLIT_COLUMNS)
                    * f4,
            ),
            qf: sh("q.qf", max_t * nh * 2 * hd * f4),
            kr: sh("q.kr", max_t * nkv * hd * f4),
            vr: sh("q.vr", max_t * nkv * hd * f4),
            q: sh("q.q", max_t * nh * hd * f4),
            qh: sh("q.qh", (max_t + 64) * nh * hd * 2),
            iq: sh("q.iq", max_t * hp.idx_heads * hp.idx_dim * f4),
            iqo: sh("q.iqo", max_t * hp.idx_heads * hp.idx_dim * f4),
            ik: sh("q.ik", max_t * hp.idx_dim * f4),
            iscore: sh("q.iscore", max_t * (max_ctx / hp.kpool.max(1) + 1) * f4),
            keep: sh("q.keep", max_t * (max_ctx / hp.kpool.max(1) + 1)),
            lists: sh("q.lists", lists),
            apart: sh(
                "q.apart",
                decode_rows * nh * max_ctx.div_ceil(256) * (hd + 2) * f4,
            ),
            ao: sh("q.ao", max_t * nh * hd * f4),
            lg: sh("q.lg", max_t * ne * f4),
            sgl: sh("q.sgl", max_t * f4),
            sgate: sh("q.sgate", max_t * f4),
            ids: sh("q.ids", max_t * k * 4),
            wts: sh("q.wts", max_t * k * f4),
            mid: sh("q.mid", max_t * k * ff * f4),
            smid: sh("q.smid", max_t * hp.n_ff_shexp.max(hp.n_ff) * f4),
            pemb: sh("q.pemb", max_t * n * f4),
            pkey: sh("q.pkey", max_t * hd_all * f4),
            pval: sh("q.pval", max_t * n * f4),
            pgated: sh("q.pgated", max_t * hd_all * f4),
            pnorm: sh("q.pnorm", max_t * hd_all * f4),
            pgate: sh("q.pgate", max_t * hc * f4),
            rcnt: sh("q.rcnt", decode_rows * 4),
            xw: sh("q.xw", maxw * hd_all * f4),
            logits: sh("q.logits", 16),
            argmax: sh("q.argmax", maxw * 4),
            uni: sh("q.uni", maxw * 2 * 4),
            sdr: sh("q.sdr", maxw * 4),
            sacc: sh("q.sacc", maxw * 4),
            xa: sh(
                "q.xa",
                (max_t + SPARE_ROWS) * (nh * hd).max(hd_all).max(hp.n_ff) * 2,
            ),
            xg: sh("q.xg", (max_t * k + SPARE_ROWS) * n * 2),
            g_out: sh("q.g_out", max_t * k * ff * f4),
            u_out: sh("q.u_out", max_t * k * ff * f4),
            act_h: sh("q.act_h", (max_t * k + SPARE_ROWS) * ff * 2),
            yg: sh("q.yg", max_t * k * n * f4),
            xrows: sh("q.xrows", max_t * k * 4),
            inv: sh("q.inv", max_t * k * 4),
            tab: sh("q.tab", 3 * ne * 4),
            tl: sh("q.tl", ((max_t * k).div_ceil(16) + ne + 2) * 2 * 4),
            sh_g: sh("q.sh_g", max_t * hp.n_ff_shexp.max(hp.n_ff) * f4),
            sh_u: sh("q.sh_u", max_t * hp.n_ff_shexp.max(hp.n_ff) * f4),
            placeholder: sh("q.placeholder", 16),
        }
    }
}

/// The token ids io buffer (`Act::toks`): `PlanLoad::io(Io::Tokens)`.
fn ld_io(max_t: usize) -> BufRef {
    BufRef {
        id: konyok_ir::kernel::BufId::Io(Io::Tokens),
        off: 0,
        len: max_t as u64 * 4,
    }
}

/// The `Seq` parts of one layer, as state parts of the plan (`PlanLoad::state`). A kernel fills
/// the ones its block declares; the others are the 16-byte placeholder.
#[derive(Clone, Debug)]
pub(crate) struct Sq {
    /// GDN: the two conv history buffers `[K-1][ch]` (register `flip`: which is current).
    pub conv: (B, B),
    /// GDN: the delta-net state `[Hv][S][S]`.
    pub ssm: B,
    /// Attention: K and V caches `[ctx + 64][nkv][hd]` half.
    pub kc: B,
    pub vc: B,
    /// QSA: raw index keys `[ctx][D]` and pooled keys `[ctx / kpool + 1][D]` (f32).
    pub ikr: B,
    pub pk: B,
    /// PLE conv history `[(K-1) dil][hc n]`.
    pub ple_hist: B,
    /// Verify snapshots (S-q-9 `q_state` allocates them; `None` until then).
    pub sslot: Option<B>,
    pub qsave: Option<B>,
    pub hslot: B,
}

impl Sq {
    /// Every part the placeholder.
    pub fn none(a: &Act) -> Sq {
        let p = a.placeholder.clone();
        Sq {
            conv: (p.clone(), p.clone()),
            ssm: p.clone(),
            kc: p.clone(),
            vc: p.clone(),
            ikr: p.clone(),
            pk: p.clone(),
            ple_hist: p.clone(),
            sslot: None,
            qsave: None,
            hslot: p,
        }
    }
}

/// `EngineOpts` and the engine fields the fragments read.
#[derive(Clone, Debug)]
pub(crate) struct Knobs {
    /// `EngineOpts::mem_budget` (None: everything resident).
    pub mem_budget: Option<u64>,
    pub host_reserve: Option<u64>,
    pub max_wanted: Option<usize>,
    pub snapshots: Option<usize>,
    pub miss_skip: bool,
    /// Rows of a call a sequence can go back into ([`PlanLoad::undo_rows`]).
    pub undo_rows: usize,
    /// `Engine::tap_rows` (default 4).
    pub tap_rows: usize,
    pub max_t: usize,
    pub max_ctx: usize,
    /// `Ctx::tops` (Metal 4 tensor ops; false header-only).
    pub tops: bool,
}

impl Knobs {
    pub fn of(ld: &PlanLoad) -> Knobs {
        Knobs {
            mem_budget: None,
            host_reserve: None,
            max_wanted: None,
            snapshots: None,
            miss_skip: false,
            undo_rows: ld.undo_rows(),
            tap_rows: 4,
            max_t: ld.max_t(),
            max_ctx: ld.max_ctx(),
            tops: ld.tops(),
        }
    }
}

/// The q family's encoder: `mtl::Enc` and `Engine::pso` over a plan [`Encoder`].
#[allow(missing_debug_implementations)]
pub(crate) struct QEnc<'a> {
    pub e: &'a mut dyn Encoder,
}

const R_XI: &str = "q.xi";
/// Kept per sequence ([`crate::plan::device::SEQ_REG`]): `q_state` toggles it at the start of
/// every trunk call (the engine's toggle at the end of `forward_chunk_once`, one call earlier).
const R_FLIP: &str = "seq.q.flip";
const R_XA: &str = "q.xa_key";
const R_XA_EXT: &str = "q.xa_ext";

fn key_regs(k: Option<XaKey>) -> [u64; 6] {
    match k {
        None => [0; 6],
        Some((a, b, c, d, e)) => [1, a as u64, b as u64, c as u64, d as u64, e as u64],
    }
}

fn regs_key(r: &[u64; 6]) -> Option<XaKey> {
    (r[0] != 0).then(|| {
        (
            r[1] as usize,
            r[2] as usize,
            r[3] as usize,
            r[4] as usize,
            r[5] as usize,
        )
    })
}

impl<'a> QEnc<'a> {
    pub fn new(e: &'a mut dyn Encoder) -> QEnc<'a> {
        QEnc { e }
    }
    pub fn step(&self) -> &StepCx {
        self.e.step()
    }
    /// `Engine::pso`: an entry of the load-time library.
    pub fn pso(&mut self, entry: &str) -> Result<Pso> {
        self.e.pso(entry).map(Pso)
    }
    /// `Ctx::pso_src`: its own source, cached by entry.
    pub fn pso_src(&mut self, entry: &str, src: &str) -> Result<Pso> {
        self.e.pso_src(entry, src).map(Pso)
    }
    /// `Enc::dispatch` (a 0 in `grid`: no launch).
    pub fn dispatch(
        &mut self,
        name: &str,
        pso: &Pso,
        bufs: &[&B],
        info: &[u64],
        grid: (usize, usize, usize),
        threads: usize,
    ) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 || bufs.is_empty() {
            return;
        }
        let prefix = self.e.step().prefix;
        self.e.launch(Launch {
            name: format!("{prefix}{name}"),
            pso: pso.0,
            bufs: bufs.iter().map(|b| b.0).collect(),
            writes: wmask::q(name, bufs.len()),
            params: info.iter().copied().collect(),
            grid: [grid.0 as u32, grid.1 as u32, grid.2 as u32],
            threads: threads as u32,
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
    /// Host bytes into a shared buffer at encode time (`Buf::write`).
    pub fn write(&mut self, to: &B, bytes: &[u8]) -> Result<()> {
        self.e.write(to.0, bytes)
    }
    /// A host island (commit, run the job, continue).
    pub fn host(&mut self, job: HostJob) -> Result<()> {
        self.e.host(job)
    }
    /// Host work on the call's inputs before the device starts ([`Encoder::at_start`]).
    pub fn at_start(&mut self, uses: &[B], job: HostJob) -> Result<()> {
        let uses: Vec<_> = uses.iter().map(|buffer| buffer.0).collect();
        self.e.at_start(&uses, job)
    }
    /// `Engine::tap`: `<base>-<il>` (`il < 0`: `<base>`), `rows` rows of `ne0` floats of `b`.
    pub fn tap(&mut self, base: &str, il: i32, b: &B, ne0: usize, rows: usize) -> Result<()> {
        self.e.tap(base, il, b.0, ne0, rows)
    }
    /// Tests: run this fragment only.
    pub fn only(&self) -> Option<&str> {
        self.e.only()
    }
    /// Tests: [`Encoder::mute`] (launches dropped while `on`).
    pub fn mute(&mut self, on: bool) {
        self.e.mute(on);
    }
    /// `Engine::xi`: which of `act.xs` holds the residual.
    pub fn xi(&mut self) -> usize {
        (self.e.regs(R_XI)[0] & 1) as usize
    }
    pub fn set_xi(&mut self, v: usize) {
        self.e.regs(R_XI)[0] = (v & 1) as u64;
    }
    /// `Engine::flip`: which of the two GDN conv-history buffers holds the current history.
    pub fn flip(&mut self) -> bool {
        self.e.regs(R_FLIP)[0] != 0
    }
    pub fn set_flip(&mut self, v: bool) {
        self.e.regs(R_FLIP)[0] = u64::from(v);
    }
    /// `Engine::xa_key`: what `act.xa` holds.
    pub fn xa_key(&mut self) -> Option<XaKey> {
        regs_key(self.e.regs(R_XA))
    }
    pub fn set_xa_key(&mut self, k: Option<XaKey>) {
        *self.e.regs(R_XA) = key_regs(k);
    }
    /// `Engine::xa_ext`'s key (its buffer is always `act.xnh`).
    pub fn xa_ext(&mut self) -> Option<XaKey> {
        regs_key(self.e.regs(R_XA_EXT))
    }
    pub fn set_xa_ext(&mut self, k: Option<XaKey>) {
        *self.e.regs(R_XA_EXT) = key_regs(k);
    }
    pub fn take_xa_ext(&mut self) -> Option<XaKey> {
        let k = self.xa_ext();
        self.set_xa_ext(None);
        k
    }
}

/// The per-call values of the engine's loop (`forward_chunk_once`).
#[derive(Clone, Debug, Default)]
pub(crate) struct St {
    /// The layer (`il`; -1: the head).
    pub il: i32,
    /// Rows of this step (`nt`), first position (`pos0`).
    pub nt: usize,
    pub pos0: usize,
    /// The step is a call of several sequences: decode rows, however many.
    pub shared: bool,
    /// Its weights go through the matrix products of a prompt ([`PRODUCT_ROWS`]).
    pub products: bool,
}

impl St {
    /// The row count that picks the kernels of `rows` rows of this call: a row of a call of several
    /// sequences runs the kernels it runs alone, so there it is never past [`GEMV_T`].
    pub fn pick(&self, rows: usize) -> usize {
        if self.shared { rows.min(GEMV_T) } else { rows }
    }

    /// [`St::pick`] for a product with a weight, whose rows do not depend on each other. The matrix
    /// products round the activations to half precision: a row does not have the bits it has alone.
    pub fn product(&self, rows: usize) -> usize {
        if self.products { rows } else { self.pick(rows) }
    }

    /// [`St::product`] for the weights of the experts.
    pub fn expert_product(&self, rows: usize) -> usize {
        if rows >= EXPERT_PRODUCT_ROWS {
            self.product(rows)
        } else {
            self.pick(rows)
        }
    }

    /// Whether the rows of the call may share a kernel that reads a weight once for all of them.
    pub fn reads_once(&self) -> bool {
        self.shared && !self.products
    }
}

/// `rows` rows as groups of at most `most`: the first row and the rows of each.
pub(crate) fn row_groups(rows: usize, most: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows)
        .step_by(most)
        .map(move |first| (first, most.min(rows - first)))
}

/// What a fragment gets: P ([`Hp`]), the kernel's W (`l`), A ([`Act`]), the layer's state ([`Sq`]),
/// the knobs and the call ([`St`]).
#[derive(Clone, Debug)]
pub(crate) struct Cx<W> {
    pub hp: Hp,
    pub l: W,
    pub a: Act,
    pub s: Sq,
    pub k: Knobs,
    pub st: St,
}

/// A q kernel's load-time state: its context without the call.
#[derive(Clone, Debug)]
pub(crate) struct Pre<W>(pub Cx<W>);

impl<W: Clone + Send + Sync + 'static> Pre<W> {
    pub fn prep(self) -> Prep {
        Prep(Box::new(self))
    }
    /// The context of one call of the step `e` encodes.
    pub fn of(p: &Prep, e: &dyn Encoder) -> Result<Cx<W>> {
        let me =
            p.0.downcast_ref::<Pre<W>>()
                .ok_or_else(|| Error::Internal("q kernel: foreign Prep".into()))?;
        let mut c = me.0.clone();
        let s = e.step();
        c.st.nt = s.nt;
        c.st.pos0 = s.p0;
        c.st.shared = e.seqs().len() > 1;
        c.st.products = c.st.shared && c.k.tops && s.fast && s.nt >= PRODUCT_ROWS;
        Ok(c)
    }
}

/// Run `frags` in order (under [`Encoder::only`]: [`only_frag`]).
pub(crate) fn run<'a, W>(
    frags: &[Frag<Cx<W>, QEnc<'a>>],
    c: &mut Cx<W>,
    e: &mut QEnc<'a>,
) -> Result<()> {
    if let Some(only) = e.only().map(str::to_owned) {
        return only_frag(frags, c, e, &only);
    }
    for f in frags {
        (f.emit)(c, e)?;
    }
    Ok(())
}

/// Task FIX-qfrag-replay (S, after FIX-plan-tops): oracle (b) of one fragment ([`Encoder::only`]
/// = `only`, the M3 harness `m3::frag`).
fn only_frag<'a, W>(
    frags: &[Frag<Cx<W>, QEnc<'a>>],
    c: &mut Cx<W>,
    e: &mut QEnc<'a>,
    only: &str,
) -> Result<()> {
    if !frags.iter().any(|f| f.id == only) {
        return Ok(());
    }
    for f in frags {
        e.mute(f.id != only);
        let r = (f.emit)(c, e);
        if r.is_err() || f.id == only {
            e.mute(false);
            return r;
        }
    }
    e.mute(false);
    Ok(())
}

/// `b` from row `r0` of `row` bytes per row: the row-indexed scratch a seam hands to its
/// neighbours, for a focused sequence ([`per_seq`]).
pub(crate) fn from_row(b: &B, r0: usize, row: usize) -> B {
    let d = (r0 * row) as u64;
    B(BufRef {
        off: b.0.off + d,
        len: b.0.len.saturating_sub(d),
        ..b.0
    })
}

/// BAT-06 ( §2): `f` over the call's sequences, the q family's form of
/// [`konyok_ir::kernel::per_seq`]. One sequence (every M3 call): `f` once on a copy of `c`,
/// unfocused, so the launch list does not change. Several: once per sequence, focused
/// ([`Encoder::focus`]: its `nt` / `p0` in `c.st`, its slot's state and registers), with
/// `at(c, r0)` moving the seam's row-indexed scratch to the sequence's first row `r0` (the q
/// family keeps activations in shared scratch, which the encoder does not shift; scratch used
/// only inside the seam is reused from row 0). The call register `xi` is carried into each
/// focused run and back; the `xa` cache keys (`xa_key`, `xa_ext`) are dropped around the focused
/// runs, since `act.xa` then holds another sequence's rows. `flip` and the pending rollback stay
/// the slot's.
pub(crate) fn per_seq<C: Clone + Call>(
    c: &C,
    e: &mut dyn Encoder,
    at: &dyn Fn(&mut C, usize),
    f: &mut dyn FnMut(&mut C, &mut QEnc<'_>) -> Result<()>,
) -> Result<()> {
    let r0s: Vec<usize> = e.seqs().iter().map(|s| s.rows.start).collect();
    if r0s.len() <= 1 {
        let mut c = c.clone();
        return f(&mut c, &mut QEnc::new(e));
    }
    let xi = QEnc::new(&mut *e).xi();
    let mut out: Option<usize> = None;
    for (i, r0) in r0s.into_iter().enumerate() {
        e.focus(Some(i))?;
        let r = match span(c, &mut *e, xi, r0, at, f) {
            Ok(x) if out.is_some_and(|o| o != x) => Err(Error::Internal(format!(
                "q per_seq: sequence {i} leaves xi {x}, the one before {out:?}"
            ))),
            r => r,
        };
        match r {
            Ok(x) => out = Some(x),
            Err(err) => {
                let _ = e.focus(None);
                return Err(err);
            }
        }
    }
    e.focus(None)?;
    let mut q = QEnc::new(e);
    q.set_xi(out.unwrap_or(xi));
    q.set_xa_key(None);
    q.set_xa_ext(None);
    Ok(())
}

/// A context with the call's values ([`St`]): what [`per_seq`] sets per sequence.
pub(crate) trait Call {
    fn st(&mut self) -> &mut St;
}

impl<W> Call for Cx<W> {
    fn st(&mut self) -> &mut St {
        &mut self.st
    }
}

/// One focused run of [`per_seq`]: the `xi` it leaves.
fn span<C: Clone + Call>(
    c: &C,
    e: &mut dyn Encoder,
    xi: usize,
    r0: usize,
    at: &dyn Fn(&mut C, usize),
    f: &mut dyn FnMut(&mut C, &mut QEnc<'_>) -> Result<()>,
) -> Result<usize> {
    let mut c = c.clone();
    let st = c.st();
    st.nt = e.step().nt;
    st.pos0 = e.step().p0;
    at(&mut c, r0);
    let mut q = QEnc::new(e);
    q.set_xi(xi);
    q.set_xa_key(None);
    q.set_xa_ext(None);
    f(&mut c, &mut q)?;
    Ok(q.xi())
}

/// The trunk's row-indexed hand-over between kernels: `cur` (a mixer's input `[T][n]`) and `bo`
/// (its output `[T][n]`) from row `r0` ([`per_seq`]'s `at` of the attention and GDN seams).
pub(crate) fn at_mixer<W>(c: &mut Cx<W>, r0: usize) {
    let row = c.hp.n_embd * 4;
    c.a.cur = from_row(&c.a.cur, r0, row);
    c.a.bo = from_row(&c.a.bo, r0, row);
}

/// A q plan kernel: pattern, guard, prepare and emit of one seam.
pub(crate) struct QK {
    pub id: &'static str,
    pub decl: &'static KernelDecl,
    pub guard: fn(&Match, &SelectCx<'_>) -> bool,
    pub prepare: fn(&Match, &mut LoadCx<'_>) -> Result<Prep>,
    pub emit: fn(&Match, &Prep, &mut dyn Encoder) -> Result<()>,
}

impl std::fmt::Debug for QK {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QK({})", self.id)
    }
}

/// The declaration of a q kernel (Metal, exact).
pub(crate) const fn decl(pat: &'static Pat, rank: i32) -> KernelDecl {
    KernelDecl {
        pat,
        backend: Backend::Metal,
        formats: &[],
        numerics: Numerics::Exact,
        rank,
        lifted: false,
    }
}

impl Plugin for QK {
    fn id(&self) -> &'static str {
        self.id
    }
}

impl Kernel for QK {
    fn decl(&self) -> &'static KernelDecl {
        self.decl
    }
    fn guard(&self, m: &Match, cx: &SelectCx<'_>) -> bool {
        cx.backend == Backend::Metal && family(cx.g) && (self.guard)(m, cx)
    }
    fn call_rows(&self) -> usize {
        CALL_ROWS
    }
    fn prepare(&self, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
        (self.prepare)(m, ld)
    }
    fn run(&self, _m: &Match, _p: &Prep, _cx: &mut RunCx<'_, '_>) -> Result<Ran> {
        Err(Error::Unsupported(format!(
            "{}: plan executor only",
            self.id
        )))
    }
    fn emit(&self, m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
        (self.emit)(m, p, e)
    }
}

/// The q family: the graph mixes its streams with low-rank hyper-connections
/// (`hc_mix kind: lowrank`); ds (`sinkhorn`) and hy (`indep`) have their own seams.
pub(crate) fn family(g: &Graph) -> bool {
    g.nodes.iter().any(|n| {
        n.op == "hc_mix"
            && match n.attrs.get("kind") {
                Some(AttrVal::Lit(s)) => s == "lowrank",
                Some(AttrVal::Val(v)) => v.as_str() == Some("lowrank"),
                None => false,
            }
    })
}

/// The node bound as `bind` in `m`.
pub(crate) fn bound(m: &Match, bind: &str) -> Result<NodeId> {
    m.nodes
        .iter()
        .find(|n| n.bind == bind)
        .map(|n| n.id)
        .ok_or_else(|| Error::Internal(format!("q kernel: no node bound as {bind:?}")))
}

/// The plan load of a load context.
pub(crate) fn plan_load<'x>(ld: &'x mut LoadCx<'_>) -> Result<&'x mut PlanLoad> {
    ld.x.downcast_mut::<PlanLoad>()
        .ok_or_else(|| Error::Internal("q kernel outside the plan executor".into()))
}

/// The layer of node `n` (0 for a graph-level node).
pub(crate) fn layer(g: &Graph, n: NodeId) -> usize {
    g.nodes.get(n as usize).and_then(|x| x.layer).unwrap_or(0) as usize
}

/// The node's name (`FlatNode::id`).
pub(crate) fn name(g: &Graph, n: NodeId) -> &str {
    g.nodes.get(n as usize).map_or("", |x| x.name.as_str())
}

/// The q library's formats: the engine's `add` (one GEMV per format).
pub(crate) fn add_fmt(ld: &mut PlanLoad, w: &Wt) {
    if let Some(f) = w.fmt {
        let l = &mut ld.fmts("q").gemv;
        if !l.iter().any(|x| x.tag() == f.tag()) {
            l.push(f);
        }
    }
}

/// The file tensor behind a weight table entry: (source, name).
pub(crate) fn file_of(ld: &PlanLoad, w: &Wt) -> Option<(String, String)> {
    let konyok_ir::kernel::BufId::W(i) = w.buf.0.id else {
        return None;
    };
    match &ld.0.table.get(i as usize)?.0 {
        Entry::File { src, name } | Entry::Rows { src, name } | Entry::F32 { src, name } => {
            Some((src.clone(), name.clone()))
        }
        Entry::Made { .. } => None,
    }
}

/// Rows `r0..r0 + n` of `w` (a split of a fused tensor): a view (`rows_wt` without a copy).
pub(crate) fn rows_view(w: &Wt, r0: usize, n: usize) -> Wt {
    Wt {
        buf: w.buf.at(r0 * w.rb, n * w.rb),
        rows: n,
        ..w.clone()
    }
}

/// What a derived weight is made of: the converter (F-q-04 `q_derive`) over the source rows.
pub(crate) type Conv = fn(ty: u32, rows: &[u8], k: usize, n: usize) -> Result<Vec<u8>>;

/// A weight converted at load (`ld.derived`, cached by `key`): `n` rows from row `r0` of `w`'s file
/// tensor, `conv` makes `(ty, k, n)` from them. Header only (the source has no bytes) the entry
/// has no bytes either, so `prepare` runs on a header.
pub(crate) fn derive(
    ld: &mut PlanLoad,
    key: &str,
    w: &Wt,
    r0: usize,
    n: usize,
    out: (u32, usize),
    conv: Conv,
) -> Result<Wt> {
    let (src_id, name) = file_of(ld, w)
        .ok_or_else(|| Error::Internal(format!("q derive {key}: not a file weight")))?;
    if src_id != "main" {
        return Err(Error::Unsupported(format!(
            "q derive {key}: source {src_id:?} (derived weights come from the main file)"
        )));
    }
    let (ty, rb, k) = (w.ty, w.rb, w.k);
    let (oty, ok) = out;
    ld.derived(key, &mut |src| {
        let raw = src.tensor(&name)?;
        let bytes = if raw.bytes.is_empty() {
            Vec::new()
        } else {
            let lo = w.buf.0.off as usize + r0 * rb;
            let rows =
                raw.bytes.as_slice().get(lo..lo + n * rb).ok_or_else(|| {
                    Error::Format(format!("{name}: rows {r0}+{n} past the tensor"))
                })?;
            conv(ty, rows, k, n)?
        };
        Ok((bytes, oty, ok, n))
    })
}

/// `rows_wt`: rows `r0..r0 + n` of `w` as a device weight: a view when the format has a GEMV (and
/// `q8` does not ask for Q8_0), else a Q8_0 copy (`q_derive::to_q8`).
pub(crate) fn rows_wt(
    ld: &mut PlanLoad,
    key: &str,
    w: &Wt,
    r0: usize,
    n: usize,
    q8: bool,
) -> Result<Wt> {
    if w.ty == Q8_0 || (!q8 && Fmt::of_ggml(w.ty).is_some()) {
        return Ok(rows_view(w, r0, n));
    }
    let k = w.k;
    let d = derive(ld, key, w, r0, n, (Q8_0, k), super::q_derive::to_q8)?;
    Ok(Wt {
        fmt: Fmt::of_ggml(Q8_0),
        ty: Q8_0,
        k,
        rows: n,
        n_expert: 1,
        rb: k / 32 * 34,
        ..d
    })
}

/// `f32_wt(rows_f32(..))`: rows `r0..r0 + n` of `w` decoded to F32 (`q_derive::to_f32`).
pub(crate) fn f32_rows(ld: &mut PlanLoad, key: &str, w: &Wt, r0: usize, n: usize) -> Result<Wt> {
    if w.ty == F32 {
        return Ok(rows_view(w, r0, n));
    }
    let k = w.k;
    let d = derive(ld, key, w, r0, n, (F32, k), super::q_derive::to_f32)?;
    Ok(Wt {
        fmt: Fmt::of_ggml(F32),
        ty: F32,
        k,
        rows: n,
        n_expert: 1,
        rb: k * 4,
        ..d
    })
}

/// `cat`: two F32 weights over the same input in one buffer (rows of `a`, then of `b`; prefill:
/// one GEMM instead of two). `None` unless both are F32 file weights of one width.
pub(crate) fn cat2(ld: &mut PlanLoad, key: &str, a: &Wt, b: &Wt) -> Result<Option<Wt>> {
    if a.ty != F32 || b.ty != F32 || a.k != b.k {
        return Ok(None);
    }
    let (Some(fa), Some(fb_)) = (file_of(ld, a), file_of(ld, b)) else {
        return Ok(None);
    };
    if fa.0 != "main" || fb_.0 != "main" {
        return Ok(None);
    }
    let (ra, rb) = (
        (a.buf.0.off as usize, a.rows * a.rb),
        (b.buf.0.off as usize, b.rows * b.rb),
    );
    let (k, rows) = (a.k, a.rows + b.rows);
    let d = ld.derived(key, &mut |src| {
        let (ta, tb) = (src.tensor(&fa.1)?, src.tensor(&fb_.1)?);
        if ta.bytes.is_empty() || tb.bytes.is_empty() {
            return Ok((Vec::new(), F32, k, rows));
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
        Ok((v, F32, k, rows))
    })?;
    Ok(Some(d))
}

/// The weight at slot `slot` of the node bound as `bind`; its format joins the library ([`matrix`]).
pub(crate) fn wt(ld: &mut PlanLoad, m: &Match, bind: &str, slot: &str) -> Result<Wt> {
    let w = ld.wt(bound(m, bind)?, slot)?;
    matrix(ld, &w)?;
    Ok(w)
}

/// [`add_fmt`] of a weight the products read as it is stored: a format without a kernel is refused here, when the
/// model is loaded.
pub(crate) fn matrix(load: &mut PlanLoad, weight: &Wt) -> Result<()> {
    if weight.fmt.is_none() {
        return Err(super::shared_matmul::no_kernel(load, weight));
    }
    add_fmt(load, weight);
    Ok(())
}

/// A vector weight the kernels read as f32 (`b` / `f32b`).
pub(crate) fn vec(ld: &mut PlanLoad, m: &Match, bind: &str, slot: &str) -> Result<B> {
    ld.vec(bound(m, bind)?, slot)
}

/// The hyper-connection mixer of node `mix` (`hc_of`): Q8_0 down / up (`KONYOK_Q4X_HC_NATIVE=1`: as
/// stored when they have a GEMV), the inject rows as F32 (the fused `<s>_down_inject`: rows
/// `hc_lr..`), the norm as f32; `up_il` only with tensor ops (prefill GEMM epilogue).
pub(crate) fn hc_w(ld: &mut PlanLoad, hp: &Hp, mix: NodeId, inj: bool) -> Result<HcW> {
    let hc_q8 = std::env::var("KONYOK_Q4X_HC_NATIVE").map_or(true, |v| v == "0");
    let key = |s: &str| format!("q.hc.{mix}.{s}");
    let up0 = ld.wt(mix, "up")?;
    let up = rows_wt(ld, &key("up"), &up0, 0, up0.rows, hc_q8)?;
    let down0 = ld.wt(mix, "down")?;
    let fused = down0.rows == hp.hc_lr + hp.hc;
    let (down, inject) = if fused {
        let down = rows_wt(ld, &key("down"), &down0, 0, hp.hc_lr, hc_q8)?;
        let inject = if inj {
            Some(f32_rows(ld, &key("inject"), &down0, hp.hc_lr, hp.hc)?)
        } else {
            None
        };
        (down, inject)
    } else {
        let down = rows_wt(ld, &key("down"), &down0, 0, down0.rows, hc_q8)?;
        let inject = match (inj, ld.wt_opt(mix, "inject")?) {
            (true, Some(w)) => Some(f32_rows(ld, &key("inject"), &w, 0, w.rows)?),
            _ => None,
        };
        (down, inject)
    };
    let up_il = if ld.tops()
        && std::env::var("KONYOK_Q4X_NO_UPMIX_GEMM").map_or(true, |v| v == "0")
        && up.ty == Q8_0
        && up.rows.is_multiple_of(hp.hc)
    {
        let d = derive(
            ld,
            &key("up_il"),
            &up0,
            0,
            up.rows,
            (Q8_0, up.k),
            super::q_derive::interleave4,
        )?;
        Some(Wt {
            buf: d.buf,
            ..up.clone()
        })
    } else {
        None
    };
    add_fmt(ld, &down);
    add_fmt(ld, &up);
    if let Some(i) = &inject {
        add_fmt(ld, i);
    }
    Ok(HcW {
        norm: ld.vec(mix, "norm")?,
        down,
        up,
        inject,
        up_il,
    })
}

/// The `Seq` parts of state `st` (`Graph::states` index) as the engine allocates them: `parts` of
/// (per context token, fixed) bytes.
pub(crate) fn state_parts(
    ld: &mut PlanLoad,
    st: Option<u32>,
    parts: &[(u64, u64)],
) -> Result<Vec<B>> {
    let st =
        st.ok_or_else(|| Error::Internal("q kernel: the block's state is not bound".into()))?;
    Ok(parts
        .iter()
        .enumerate()
        .map(|(i, &(per, fixed))| ld.state(st, i as u8, per, fixed))
        .collect())
}

/// What the fixed tails of parts of state `st` hold ([`PlanLoad::tail`]).
pub(crate) fn tails(load: &mut PlanLoad, st: Option<u32>, parts: &[(u8, Tail)]) {
    for &(part, tail) in parts {
        if let Some(st) = st {
            load.tail(st, part, tail);
        }
    }
}

/// The prologue tables of the seam tests: `f` over `nt` in `1..=max` as `(nt, f(nt))`.
pub(crate) fn table<T>(max: usize, f: impl Fn(usize) -> T) -> Vec<(usize, T)> {
    (1..=max).map(|nt| (nt, f(nt))).collect()
}

/// A node's op, for guards.
pub(crate) fn op_of(g: &Graph, n: NodeId) -> &'static str {
    g.nodes.get(n as usize).map_or("", |x| x.op)
}

/// An attr that is a plain value.
pub(crate) fn attr_val<'g>(g: &'g Graph, n: NodeId, k: &str) -> Option<&'g Val> {
    match g.nodes.get(n as usize)?.attrs.get(k)? {
        AttrVal::Val(v) => Some(v),
        AttrVal::Lit(_) => None,
    }
}

/// BAT-06: [`per_seq`] on an encoder twin with several sequences ( §2).
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::plan::device::class_of;
    use konyok_ir::kernel::{BufId, HostJob, PsoId};
    use konyok_ir::ty::SeqRows;
    use std::collections::HashMap;

    /// Records launches as text; under focus: the sequence's step and the slot's registers, a
    /// `State` reference tagged with the slot (unfocused: `solo`).
    struct Twin {
        call: StepCx,
        step: StepCx,
        seqs: Vec<SeqRows>,
        focus: Option<usize>,
        solo: usize,
        regs: HashMap<(Option<usize>, &'static str), [u64; 6]>,
        out: Vec<String>,
    }

    fn step(nt: usize, p0: usize) -> StepCx {
        StepCx {
            class: class_of(nt, false),
            nt,
            p0,
            max_t: 64,
            max_ctx: 4096,
            want: Default::default(),
            sampling: Default::default(),
            drafts: false,
            fast: false,
            pipe: None,
            prefix: "",
        }
    }

    impl Twin {
        fn new(nt: usize, p0: usize, seqs: Vec<SeqRows>, solo: usize) -> Twin {
            Twin {
                call: step(nt, p0),
                step: step(nt, p0),
                seqs,
                focus: None,
                solo,
                regs: HashMap::new(),
                out: Vec::new(),
            }
        }
        fn slot(&self) -> usize {
            self.focus.map_or(self.solo, |i| self.seqs[i].slot)
        }
    }

    impl Encoder for Twin {
        fn step(&self) -> &StepCx {
            &self.step
        }
        fn pso(&mut self, _entry: &str) -> Result<PsoId> {
            Ok(0)
        }
        fn pso_src(&mut self, _entry: &str, _src: &str) -> Result<PsoId> {
            Ok(0)
        }
        fn launch(&mut self, l: Launch) {
            let slot = self.slot();
            let bufs: Vec<String> = l
                .bufs
                .iter()
                .map(|b| match b.id {
                    BufId::State(s, p) => format!("st{s}.{p}@{slot}+{}", b.off),
                    _ => format!("{:?}+{}", b.id, b.off),
                })
                .collect();
            self.out
                .push(format!("{} {:?} {}", l.name, l.params, bufs.join(" ")));
        }
        fn write(&mut self, _to: BufRef, _bytes: &[u8]) -> Result<()> {
            Ok(())
        }
        fn commit(&mut self) {}
        fn barrier(&mut self) {}
        fn wait(&mut self, _ev: u8, _v: u64) {}
        fn signal(&mut self, _ev: u8, _v: u64) {}
        fn host(&mut self, _job: HostJob) -> Result<()> {
            Ok(())
        }
        fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
            let slot = self.focus.map(|i| self.seqs[i].slot);
            self.regs.entry((slot, key)).or_insert([0; 6])
        }
        fn tap(&mut self, _: &str, _: i32, _: BufRef, _: usize, _: usize) -> Result<()> {
            Ok(())
        }
        fn seqs(&self) -> &[SeqRows] {
            &self.seqs
        }
        fn focus(&mut self, i: Option<usize>) -> Result<()> {
            match i {
                None => {
                    self.focus = None;
                    self.step = self.call.clone();
                }
                Some(i) => {
                    let s = &self.seqs[i];
                    self.step = step(s.rows.len(), s.pos0);
                    self.focus = Some(i);
                }
            }
            Ok(())
        }
    }

    /// A seam's context: the call and two row-indexed scratch buffers.
    #[derive(Clone)]
    struct T {
        st: St,
        cur: B,
        bo: B,
    }

    impl Call for T {
        fn st(&mut self) -> &mut St {
            &mut self.st
        }
    }

    const ROW: usize = 16;

    fn scratch(id: u32) -> B {
        B(BufRef {
            id: BufId::Scratch(id),
            off: 0,
            len: 64 * ROW as u64,
        })
    }

    fn t() -> T {
        T {
            st: St::default(),
            cur: scratch(1),
            bo: scratch(2),
        }
    }

    fn at(c: &mut T, r0: usize) {
        c.cur = from_row(&c.cur, r0, ROW);
        c.bo = from_row(&c.bo, r0, ROW);
    }

    /// A sequence-dependent fragment: reads `nt`, `pos0`, `xi`, the slot's state and pending
    /// rollback; flips `xi`.
    fn frag(c: &mut T, e: &mut QEnc<'_>) -> Result<()> {
        let st = B(BufRef {
            id: BufId::State(7, 0),
            off: 0,
            len: 256,
        });
        let rb = e.e.regs("q.rb")[0];
        if rb > 0 {
            e.dispatch("rb", &Pso(0), &[&st], &[rb], (1, 1, 1), 32);
        }
        let xi = e.xi();
        let key = e.xa_key().is_some();
        e.dispatch(
            "mix",
            &Pso(0),
            &[&c.cur, &st, &c.bo],
            &[c.st.nt as u64, c.st.pos0 as u64, xi as u64, u64::from(key)],
            (1, c.st.nt, 1),
            32,
        );
        e.set_xi(1 - xi);
        Ok(())
    }

    fn seq(rows: std::ops::Range<usize>, pos0: usize, slot: usize) -> SeqRows {
        SeqRows {
            rows,
            pos0,
            slot,
            shift: 0,
        }
    }

    /// The solo run of one sequence: the same fragment, its rows from row 0 of its own call.
    fn solo(
        nt: usize,
        p0: usize,
        slot: usize,
        xi: usize,
        r0: usize,
        key: Option<XaKey>,
    ) -> Vec<String> {
        let mut e = Twin::new(nt, p0, Vec::new(), slot);
        let mut c = t();
        c.st.nt = nt;
        c.st.pos0 = p0;
        at(&mut c, r0);
        let mut q = QEnc::new(&mut e);
        q.set_xi(xi);
        q.set_xa_key(key);
        frag(&mut c, &mut q).unwrap();
        e.out
    }

    #[test]
    fn one_sequence_is_the_plain_emit() {
        for seqs in [Vec::new(), vec![seq(0..3, 10, 0)]] {
            let mut e = Twin::new(3, 10, seqs, 0);
            let mut q = QEnc::new(&mut e);
            q.set_xi(1);
            q.set_xa_key(Some((1, 2, 3, 4, 5)));
            let mut c = t();
            c.st.nt = 3;
            c.st.pos0 = 10;
            per_seq(&c, &mut e, &at, &mut frag).unwrap();
            assert_eq!(e.out, solo(3, 10, 0, 1, 0, Some((1, 2, 3, 4, 5))));
            let mut q = QEnc::new(&mut e);
            assert_eq!((q.xi(), q.xa_key()), (0, Some((1, 2, 3, 4, 5))));
        }
    }

    #[test]
    fn each_sequence_as_alone() {
        let seqs = vec![seq(0..3, 10, 2), seq(3..4, 50, 0), seq(4..6, 7, 5)];
        let mut e = Twin::new(6, 0, seqs, 0);
        let mut q = QEnc::new(&mut e);
        q.set_xi(1);
        q.set_xa_key(Some((1, 2, 3, 4, 5)));
        e.focus(Some(2)).unwrap();
        e.regs("q.rb")[0] = 2;
        e.focus(None).unwrap();
        per_seq(&t(), &mut e, &at, &mut frag).unwrap();
        let mut want = solo(3, 10, 2, 1, 0, None);
        want.extend(solo(1, 50, 0, 1, 3, None));
        let mut last = Twin::new(2, 7, Vec::new(), 5);
        last.regs.insert((None, "q.rb"), [2, 0, 0, 0, 0, 0]);
        let mut c = t();
        c.st.nt = 2;
        c.st.pos0 = 7;
        at(&mut c, 4);
        let mut q = QEnc::new(&mut last);
        q.set_xi(1);
        frag(&mut c, &mut q).unwrap();
        want.extend(last.out);
        assert_eq!(e.out, want);
        assert_eq!((e.step.nt, e.focus), (6, None));
        let mut q = QEnc::new(&mut e);
        assert_eq!((q.xi(), q.xa_key(), q.xa_ext()), (0, None, None));
    }

    #[test]
    fn an_error_unfocuses() {
        let mut e = Twin::new(4, 0, vec![seq(0..2, 0, 0), seq(2..4, 0, 1)], 0);
        let mut n = 0;
        let r = per_seq(&t(), &mut e, &at, &mut |c, q| {
            n += 1;
            if n == 2 {
                return Err(Error::Internal("boom".into()));
            }
            frag(c, q)
        });
        assert!(r.is_err());
        assert_eq!((e.focus, e.step.nt, e.out.len()), (None, 4, 1));
    }

    #[test]
    fn rows_from_row() {
        let b = from_row(&scratch(3), 5, ROW);
        assert_eq!((b.0.off, b.0.len), (5 * ROW as u64, 59 * ROW as u64));
    }
}
