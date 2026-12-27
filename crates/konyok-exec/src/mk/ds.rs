// SPDX-License-Identifier: Apache-2.0

//! Task S-ds-0 (S, T-S): the ds family of plan kernels (DeepSeek V4.1, `ds:metal/mod.rs` at
//! `4c1df10`). What every `mk/ds_*.rs` kernel and fragment shares:
//!
//! - the engine's small items: [`Src`] (`161–166`), the batch consts (`169–172`), [`fb`],
//!   [`rope_words`] (`28–34`) over a copy of `ds:rope.rs`'s [`Rope`];
//! - [`Hp`]: the engine's `Hparams` names, read from the MDF's hparams;
//! - [`Knobs`]: the engine's knob fields (`285–351`) and their env reads (`758–780`; rule 7:
//!   they stay env reads, M6 converts them);
//! - [`Act`]: the engine's `Act` (`93–157`) as buffer references; [`act_size`] its sizes
//!   (`635–689`); a kernel's `prepare` fills the fields it uses ([`Act::val`],
//!   [`Act::scratch`], [`Act::io`]), every other field is [`unset`];
//! - the sequence state parts ([`SeqPart`], `Seq` `175–181`, allocation `690–703`);
//! - [`DsEnc`], the family's wrapper over `&mut dyn Encoder` (`Enc::dispatch` and friends with
//!   the ds write mask and `StepCx.prefix`);
//! - [`Cx`], the context every ds fragment takes, and [`ds_kernels!`], the registration of a
//!   plan kernel (`emit` = prologue + fragments, honouring `Encoder::only`).
//!
//! Substitution table of the ds fragments (T-M;  §3): `self.ctx.pso(` →
//! `e.pso(`, `self.ctx.pso_src(` → `e.pso_src(`, `self.act.` → `c.a.`, `self.layers[il]` →
//! `c.l`, `hp.` / `self.m.hp.` → `c.hp.`, `self.<knob>` → `c.k.<knob>`, `self.tap(taps, e,` →
//! `e.tap(`, `self.mm(e,` → `ds_mm::mm(c, e,`, `self.gemv(e,` → `ds_mm::gemv(c, e,`,
//! `self.mm_grouped(e,` → `ds_mm::mm_grouped(c, e,`, `self.glu(e,` → `ds_glu1::glu(c, e,`,
//! `self.moe_prefill(e,` → `ds_moe_pre::moe_prefill(c, e,`, loop-carried locals →
//! `c.st.<name>`. `Buf::len` is `B::len()`; `msl::NSG` is `crate::metal::fmt::NSG`.

#![allow(dead_code)]

use super::shared_ds::{required, required_count, required_number, shape_hparams};
use crate::plan::cx::{B, PlanLoad, Pso, Wt};
use crate::plan::state::Tail;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{BufId, BufRef, Encoder, HostJob, Io, LoadCx, StepCx};
use konyok_ir::{Graph, Node, NodeId, ValId};
use konyok_mdf::resolved::{AttrVal, Val};
use std::sync::Arc;

pub fn fb(v: f32) -> u64 {
    u64::from(v.to_bits())
}

/// One layer's RoPE parameters (`ds:rope.rs` `Rope`, `Rope::new`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rope {
    pub n_dims: usize,
    pub base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    /// Cancels YaRN's magnitude scaling.
    pub attn_factor: f32,
    pub corr: [f32; 2],
}

fn corr_dim(n_dims: usize, n_ctx_orig: i32, n_rot: f32, base: f32) -> f32 {
    n_dims as f32 * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

impl Rope {
    pub fn new(
        n_dims: usize,
        n_ctx_orig: i32,
        base: f32,
        freq_scale: f32,
        ext_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Rope {
        let attn_factor = if ext_factor == 0.0 {
            1.0
        } else {
            1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln())
        };
        let start = corr_dim(n_dims, n_ctx_orig, beta_fast, base).floor();
        let end = corr_dim(n_dims, n_ctx_orig, beta_slow, base).ceil();
        Rope {
            n_dims,
            base,
            freq_scale,
            ext_factor,
            attn_factor,
            corr: [start.max(0.0), end.min((n_dims - 1) as f32)],
        }
    }
}

pub fn rope_words(r: &Rope) -> [u64; 7] {
    [
        fb(r.base),
        fb(r.freq_scale),
        fb(r.ext_factor),
        fb(r.attn_factor),
        fb(r.corr[0]),
        fb(r.corr[1]),
        r.n_dims as u64,
    ]
}

/// Activation layout of a matmul input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    /// rows of `xs` floats; with `grp` (rows per group, values per group) row tile r reads group r / g0.
    Rows { xs: usize, grp: (usize, usize) },
    /// group-major `[g][N][gk]` (the grouped prefill output of wo_a).
    GroupMajor { gk: usize },
}

/// Largest batch the GEMVs take (weights re-read per token); larger batches run the GEMMs.
pub const GEMV_T: usize = 8;
/// Largest batch of the split-key decode attention (a verify chunk runs the kernel of decode),
/// and its most chunks.
pub const ATTN_FD_T: usize = GEMV_T;
pub const ATTN_SPLIT_MAX: usize = 64;
/// Uniform slots of device sampling (pipelined steps per decode stretch).
pub const UNI_MAX: usize = 4096;

/// The engine's `Hparams` (without the Engram token map, which only the Engram kernel reads:
/// [`token_map`]), from the MDF's hparams (`models/deepseek41.mdf.yaml`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Hp {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub q_lora: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub n_vocab: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub eps: f32,
    pub hc: usize,
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub n_swa: usize,
    pub ratios: Vec<u32>,
    pub kv_src: Vec<i32>,
    pub topk_src: Vec<i32>,
    pub cand_src: i32,
    pub cand_topk_blocks: usize,
    pub cand_bs: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub rope_base: f32,
    pub comp_rope_base: f32,
    pub freq_scale: f32,
    pub n_ctx_orig: i32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub ext_factor: f32,
    pub w_scale: f32,
    pub w_norm: bool,
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
    pub engram_layers: Vec<usize>,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_n_cols: usize,
    pub ple_mult: Vec<u64>,
    pub ple_offs: Vec<u32>,
    pub ple_primes: Vec<u32>,
    pub engram_pad_id: usize,
}

fn hv<'a>(ld: &'a PlanLoad, k: &str) -> Result<&'a Val> {
    required(ld, "ds", k)
}

fn hu(ld: &PlanLoad, k: &str) -> Result<usize> {
    required_count(ld, "ds", k)
}

fn hi(ld: &PlanLoad, k: &str) -> Result<i64> {
    hv(ld, k)?
        .as_i64()
        .ok_or_else(|| Error::Format(format!("ds: hparam {k}: not an integer")))
}

fn hf(ld: &PlanLoad, k: &str) -> Result<f32> {
    required_number(ld, "ds", k)
}

fn hl(ld: &PlanLoad, k: &str) -> Result<Vec<Val>> {
    match ld.hp(k) {
        None => Ok(Vec::new()),
        Some(v) => v
            .as_list()
            .map(<[Val]>::to_vec)
            .ok_or_else(|| Error::Format(format!("ds: hparam {k}: not a list"))),
    }
}

fn hlu(ld: &PlanLoad, k: &str) -> Result<Vec<u64>> {
    hl(ld, k)?
        .iter()
        .map(|v| {
            v.as_i64()
                .and_then(|x| u64::try_from(x).ok())
                .ok_or_else(|| Error::Format(format!("ds: hparam {k}: element")))
        })
        .collect()
}

fn hlf(ld: &PlanLoad, k: &str) -> Result<Vec<f32>> {
    hl(ld, k)?
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|x| x as f32)
                .ok_or_else(|| Error::Format(format!("ds: hparam {k}: element")))
        })
        .collect()
}

/// The last entry of `list` at or below `il` (the MDF's `last_le`), else -1.
pub fn last_le(list: &[u64], il: usize) -> i32 {
    list.iter()
        .filter(|&&l| l <= il as u64)
        .max()
        .map_or(-1, |&l| l as i32)
}

impl Hp {
    /// The engine's `Hparams::from_gguf` on the resolved hparams (names of the MDF).
    pub fn of(ld: &PlanLoad) -> Result<Hp> {
        let n_layer = hu(ld, "n_layer")?;
        let ratios: Vec<u32> = hlu(ld, "ratios")?.iter().map(|&r| r as u32).collect();
        let (kvl, ixl) = (hlu(ld, "kvl")?, hlu(ld, "ixl")?);
        let (mut kv_src, mut topk_src) = (vec![-1i32; n_layer], vec![-1i32; n_layer]);
        for il in 0..n_layer {
            if ratios.get(il).copied().unwrap_or(0) != 0 {
                kv_src[il] = last_le(&kvl, il);
                topk_src[il] = last_le(&ixl, il);
            }
        }
        let cand_src = hi(ld, "cand_src")? as i32;
        let (cand_topk_blocks, cand_bs) = if cand_src >= 0 {
            (hu(ld, "cand_blocks")?, hu(ld, "cand_bs")?)
        } else {
            (0, 1)
        };
        let yarn = hv(ld, "rope_type")?.as_str() == Some("yarn");
        let ngram = hu(ld, "ng")?;
        let hpn = hu(ld, "hpn")?;
        let shape = shape_hparams(ld, "ds")?;
        let hp = Hp {
            ratios,
            kv_src,
            topk_src,
            cand_src,
            cand_topk_blocks,
            cand_bs,
            idx_heads: hu(ld, "idx_heads")?,
            idx_dim: hu(ld, "idx_dim")?,
            idx_topk: hu(ld, "idx_topk")?,
            rope_base: hf(ld, "rope_theta")?,
            comp_rope_base: hf(ld, "comp_theta")?,
            freq_scale: 1.0 / hf(ld, "rope_factor")?,
            n_ctx_orig: hi(ld, "n_ctx_orig")? as i32,
            beta_fast: hf(ld, "beta_fast")?,
            beta_slow: hf(ld, "beta_slow")?,
            ext_factor: if yarn { 1.0 } else { 0.0 },
            w_scale: hf(ld, "w_scale")?,
            w_norm: hv(ld, "w_norm")?.as_bool().unwrap_or(false),
            clamp_exp: hlf(ld, "clamp_exp")?,
            clamp_shexp: hlf(ld, "clamp_shexp")?,
            engram_layers: hlu(ld, "ngl")?.iter().map(|&l| l as usize).collect(),
            ngram,
            heads_per_ngram: hpn,
            ple_head_dim: hu(ld, "phd")?,
            ple_n_cols: if ngram >= 2 { (ngram - 1) * hpn } else { 0 },
            ple_mult: hlu(ld, "ple_mult")?,
            ple_offs: hlu(ld, "ple_offs")?.iter().map(|&v| v as u32).collect(),
            ple_primes: hlu(ld, "ple_primes")?.iter().map(|&v| v as u32).collect(),
            engram_pad_id: hu(ld, "eng_pad")?,
            ..shape
        };
        hp.check_fixed("ds")?;
        Ok(hp)
    }

    /// The sizes `msl/ds_*.rs` have fixed in their code ([`super::fixed`]); a graph without an
    /// indexer (the drafter's) has no index sizes.
    pub(crate) fn check_fixed(&self, family: &str) -> Result<()> {
        let indexed = self.idx_heads > 0 || self.ratios.iter().any(|&r| r > 0);
        let ratio = self.ratios.iter().copied().max().unwrap_or(0) as usize;
        super::fixed::check(
            family,
            &[
                ("n_embd", self.n_embd, self.n_embd == 5120, "5120"),
                ("head_dim", self.head_dim, self.head_dim == 512, "512"),
                (
                    "n_head",
                    self.n_head,
                    self.n_head > 0 && self.n_head.is_multiple_of(32),
                    "a multiple of 32",
                ),
                (
                    "n_rot",
                    self.n_rot,
                    self.n_rot <= 128 && self.n_rot.is_multiple_of(4),
                    "a multiple of 4 up to 128",
                ),
                ("hc", self.hc, self.hc == 4, "4"),
                ("compress_ratios", ratio, ratio <= 4, "ratios up to 4"),
                (
                    "idx_heads",
                    self.idx_heads,
                    !indexed || (1..=32).contains(&self.idx_heads),
                    "1 to 32",
                ),
                (
                    "idx_dim",
                    self.idx_dim,
                    !indexed || self.idx_dim == 128,
                    "128",
                ),
                (
                    "n_used",
                    self.n_used,
                    self.n_used <= self.n_expert,
                    "no more than n_expert",
                ),
            ],
        )
    }

    pub fn engram_index(&self, il: usize) -> Option<usize> {
        self.engram_layers.iter().position(|&l| l == il)
    }

    /// Layer `il`'s rope (`ds:model.rs:202–208`).
    pub fn rope(&self, il: usize) -> Rope {
        if self.ratios.get(il).copied().unwrap_or(0) != 0 {
            Rope::new(
                self.n_rot,
                self.n_ctx_orig,
                self.comp_rope_base,
                self.freq_scale,
                self.ext_factor,
                self.beta_fast,
                self.beta_slow,
            )
        } else {
            Rope::new(self.n_rot, 0, self.rope_base, 1.0, 0.0, 0.0, 0.0)
        }
    }
}

/// The Engram token map (`engram.token_map`; one entry per vocabulary id, -1 = no row).
pub fn token_map(ld: &PlanLoad) -> Result<Vec<i64>> {
    Ok(hl(ld, "token_map")?
        .iter()
        .map(|v| v.as_i64().unwrap_or(-1))
        .collect())
}

/// The engine's knob fields. Read from the environment at `prepare` (rule 7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Knobs {
    /// Commit every n dispatches (0: one command buffer per forward).
    pub commit_every: usize,
    /// Attention dispatches per layer (timing knob `KONYOK_DS41_ATTN_REP`; 1 = normal).
    pub attn_rep: usize,
    /// Split-key decode attention: target chunks (`KONYOK_DS41_ATTN_SPLITS`, 0 = the per-head kernel)
    /// and the smallest chunk (`KONYOK_DS41_ATTN_CH_MIN`).
    pub attn_splits: usize,
    pub attn_ch_min: usize,
    /// The split-key kernel runs for the sparse (top-k) layers, and for others with at least this
    /// many keys (`KONYOK_DS41_ATTN_FD_MIN`, default never).
    pub attn_fd_min: usize,
    /// Prefill attention on the matrix units (`KONYOK_DS41_ATTN_MMA=1`).
    pub attn_mma: bool,
    /// The ds-metal top-k kernel (`KONYOK_DS41_IDX_V0=1`; A/B).
    pub idx_v0: bool,
    /// Fused decode kernels (`KONYOK_DS41_FUSE=0`: the first, unfused graph).
    pub fuse: bool,
    /// The partial-dots hyper-connection kernels (`KONYOK_DS41_DOTS=0` off; `forward_chunk`'s
    /// `dots` also needs `fuse` and `n_embd == 20 * 256`: [`Knobs::dots`]).
    pub dots_env: bool,
    /// Router GEMV and route in one launch (decode; `KONYOK_DS41_ROUTER_ROUTE=0` splits them).
    pub router_route: bool,
    /// Route on 128 threads (`KONYOK_DS41_ROUTE_PAR=0`: the one-simdgroup kernel).
    pub route_par: bool,
    /// hc_post_d runs the following pre-norm in its last threadgroup (`KONYOK_DS41_POST_PRE=1`).
    pub post_pre: bool,
    /// Multi-token Q8_0 GEMVs for 2..8 tokens (`KONYOK_DS41_GEMVT=0`: per-token launches).
    pub gemvt: bool,
    /// Prefill indexer scores on the matrix units from this many chunk tokens on
    /// (`KONYOK_DS41_IDX_MMA`, `0` = never).
    pub idx_mma: usize,
    /// Engram rows by pread (`KONYOK_DS41_ENGRAM_PREAD=0`: the mmap).
    pub engram_pread: bool,
    /// Engram rows gathered on one thread (`KONYOK_DS41_ENGRAM_SERIAL=1`).
    pub engram_serial: bool,
    /// The two events of the pipelined decode (`Engine::ev_eng`, `ev_tok`).
    pub ev_eng: Ev,
    pub ev_tok: Ev,
}

fn env_num<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn env_on(k: &str) -> bool {
    std::env::var(k).is_ok_and(|v| v != "0")
}

fn env_default_on(k: &str) -> bool {
    std::env::var(k).map_or(true, |v| v != "0")
}

impl Knobs {
    /// The engine's env reads (`Engine::new`, `forward_chunk`).
    pub fn from_env() -> Knobs {
        Knobs {
            commit_every: env_num("KONYOK_DS41_COMMIT", 96),
            attn_rep: env_num("KONYOK_DS41_ATTN_REP", 1),
            attn_splits: env_num("KONYOK_DS41_ATTN_SPLITS", 8),
            idx_v0: env_on("KONYOK_DS41_IDX_V0"),
            attn_mma: env_on("KONYOK_DS41_ATTN_MMA"),
            attn_fd_min: env_num("KONYOK_DS41_ATTN_FD_MIN", usize::MAX),
            attn_ch_min: env_num("KONYOK_DS41_ATTN_CH_MIN", 16),
            fuse: env_default_on("KONYOK_DS41_FUSE"),
            dots_env: env_default_on("KONYOK_DS41_DOTS"),
            router_route: env_default_on("KONYOK_DS41_ROUTER_ROUTE"),
            route_par: env_default_on("KONYOK_DS41_ROUTE_PAR"),
            post_pre: env_on("KONYOK_DS41_POST_PRE"),
            gemvt: env_default_on("KONYOK_DS41_GEMVT"),
            idx_mma: std::env::var("KONYOK_DS41_IDX_MMA").map_or(GEMV_T + 1, |v| {
                if v == "0" {
                    usize::MAX
                } else {
                    v.parse().unwrap_or(GEMV_T + 1)
                }
            }),
            engram_pread: env_default_on("KONYOK_DS41_ENGRAM_PREAD"),
            engram_serial: env_on("KONYOK_DS41_ENGRAM_SERIAL"),
            ev_eng: Ev::ENG,
            ev_tok: Ev::TOK,
        }
    }

    /// `forward_chunk`'s `dots` (`ds:metal/mod.rs:1576`).
    pub fn dots(&self, hp: &Hp) -> bool {
        self.fuse && hp.n_embd == 20 * 256 && self.dots_env
    }

    /// `forward_chunk`'s `post_pre` (`1584`): one row, no taps.
    pub fn post_pre(&self, hp: &Hp, st: &StepCx) -> bool {
        self.dots(hp) && st.nt == 1 && self.post_pre && !st.class.tapped
    }
}

/// An event of the plan executor (`Encoder::wait`, `signal`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ev(pub u8);

impl Ev {
    /// Host → GPU: the Engram rows of step k are in place.
    pub const ENG: Ev = Ev(0);
    /// GPU → host: the token of step k is written.
    pub const TOK: Ev = Ev(1);
}

/// A buffer no `prepare` declared (a fragment that reads it emits a launch the trace tests
/// reject).
pub fn unset() -> B {
    B(BufRef {
        id: BufId::Scratch(u32::MAX),
        off: 0,
        len: 0,
    })
}

/// Size of an `Act` field: `row` bytes per token row (times `max_t`) plus `fixed` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub row: u64,
    pub fixed: u64,
}

impl Size {
    pub fn bytes(self, max_t: usize) -> u64 {
        self.row
            .saturating_mul(max_t as u64)
            .saturating_add(self.fixed)
    }
}

/// The size of `Act` field `name` as `Engine::new` allocates it (`ds:metal/mod.rs:635–689`;
/// the io fields `toks`, `argmax`, `uni`, `sdr`, `sacc` are [`Act::io`]). `logits` holds at
/// most 64 rows: a fixed size.
pub fn act_size(hp: &Hp, max_t: usize, max_ctx: usize, name: &str) -> Option<Size> {
    let (n, hc, hd, nh) = (hp.n_embd, hp.hc, hp.head_dim, hp.n_head);
    let f4 = 4usize;
    let cand = hp.cand_src >= 0;
    let nblk = max_ctx / hp.cand_bs.max(1) + 1;
    let r = |b: usize| {
        Some(Size {
            row: b as u64,
            fixed: 0,
        })
    };
    let fx = |b: usize| {
        Some(Size {
            row: 0,
            fixed: b as u64,
        })
    };
    match name {
        "x" => r(hc * n * f4),
        "m" | "amix" | "fmix" => r(24 * f4),
        "cur" | "att" | "ffo" | "sh_out" => r(n * f4),
        "qr_raw" | "qr" => r(hp.q_lora * f4),
        "kvr" => r(hd * f4),
        "q" | "ao" => r(nh * hd * f4),
        "oa" | "oa_tmp" => r(hp.o_groups * hp.o_lora * f4),
        "lg" => r(hp.n_expert * f4),
        "ids" | "xrows" | "inv" => r(hp.n_used * 4),
        "wts" => r(hp.n_used * f4),
        "mid" | "g_out" | "u_out" => r(hp.n_used * hp.n_ff_exp * f4),
        "smid" | "sh_g" | "sh_u" => r(hp.n_ff_exp * f4),
        "erows" => r(hp.ple_n_cols * hp.ple_head_dim * f4),
        "ekv" => r((hc + 1) * n * f4),
        "iq" => r(hp.idx_heads * hp.idx_dim * f4),
        "iw" => r(hp.idx_heads * f4),
        "score" => r(max_ctx * f4),
        "bsc" if cand => r(nblk * f4),
        "bsel" if cand => r(hp.cand_topk_blocks * 4),
        "bkeep" if cand => r(nblk),
        "bsc" | "bsel" | "bkeep" => fx(16),
        "bcnt" => r(4),
        "blist" => Some(Size {
            row: 8 * 4,
            fixed: 16,
        }),
        "logits" => fx(max_t.min(64) * hp.n_vocab * f4),
        "iqh" => r(hp.idx_heads * hp.idx_dim * 2),
        "cnt" => fx(64),
        "xa" => r(nh * hd * 2),
        "xg" => r(hp.n_used * n * 2),
        "act_h" => r(hp.n_used * hp.n_ff_exp * 2),
        "yg" => r(hp.n_used * n * f4),
        "tab" => fx(3 * hp.n_expert * 4),
        "pa" | "pf" => r(20 * 25 * f4),
        "apart" => fx(ATTN_FD_T * ATTN_SPLIT_MAX * nh * (hd + 2) * f4),
        _ => None,
    }
}

/// The engine's `Act` as references. The ping-pong pairs keep the engine's shape (`x[0]` = `x`,
/// `x[1]` = `x2`; `fmix[fi]`, `pf[fi]`): a kernel puts its values where the moved lines read
/// them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Act {
    pub toks: B,
    pub x: [B; 2],
    pub m: B,
    pub amix: B,
    pub fmix: [B; 2],
    pub cur: B,
    pub qr_raw: B,
    pub qr: B,
    pub kvr: B,
    pub q: B,
    pub ao: B,
    pub oa: B,
    pub att: B,
    pub lg: B,
    pub ids: B,
    pub wts: B,
    pub mid: B,
    pub smid: B,
    pub ffo: B,
    pub erows: Vec<B>,
    pub ekv: B,
    pub iq: B,
    pub iw: B,
    pub score: B,
    pub bsc: B,
    pub bsel: B,
    pub bcnt: B,
    pub bkeep: B,
    pub blist: B,
    pub logits: B,
    pub argmax: B,
    pub uni: B,
    pub sdr: B,
    pub sacc: B,
    pub iqh: B,
    pub cnt: B,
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
    pub oa_tmp: B,
    pub pa: B,
    pub pf: [B; 2],
    pub apart: B,
}

impl Default for Act {
    fn default() -> Act {
        let u = unset;
        Act {
            toks: u(),
            x: [u(), u()],
            m: u(),
            amix: u(),
            fmix: [u(), u()],
            cur: u(),
            qr_raw: u(),
            qr: u(),
            kvr: u(),
            q: u(),
            ao: u(),
            oa: u(),
            att: u(),
            lg: u(),
            ids: u(),
            wts: u(),
            mid: u(),
            smid: u(),
            ffo: u(),
            erows: Vec::new(),
            ekv: u(),
            iq: u(),
            iw: u(),
            score: u(),
            bsc: u(),
            bsel: u(),
            bcnt: u(),
            bkeep: u(),
            blist: u(),
            logits: u(),
            argmax: u(),
            uni: u(),
            sdr: u(),
            sacc: u(),
            iqh: u(),
            cnt: u(),
            xa: u(),
            xg: u(),
            g_out: u(),
            u_out: u(),
            act_h: u(),
            yg: u(),
            xrows: u(),
            inv: u(),
            tab: u(),
            sh_g: u(),
            sh_u: u(),
            sh_out: u(),
            oa_tmp: u(),
            pa: u(),
            pf: [u(), u()],
            apart: u(),
        }
    }
}

impl Act {
    /// Value `v` (part `part`) as the `Act` field `field` (hint and bytes per row of
    /// [`act_size`]).
    pub fn val(ld: &mut PlanLoad, hp: &Hp, v: ValId, part: u8, field: &'static str) -> Result<B> {
        let s = act_size(hp, ld.max_t(), ld.max_ctx(), field)
            .ok_or_else(|| Error::Internal(format!("ds: no Act field {field}")))?;
        if s.fixed != 0 {
            return Err(Error::Internal(format!(
                "ds: Act field {field} has a fixed size: scratch, not a value"
            )));
        }
        Ok(ld.val(v, part, field, s.row))
    }
    /// The scratch buffer `field`, sized as the engine allocates it.
    pub fn scratch(ld: &mut PlanLoad, hp: &Hp, field: &'static str) -> Result<B> {
        let (t, c) = (ld.max_t(), ld.max_ctx());
        let s = act_size(hp, t, c, field)
            .ok_or_else(|| Error::Internal(format!("ds: no Act field {field}")))?;
        Ok(ld.scratch(field, s.bytes(t)))
    }
    /// The io buffers: `toks` (tokens), `argmax` (chosen ids), `uni`, `sdr` (drafts), `sacc`
    /// (kept flags).
    pub fn io(&mut self, ld: &PlanLoad) {
        self.toks = ld.io(Io::Tokens);
        self.argmax = ld.io(Io::Chosen);
        self.uni = ld.io(Io::Uniforms);
        self.sdr = ld.io(Io::Drafts);
        self.sacc = ld.io(Io::Kept);
    }
    /// The token input of a step (`forward_chunk`'s `tok_src`): the host-written tokens, or in a
    /// pipelined step k > 0 the previous step's argmax slot (`decode_greedy`, `GraphStep::tok_in`).
    pub fn tok_src(&self, st: &StepCx) -> B {
        match st.pipe {
            Some(p) if p.k > 0 => self.argmax.at(((p.k - 1) % 2) * 4, 4),
            _ => self.toks.clone(),
        }
    }
}

/// The FFN weights of a layer (the engine's `LayerW` fields `gate_inp` .. `down_sh`), the `c.l`
/// of the MoE kernel (S-ds-5) and of the helpers it calls (`ds_moe_pre`, `ds_glu1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfnW {
    pub gate_inp: Wt,
    pub exp_b: B,
    pub ffn_norm: B,
    pub gate_exps: Wt,
    pub up_exps: Wt,
    pub down_exps: Wt,
    pub gate_sh: Wt,
    pub up_sh: Wt,
    pub down_sh: Wt,
}

/// A part of a ds sequence state. The engine's `Seq.sel` (top-k picks and counts) is a value in
/// the plan (rule 8: `ix` of the index source), not state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqPart {
    /// Raw keys of every layer (`kc`, f16 `[max_ctx][head_dim]`): the `kv` state, part 0.
    Kc,
    /// Compressed rows of a KV-source layer (`rows`, f16 `[max_ctx / r + 1][row_w]`): the
    /// `rows` state, part 0.
    Rows,
    /// The open block's pending kv and scores (`skv`, `ssc`, f32 `[max_ctx][head_dim]`): the
    /// `rows` state, parts 1 and 2.
    Skv,
    Ssc,
}

impl SeqPart {
    /// `(part, bytes per context token, fixed bytes)` of layer `il`'s part.
    pub fn size(self, hp: &Hp, il: usize, max_ctx: usize) -> (u8, u64, u64) {
        let hd = hp.head_dim as u64;
        let row_w = (hp.head_dim + hp.idx_dim) as u64;
        let r = hp.ratios.get(il).copied().unwrap_or(0).max(1) as usize;
        match self {
            SeqPart::Kc => (0, hd * 2, 0),
            SeqPart::Rows => (0, 0, (max_ctx / r + 1) as u64 * row_w * 2),
            SeqPart::Skv => (1, hd * 4, 0),
            SeqPart::Ssc => (2, hd * 4, 0),
        }
    }
    /// The part of state `st` (a graph state index) for layer `il`.
    pub fn buf(self, ld: &mut PlanLoad, hp: &Hp, st: u32, il: usize) -> B {
        let (part, per, fixed) = self.size(hp, il, ld.max_ctx());
        if self == SeqPart::Rows {
            let ratio = hp.ratios.get(il).copied().unwrap_or(0).max(1) as usize;
            let row = (hp.head_dim + hp.idx_dim) as u64 * 2;
            ld.tail(st, part, Tail::Pooled { ratio, row });
        }
        ld.state(st, part, per, fixed)
    }
}

/// The ds family's wrapper over the plan's encoder: `Enc`'s methods as the moved lines call
/// them, with the ds write mask (`wmask::ds`) and `StepCx.prefix` on the launch names.
pub struct DsEnc<'a> {
    pub e: &'a mut dyn Encoder,
}

impl std::fmt::Debug for DsEnc<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DsEnc")
    }
}

impl<'a> DsEnc<'a> {
    pub fn new(e: &'a mut dyn Encoder) -> DsEnc<'a> {
        DsEnc { e }
    }
    pub fn step(&self) -> &StepCx {
        self.e.step()
    }
    /// `Ctx::pso`: an entry of the load-time library.
    pub fn pso(&mut self, entry: &str) -> Result<Pso> {
        self.e.pso(entry).map(Pso)
    }
    /// `Ctx::pso_src`: a pipeline of its own source.
    pub fn pso_src(&mut self, entry: &str, src: &str) -> Result<Pso> {
        self.e.pso_src(entry, src).map(Pso)
    }
    /// `Enc::dispatch`: buffers at 0.., `info` as the bytes after them; a 0 in `grid` = no
    /// launch.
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
        let pre = self.e.step().prefix;
        let full = if pre.is_empty() {
            name.to_string()
        } else {
            format!("{pre}{name}")
        };
        self.e.launch(konyok_ir::kernel::Launch {
            name: full,
            pso: pso.0,
            bufs: bufs.iter().map(|b| b.0).collect(),
            writes: crate::metal::wmask::ds(name, bufs.len()),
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
    /// `Enc::wait_event`.
    pub fn wait_event(&mut self, ev: &Ev, v: u64) {
        self.e.wait(ev.0, v);
    }
    /// `Enc::signal_event`.
    pub fn signal_event(&mut self, ev: &Ev, v: u64) {
        self.e.signal(ev.0, v);
    }
    /// `Buf::write` of f32 / i32 / u32 host values into a shared buffer at encode time.
    pub fn write_f32(&mut self, to: &B, v: &[f32]) -> Result<()> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.e.write(to.0, &bytes)
    }
    pub fn write_i32(&mut self, to: &B, v: &[i32]) -> Result<()> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.e.write(to.0, &bytes)
    }
    /// A host island (commit, run; behind the step's event wait when pipelined).
    pub fn host(&mut self, job: HostJob) -> Result<()> {
        self.e.host(job)
    }
    /// Per-call registers (zero at call start).
    pub fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
        self.e.regs(key)
    }
    /// `Engine::tap` (`self.tap(taps, e, ..)` → `e.tap(..)`).
    pub fn tap(&mut self, base: &str, layer: i32, b: &B, ne0: usize, rows: usize) -> Result<()> {
        self.e.tap(base, layer, b.0, ne0, rows)
    }
    pub fn only(&self) -> Option<&str> {
        self.e.only()
    }
}

/// Per-call register `ds_call` word 0: the call runs embedding rows (an image's), not tokens
/// (`Engine::forward_embd`). The caller of a `CallKind::Embd` call sets it before the first
/// kernel emits.
pub const REG_CALL: &str = "ds_call";

/// The call runs embedding rows ([`REG_CALL`]).
pub fn embd_call(e: &mut DsEnc<'_>) -> bool {
    e.regs(REG_CALL)[0] != 0
}

/// What a ds fragment sees (`<Cx>` of T-M): the engine's hparams (`c.hp`), the kernel's params
/// (`c.p`), its weights (`c.l`, the engine's `LayerW` fields it reads), the buffers (`c.a`), the
/// knobs (`c.k`) and the prologue's values of the engine's loop-carried locals (`c.st`).
#[derive(Debug, Clone)]
pub struct Cx<P, W, S> {
    pub hp: Arc<Hp>,
    pub p: P,
    pub l: W,
    pub a: Act,
    pub k: Knobs,
    pub st: S,
}

/// A fragment of a ds kernel: its task id and its `emit`.
pub type DsFrag<C> = (&'static str, fn(&mut C, &mut DsEnc<'_>) -> Result<()>);

/// Runs `frags` in order on `c` (only the one `Encoder::only` names, when set).
pub fn run_frags<C>(c: &mut C, e: &mut DsEnc<'_>, frags: &[DsFrag<C>]) -> Result<()> {
    let only = e.only().map(str::to_owned);
    for (id, f) in frags {
        if only.as_deref().is_none_or(|o| o == *id) {
            f(c, e)?;
        }
    }
    Ok(())
}

/// The prepared context of a match (`Prep` of a ds kernel), cloned per emit.
pub fn prep_of<C: Clone + 'static>(p: &konyok_ir::kernel::Prep) -> Result<C> {
    p.0.downcast_ref::<C>()
        .cloned()
        .ok_or_else(|| Error::Internal("ds kernel: foreign Prep".into()))
}

/// The plan's load context.
pub fn plan_load<'a>(ld: &'a mut LoadCx<'_>) -> Result<&'a mut PlanLoad> {
    ld.x.downcast_mut::<PlanLoad>()
        .ok_or_else(|| Error::Internal("plan kernel outside the plan executor".into()))
}

pub fn node(g: &Graph, id: NodeId) -> Result<&Node> {
    g.nodes
        .get(id as usize)
        .ok_or_else(|| Error::Internal(format!("node n{id} out of range")))
}

/// The node bound as `bind` in `m`.
pub fn bound(m: &konyok_ir::Match, bind: &str) -> Result<NodeId> {
    m.nodes
        .iter()
        .find(|n| n.bind == bind)
        .map(|n| n.id)
        .ok_or_else(|| Error::Internal(format!("match: no node bound as {bind}")))
}

/// The value bound as `name` in `m`.
pub fn val(m: &konyok_ir::Match, name: &str) -> Result<ValId> {
    m.vals
        .iter()
        .find(|v| v.0 == name)
        .map(|v| v.1)
        .ok_or_else(|| Error::Internal(format!("match: no value bound as {name}")))
}

/// Attr `k` of `n` as an integer, if it is one.
pub fn attr_i(n: &Node, k: &str) -> Option<i64> {
    match n.attrs.get(k)? {
        AttrVal::Val(v) => v.as_i64(),
        AttrVal::Lit(_) => None,
    }
}

/// Attr `k` of `n` as text (`Lit`, or a string value).
pub fn attr_s<'a>(n: &'a Node, k: &str) -> Option<&'a str> {
    match n.attrs.get(k)? {
        AttrVal::Lit(s) => Some(s.as_str()),
        AttrVal::Val(v) => v.as_str(),
    }
}

/// Layer index of `n` (`-1`: top level).
pub fn layer(n: &Node) -> i32 {
    n.layer.map_or(-1, |l| l as i32)
}

/// The node's last name part (`blk.3.hc_attn` → `hc_attn`).
pub fn short(n: &Node) -> &str {
    n.name.rsplit('.').next().unwrap_or(&n.name)
}

/// Weight `slot` of `n` as a [`Wt`].
pub fn wt(ld: &mut PlanLoad, n: NodeId, slot: &str) -> Result<Wt> {
    ld.wt(n, slot)
}

/// A plain (f32) vector weight.
pub fn vecw(ld: &mut PlanLoad, n: NodeId, slot: &str) -> Result<B> {
    ld.vec(n, slot)
}

/// Declares the plan kernels of a ds file: per entry a registered static `$st` with its id,
/// pattern and rank (backend Metal, numerics exact). The file defines `guard(&K, &Match,
/// &SelectCx) -> bool`, `prepare(&K, &Match, &mut LoadCx) -> Result<Prep>` and `emit(&K, &Match,
/// &Prep, &mut DsEnc) -> Result<()>`; `run` is `Unsupported` (plan only).
macro_rules! ds_kernels {
    ($($st:ident = $id:literal, $pat:expr, $rank:literal;)+) => {
        /// A plan kernel of this file.
        #[derive(Debug)]
        pub struct K {
            pub id: &'static str,
            pub decl: &'static konyok_ir::KernelDecl,
        }
        $(
            pub static $st: K = K {
                id: $id,
                decl: &konyok_ir::KernelDecl {
                    pat: &$pat,
                    backend: konyok_ir::kernel::Backend::Metal,
                    formats: &[],
                    numerics: konyok_ir::kernel::Numerics::Exact,
                    rank: $rank,
                    lifted: false,
                },
            };
            konyok_core::register!(konyok_ir::KernelRegistry, $st);
        )+
        impl konyok_core::Plugin for K {
            fn id(&self) -> &'static str {
                self.id
            }
        }
        impl konyok_ir::Kernel for K {
            fn decl(&self) -> &'static konyok_ir::KernelDecl {
                self.decl
            }
            fn guard(&self, m: &konyok_ir::Match, cx: &konyok_ir::SelectCx<'_>) -> bool {
                cx.backend == konyok_ir::kernel::Backend::Metal && guard(self, m, cx)
            }
            fn prepare(
                &self,
                m: &konyok_ir::Match,
                ld: &mut konyok_ir::kernel::LoadCx<'_>,
            ) -> konyok_core::Result<konyok_ir::kernel::Prep> {
                prepare(self, m, ld)
            }
            fn run(
                &self,
                _m: &konyok_ir::Match,
                _p: &konyok_ir::kernel::Prep,
                _cx: &mut konyok_ir::kernel::RunCx<'_, '_>,
            ) -> konyok_core::Result<konyok_ir::kernel::Ran> {
                Err(konyok_core::Error::Unsupported(format!("{}: plan executor only", self.id)))
            }
            fn emit(
                &self,
                m: &konyok_ir::Match,
                p: &konyok_ir::kernel::Prep,
                e: &mut dyn konyok_ir::kernel::Encoder,
            ) -> konyok_core::Result<()> {
                emit(self, m, p, &mut $crate::mk::ds::DsEnc::new(e))
            }
        }
    };
}
pub(crate) use ds_kernels;

#[cfg(test)]
mod tests {
    use super::*;

    /// `ds-t4`'s numbers (n_embd 5120, 64 heads of 512, hc 4, Engram 3 · 8 heads of 256).
    fn hp() -> Hp {
        Hp {
            n_layer: 4,
            n_embd: 5120,
            n_head: 64,
            head_dim: 512,
            n_rot: 64,
            q_lora: 1280,
            o_groups: 8,
            o_lora: 1024,
            n_vocab: 129280,
            n_expert: 384,
            n_used: 6,
            n_ff_exp: 2304,
            hc: 4,
            ratios: vec![0, 0, 2, 2],
            cand_src: -1,
            cand_bs: 1,
            idx_heads: 32,
            idx_dim: 128,
            ple_head_dim: 256,
            ple_n_cols: 24,
            ..Hp::default()
        }
    }

    /// The rope words of the recorded `qa_kv` launches of `ds-t4` (a plain layer, a compressed
    /// YaRN layer).
    #[test]
    fn rope_words_of_the_recorded_launches() {
        let plain = Rope::new(64, 0, 10000.0, 1.0, 0.0, 0.0, 0.0);
        assert_eq!(
            rope_words(&plain),
            [1176256512, 1065353216, 0, 1065353216, 0, 1115422720, 64]
        );
        let comp = Rope::new(64, 65536, 160000.0, 1.0 / 16.0, 1.0, 32.0, 1.0);
        assert_eq!(
            rope_words(&comp),
            [
                1209810944, 1031798784, 1065353216, 1061711329, 1097859072, 1103626240, 64
            ]
        );
        let h = Hp {
            comp_rope_base: 160000.0,
            rope_base: 10000.0,
            freq_scale: 1.0 / 16.0,
            ext_factor: 1.0,
            n_ctx_orig: 65536,
            beta_fast: 32.0,
            beta_slow: 1.0,
            ..hp()
        };
        assert_eq!(h.rope(0), plain);
        assert_eq!(h.rope(2), comp);
    }

    /// `Engine::new`'s allocations (`ds:metal/mod.rs:635–689`).
    #[test]
    fn act_sizes() {
        let h = hp();
        let s = |n: &str| act_size(&h, 640, 2048, n).unwrap();
        let row = |b: u64| Size { row: b, fixed: 0 };
        assert_eq!(s("x"), row(4 * 5120 * 4));
        assert_eq!(s("pa"), row(2000));
        assert_eq!(s("q"), row(64 * 512 * 4));
        assert_eq!(s("erows"), row(24 * 256 * 4));
        assert_eq!(s("score"), row(2048 * 4));
        assert_eq!(s("logits").bytes(640), 64 * 129280 * 4);
        assert_eq!(s("blist").bytes(640), 8 * 640 * 4 + 16);
        assert_eq!(s("bsc").bytes(640), 16);
        assert_eq!(
            s("apart").bytes(640),
            (ATTN_FD_T * ATTN_SPLIT_MAX * 64 * 514 * 4) as u64
        );
        assert_eq!(act_size(&h, 640, 2048, "nope"), None);
    }

    /// `Engine::new`'s `Seq` (`690–703`).
    #[test]
    fn seq_parts() {
        let h = hp();
        assert_eq!(SeqPart::Kc.size(&h, 0, 2048), (0, 1024, 0));
        assert_eq!(SeqPart::Rows.size(&h, 2, 2048), (0, 0, 1025 * 640 * 2));
        assert_eq!(SeqPart::Skv.size(&h, 2, 2048), (1, 2048, 0));
        assert_eq!(SeqPart::Ssc.size(&h, 2, 2048), (2, 2048, 0));
    }

    /// The MDF's `last_le` as the engine's `kv_src` / `topk_src` loop.
    #[test]
    fn last_le_table() {
        assert_eq!(last_le(&[2], 1), -1);
        assert_eq!(last_le(&[2], 2), 2);
        assert_eq!(last_le(&[2, 5], 9), 5);
        assert_eq!(last_le(&[], 3), -1);
    }

    /// The knob defaults with no env set, and `dots` / `post_pre` as `forward_chunk` derives them.
    #[test]
    fn knob_derivations() {
        let k = Knobs {
            fuse: true,
            dots_env: true,
            post_pre: false,
            ..Knobs::from_env()
        };
        assert!(k.dots(&hp()));
        let small = Hp {
            n_embd: 4096,
            ..hp()
        };
        assert!(!k.dots(&small));
        assert_eq!((Ev::ENG.0, Ev::TOK.0), (0, 1));
    }
}
