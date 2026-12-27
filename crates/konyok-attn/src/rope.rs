// SPDX-License-Identifier: Apache-2.0

//! Rotary position embeddings: NeoX (`rotate_half`), normal (GPT-J pairs) and ggml's multi-section
//! `rope_multi` (Qwen mrope / imrope), with partial rotary dims, in two frequency conventions.
//!
//! **Frequencies.** Pair `i` (`0 ≤ i < n_rot/2`) of position stream `p` rotates by `θ_i(p)`:
//! * [`FreqConvention::Ggml`] (llama.cpp-hh `ggml_rope_cache_init` / `ggml_mrope_cache_init`):
//!   `theta_scale = powf(base, −2/n_rot)`, `θ_0 = (float)p`, `θ_{i+1} = θ_i · theta_scale` (iterated
//!   f32 products), angle `freq_scale · θ_i`, `cosf`/`sinf` (YaRN off: `ext_factor = 0`,
//!   `attn_factor = 1`);
//! * [`FreqConvention::Hf`] (HF `compute_default_rope_parameters`, ModernBERT):
//!   `inv_freq_i = 1 / base^((2i)/n_rot)` in f32, angle `(float)p · inv_freq_i · freq_scale`.
//!
//! [`FreqConvention::for_profile`] picks ggml's under the ggml profiles and HF's otherwise.
//!
//! **Pairs.** NeoX/multi: `(i, i + n_rot/2)`; normal: `(2i, 2i+1)`. `x0' = x0·cos − x1·sin`,
//! `x1' = x0·sin + x1·cos`; dims `≥ n_rot` pass through (partial rotary: bonsai rotates 64 of 256).
//!
//! **Multi-section** ([`RopeKind::Multi`], `sections = [t, h, w, e]`, positions = 4 streams): with
//! `sector = i mod Σsections`, interleaved (imrope, qwen35 `rope.dimension_sections [11, 11, 10, 0]`)
//! uses stream h when `sector % 3 == 1 && sector < 3·h`, w when `sector % 3 == 2 && sector < 3·w`,
//! t when `sector % 3 == 0 && sector < 3·t`, e otherwise; contiguous (mrope) uses t for
//! `[0, t)`, h for `[t, t+h)`, w for `[t+h, t+h+w)`, e beyond. For text every stream carries the token
//! position and multi == NeoX; the golden tests use distinct per-stream positions.
//!
//! **Grid** ([`RopeKind::Grid`], ggml GGML_ROPE_TYPE_VISION, 2-D vision rope): streams as contiguous
//! multi, but the frequency index restarts per section: pair `i` with index `k` inside its section
//! turns by `pos[stream] · theta^(−2k/P)`, `P = n_rot/2` (ggml: `theta_scale = powf(base, −2/P)`, the
//! running value restarts from the position at each section start; HF: `1 / base^(2k/P)`). qwen3vl
//! and deepseek41v are sections `[0, D/4, D/4, 0]` on positions `(0, row, col, 0)`; gemma4v's two
//! half-head NeoX ropes are `Multi` with one section each. The fused norm + rope kernels do not
//! take it (`Ok(None)`).

use burn::tensor::{Int, Tensor, TensorData};
use konyok_core::{Error, Result};
use konyok_ops::numerics::NumericsProfile;
use serde::{Deserialize, Serialize};

/// How dimensions are paired for rotation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RopeKind {
    /// Pairs (i, i + n_rot/2) — GPT-NeoX / HF `rotate_half` (ModernBERT, Qwen).
    Neox,
    /// Pairs (2i, 2i + 1) — original GPT-J / llama "normal" mode.
    Normal,
    /// ggml `rope_multi` (Qwen-VL mrope / imrope): `sections` split the rotary pairs among four
    /// position streams (see the module docs); NeoX pairing.
    Multi {
        sections: [u32; 4],
        interleaved: bool,
    },
    /// ggml GGML_ROPE_TYPE_VISION: NeoX pairing; sections contiguous as `Multi`, summing to
    /// `n_rot/2`; pair i with index k inside its section turns by pos[stream] · theta^(−2k / (n_rot/2))
    /// (the frequency index restarts per section; 2-D vision rope: qwen3vl, deepseek41v).
    Grid { sections: [u32; 4] },
}

/// RoPE configuration of one attention layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeParams {
    pub kind: RopeKind,
    /// Rotated dims per head (`n_rot`); the rest pass through.
    pub n_rot: usize,
    pub theta: f32,
    /// Linear position scaling (1.0 = none). YaRN etc. are added as new fields when a model needs them.
    pub freq_scale: f32,
}

impl RopeParams {
    /// bonsai / qwen35 full-attention layers: imrope, sections `[11, 11, 10, 0]`, 64 of 256 dims,
    /// θ = 1e7.
    pub fn qwen35(n_rot: usize, theta: f32, sections: [u32; 4]) -> RopeParams {
        RopeParams {
            kind: RopeKind::Multi {
                sections,
                interleaved: true,
            },
            n_rot,
            theta,
            freq_scale: 1.0,
        }
    }

    /// ModernBERT: NeoX over the whole head with a per-layer-kind θ (english: global 160 000,
    /// local 10 000; mmBERT: 160 000 for both).
    pub fn modernbert(head_dim: usize, theta: f32) -> RopeParams {
        RopeParams {
            kind: RopeKind::Neox,
            n_rot: head_dim,
            theta,
            freq_scale: 1.0,
        }
    }

    fn check(&self, head_dim: usize) -> Result<()> {
        if self.n_rot == 0
            || self.n_rot > head_dim
            || !self.n_rot.is_multiple_of(2)
            || !(self.theta.is_finite() && self.theta > 0.0)
            || !self.freq_scale.is_finite()
        {
            return Err(Error::InvalidInput(format!(
                "rope: {self:?} for head_dim {head_dim}"
            )));
        }
        if let RopeKind::Multi { sections, .. } | RopeKind::Grid { sections } = &self.kind {
            let total: u32 = sections.iter().sum();
            let grid = matches!(self.kind, RopeKind::Grid { .. });
            if total == 0
                || total as usize > self.n_rot / 2
                || (grid && total as usize != self.n_rot / 2)
            {
                return Err(Error::InvalidInput(format!(
                    "rope: sections {sections:?} for {} rotary pairs",
                    self.n_rot / 2
                )));
            }
        }
        Ok(())
    }
}

/// How rotation angles are computed (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FreqConvention {
    Ggml,
    Hf,
}

impl FreqConvention {
    pub fn for_profile(p: NumericsProfile) -> FreqConvention {
        match p {
            NumericsProfile::GgmlCpu | NumericsProfile::GgmlCuda => FreqConvention::Ggml,
            NumericsProfile::F32 | NumericsProfile::TorchF32 => FreqConvention::Hf,
        }
    }
}

/// Positions of one token: the four `rope_multi` streams `[t, h, w, e]` (text: all equal).
pub type RopePos = [i64; 4];

/// A text position (all streams equal).
pub fn text_pos(p: i64) -> RopePos {
    [p; 4]
}

/// Which stream rotary pair `i` reads (index into [`RopePos`]); 0 for non-multi kinds.
pub fn stream_of_pair(kind: &RopeKind, i: usize) -> usize {
    let (sections, interleaved) = match kind {
        RopeKind::Multi {
            sections,
            interleaved,
        } => (sections, interleaved),
        RopeKind::Grid { sections } => (sections, &false),
        _ => return 0,
    };
    let s = sections.map(|v| v as usize);
    let total = s.iter().sum::<usize>().max(1);
    let sector = i % total;
    if *interleaved {
        if sector % 3 == 1 && sector < 3 * s[1] {
            1
        } else if sector % 3 == 2 && sector < 3 * s[2] {
            2
        } else if sector.is_multiple_of(3) && sector < 3 * s[0] {
            0
        } else {
            3
        }
    } else if sector < s[0] {
        0
    } else if sector < s[0] + s[1] {
        1
    } else if sector < s[0] + s[1] + s[2] {
        2
    } else {
        3
    }
}

/// `(cos, sin)` of the `n_rot/2` pair angles of one token. Under [`RopeKind::Grid`] the frequency
/// index restarts at each section start (ggml: a running product from the position).
pub fn cos_sin(p: &RopeParams, conv: FreqConvention, pos: RopePos) -> Result<(Vec<f32>, Vec<f32>)> {
    p.check(p.n_rot)?;
    let half = p.n_rot / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    if matches!(p.kind, RopeKind::Grid { .. }) {
        let theta_scale = p.theta.powf(-2.0 / half as f32);
        let (mut start, mut sec, mut th) = (0usize, usize::MAX, 0f32);
        for i in 0..half {
            let s = stream_of_pair(&p.kind, i);
            if s != sec {
                (start, sec, th) = (i, s, pos[s] as f32);
            }
            let a = match conv {
                FreqConvention::Ggml => p.freq_scale * th,
                FreqConvention::Hf => {
                    let inv = 1.0 / p.theta.powf((2 * (i - start)) as f32 / half as f32);
                    pos[s] as f32 * inv * p.freq_scale
                }
            };
            cos.push(a.cos());
            sin.push(a.sin());
            th *= theta_scale;
        }
        return Ok((cos, sin));
    }
    match conv {
        FreqConvention::Ggml => {
            let theta_scale = p.theta.powf(-2.0 / p.n_rot as f32);
            let mut th = pos.map(|v| v as f32);
            for i in 0..half {
                let a = p.freq_scale * th[stream_of_pair(&p.kind, i)];
                cos.push(a.cos());
                sin.push(a.sin());
                for t in th.iter_mut() {
                    *t *= theta_scale;
                }
            }
        }
        FreqConvention::Hf => {
            for i in 0..half {
                let inv = 1.0 / p.theta.powf((2 * i) as f32 / p.n_rot as f32);
                let a = pos[stream_of_pair(&p.kind, i)] as f32 * inv * p.freq_scale;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
    }
    Ok((cos, sin))
}

fn pair(kind: &RopeKind, half: usize, i: usize) -> (usize, usize) {
    match kind {
        RopeKind::Normal => (2 * i, 2 * i + 1),
        RopeKind::Neox | RopeKind::Multi { .. } | RopeKind::Grid { .. } => (i, i + half),
    }
}

/// Reference: rotate one head vector `x` (len = head_dim) at position `pos`, in place.
pub fn rope_ref(p: &RopeParams, conv: FreqConvention, pos: RopePos, x: &mut [f32]) -> Result<()> {
    p.check(x.len())?;
    let half = p.n_rot / 2;
    let (cos, sin) = cos_sin(p, conv, pos)?;
    for i in 0..half {
        let (a, b) = pair(&p.kind, half, i);
        let (x0, x1) = (x[a], x[b]);
        x[a] = x0 * cos[i] - x1 * sin[i];
        x[b] = x0 * sin[i] + x1 * cos[i];
    }
    Ok(())
}

/// Reference with the HF convention and a text position (kept for existing callers).
pub fn apply_ref(p: &RopeParams, pos: usize, x: &mut [f32]) -> Result<()> {
    rope_ref(p, FreqConvention::Hf, text_pos(pos as i64), x)
}

/// RoPE on `x [batch, heads, seq, head_dim]`; `positions` has one entry per `(batch, seq)` token
/// (`batch·seq` entries, batch-major) or one per `seq` position shared by the batch. The angle
/// table is built on the host in the chosen convention and the rotation runs on `x`'s device.
pub fn apply(
    p: &RopeParams,
    conv: FreqConvention,
    x: Tensor<4>,
    positions: &[RopePos],
) -> Result<Tensor<4>> {
    let [b, _, s, d] = x.dims();
    p.check(d)?;
    if positions.len() != s && positions.len() != b * s {
        return Err(Error::InvalidInput(format!(
            "rope: {} positions for batch {b} × seq {s}",
            positions.len()
        )));
    }
    let half = p.n_rot / 2;
    let rows = positions.len();
    let mut cos = Vec::with_capacity(rows * half);
    let mut sin = Vec::with_capacity(rows * half);
    for &pos in positions {
        let (c, sn) = cos_sin(p, conv, pos)?;
        cos.extend(c);
        sin.extend(sn);
    }
    let pb = if rows == s { 1 } else { b };
    let device = x.device();
    let ct = Tensor::<4>::from_data(TensorData::new(cos, [pb, 1, s, half]), &device);
    let st = Tensor::<4>::from_data(TensorData::new(sin, [pb, 1, s, half]), &device);
    rotate(p, x, ct, st)
}

/// RoPE on one decode token `x [1, heads, 1, head_dim]` at the text position the device step buffer
/// `step_pos` ([`konyok_ops::step`]) holds (`pos0`): the angles are rows of the persistent
/// [`device_table`], gathered on the device, so a recorded launch sequence stays valid at the next
/// position (graph replay). The values are those of [`apply`] at `text_pos(pos0)`.
pub fn apply_step(
    p: &RopeParams,
    conv: FreqConvention,
    x: Tensor<4>,
    pos0: usize,
    step_pos: &Tensor<1, Int>,
) -> Result<Tensor<4>> {
    let [b, _, s, d] = x.dims();
    p.check(d)?;
    if b != 1 || s != 1 {
        return Err(Error::InvalidInput(format!(
            "rope step: input {:?} is not one token",
            x.dims()
        )));
    }
    let half = p.n_rot / 2;
    let (c, sn) = device_table(p, conv, pos0 + 1, &x.device())?;
    let n = c.dims()[0] / half;
    let idx = step_pos.clone().narrow(0, konyok_ops::step::POS, 1);
    let row = |t: Tensor<1>| {
        t.reshape([n, half])
            .select(0, idx.clone())
            .reshape([1, 1, 1, half])
    };
    rotate(p, x, row(c), row(sn))
}

/// The rotation of `x` by the angles `ct`, `st` (`[pb, 1, s, n_rot/2]`).
fn rotate(p: &RopeParams, x: Tensor<4>, ct: Tensor<4>, st: Tensor<4>) -> Result<Tensor<4>> {
    let [b, h, s, d] = x.dims();
    let half = p.n_rot / 2;
    let rot = x.clone().narrow(3, 0, p.n_rot);
    let (x0, x1) = match p.kind {
        RopeKind::Normal => {
            let r = rot.reshape([b, h, s * half, 2]);
            (
                r.clone().narrow(3, 0, 1).reshape([b, h, s, half]),
                r.narrow(3, 1, 1).reshape([b, h, s, half]),
            )
        }
        RopeKind::Neox | RopeKind::Multi { .. } | RopeKind::Grid { .. } => {
            (rot.clone().narrow(3, 0, half), rot.narrow(3, half, half))
        }
    };
    let y0 = x0.clone() * ct.clone() - x1.clone() * st.clone();
    let y1 = x0 * st + x1 * ct;
    let rotated = match p.kind {
        RopeKind::Normal => Tensor::cat(
            vec![
                y0.reshape([b, h, s * half, 1]),
                y1.reshape([b, h, s * half, 1]),
            ],
            3,
        )
        .reshape([b, h, s, p.n_rot]),
        RopeKind::Neox | RopeKind::Multi { .. } | RopeKind::Grid { .. } => {
            Tensor::cat(vec![y0, y1], 3)
        }
    };
    if p.n_rot == d {
        Ok(rotated)
    } else {
        Ok(Tensor::cat(
            vec![rotated, x.narrow(3, p.n_rot, d - p.n_rot)],
            3,
        ))
    }
}

/// Where the heads of one projection output sit: head `h` of token `r` of `src` (`[tokens,
/// row_stride]`) starts at `r·row_stride + h·head_stride + head_off` and is `head_dim` wide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadLayout {
    pub heads: usize,
    pub head_dim: usize,
    pub head_stride: usize,
    pub head_off: usize,
}

/// The `ints` of the fused norm + rope launches (`[row_stride, head_stride, head_off, row0, n_tok,
/// pos0, n_rot, heads, head_dim]`) for the heads `layout` of rows `rows` of `src` with weight `w`;
/// `Error::InvalidInput` where they do not fit `src` (the checks of [`norm_rope_heads`]).
pub(crate) fn head_ints(
    p: &RopeParams,
    src: &Tensor<2>,
    layout: HeadLayout,
    w: &Tensor<1>,
    rows: &std::ops::Range<usize>,
    pos0: usize,
) -> Result<[usize; 9]> {
    let [tokens, row_stride] = src.dims();
    let HeadLayout {
        heads,
        head_dim,
        head_stride,
        head_off,
    } = layout;
    p.check(head_dim)?;
    if heads == 0
        || rows.end > tokens
        || rows.is_empty()
        || head_off + head_dim > head_stride.max(head_dim)
        || (heads - 1) * head_stride + head_off + head_dim > row_stride
        || w.dims() != [head_dim]
    {
        return Err(Error::InvalidInput(format!(
            "norm_rope: src {:?}, rows {rows:?}, {layout:?}, weight {:?}",
            src.dims(),
            w.dims()
        )));
    }
    Ok([
        row_stride,
        head_stride,
        head_off,
        rows.start,
        rows.len(),
        pos0,
        p.n_rot,
        heads,
        head_dim,
    ])
}

/// RMSNorm (weight `w`, `eps`) + RoPE of the heads of one sequence's rows `rows` of `src`, at the
/// text positions `pos0 ..`, as ONE CubeCL kernel writing `[1, heads, rows.len(), head_dim]`
/// head-major (qwen35's q/k path: the de-interleave, the norm, the head-major copy and the rotation
/// in one launch; the angles come from a device table built once per parameter set, see
/// [`device_table`]). `Ok(None)` when the fused kernels do not apply (not a CubeCL device,
/// `KONYOK_UNFUSED=1`, a multi-section RoPE whose sections are not text positions is never asked for
/// here): the caller then composes `rms_norm` + [`apply`]. The table is the one [`apply`] builds
/// per call ([`cos_sin`] of `text_pos(p)`), so the angles are bit-identical.
#[allow(clippy::too_many_arguments)]
pub fn norm_rope_heads(
    p: &RopeParams,
    conv: FreqConvention,
    src: &Tensor<2>,
    layout: HeadLayout,
    rows: std::ops::Range<usize>,
    pos0: usize,
    w: &Tensor<1>,
    eps: f32,
) -> Result<Option<Tensor<4>>> {
    let ints = head_ints(p, src, layout, w, &rows, pos0)?;
    if !konyok_ops::tensor::use_fused(&src.device(), konyok_ops::tensor::Fusion::Rope)
        || layout.head_dim > 256
        || matches!(p.kind, RopeKind::Grid { .. })
    {
        return Ok(None);
    }
    let n = rows.len();
    let (cos_t, sin_t) = device_table(p, conv, pos0 + n, &src.device())?;
    Ok(fused_norm_rope(
        src.clone(),
        w.clone(),
        cos_t,
        sin_t,
        step_pos(&src.device(), pos0, n),
        ints,
        eps,
        !matches!(p.kind, RopeKind::Normal),
    ))
}

/// One projection output of a pair launch: the rows, where its heads sit and the norm weight.
pub type HeadSource<'a> = (&'a Tensor<2>, HeadLayout, &'a Tensor<1>);

/// The rows, the norm weight and the [`head_ints`] of one source, as the kernels take them.
type HeadLaunch = (Tensor<2>, Tensor<1>, [usize; 9]);

/// `(cos, sin)` of [`device_table`].
type AngleTable = (Tensor<1>, Tensor<1>);

/// The inputs the fused pair kernels share.
struct PairLaunch {
    first: HeadLaunch,
    second: HeadLaunch,
    angles: AngleTable,
}

/// Check both sources and build the angle table; `Ok(None)` where the fused pair kernels do not
/// run.
fn pair_launch(
    p: &RopeParams,
    conv: FreqConvention,
    first: HeadSource<'_>,
    second: HeadSource<'_>,
    rows: &std::ops::Range<usize>,
    first_position: usize,
) -> Result<Option<PairLaunch>> {
    let first_ints = head_ints(p, first.0, first.1, first.2, rows, first_position)?;
    let second_ints = head_ints(p, second.0, second.1, second.2, rows, first_position)?;
    let device = first.0.device();
    if !konyok_ops::tensor::use_fused(&device, konyok_ops::tensor::Fusion::Rope)
        || matches!(p.kind, RopeKind::Grid { .. })
        || first.1.head_dim > 256
        || first.1.head_dim != second.1.head_dim
        || std::env::var_os("KONYOK_UNFUSED_ROPE_PAIR").is_some()
    {
        return Ok(None);
    }
    let angles = device_table(p, conv, first_position + rows.len(), &device)?;
    Ok(Some(PairLaunch {
        first: (first.0.clone(), first.2.clone(), first_ints),
        second: (second.0.clone(), second.2.clone(), second_ints),
        angles,
    }))
}

/// [`norm_rope_heads`] of two sources over the same rows and positions (q and k of one attention
/// layer) in one kernel launch. `Ok(None)` where the fused kernel does not run; the outputs are
/// bit-identical to two [`norm_rope_heads`] calls.
#[allow(clippy::too_many_arguments)]
pub fn norm_rope_heads_pair(
    p: &RopeParams,
    conv: FreqConvention,
    a: HeadSource<'_>,
    b: HeadSource<'_>,
    rows: std::ops::Range<usize>,
    pos0: usize,
    eps: f32,
) -> Result<Option<(Tensor<4>, Tensor<4>)>> {
    let Some(launch) = pair_launch(p, conv, a, b, &rows, pos0)? else {
        return Ok(None);
    };
    Ok(fused_norm_rope_pair(
        launch.first,
        launch.second,
        launch.angles,
        step_pos(&a.0.device(), pos0, rows.len()),
        eps,
        !matches!(p.kind, RopeKind::Normal),
    ))
}

/// [`norm_rope_heads_pair`] with the layer's KV append in the same launch: `v` `[heads_b, n, d]`
/// and the rotated k stored at rows `row ..` of page `page` of `pools`, rounded to `dtype`. For
/// the one token of the active decode step (`konyok_ops::step`) the position, the row and (with
/// `table`, the sequence's device block table) the page are read on the device, so a recorded
/// step replays at every position. `Ok(None)` where the fused kernel does not run.
#[allow(clippy::too_many_arguments)]
pub fn norm_rope_heads_pair_kv(
    p: &RopeParams,
    conv: FreqConvention,
    a: HeadSource<'_>,
    b: HeadSource<'_>,
    rows: std::ops::Range<usize>,
    pos0: usize,
    eps: f32,
    v: &Tensor<3>,
    pools: (&Tensor<4>, &Tensor<4>),
    page: usize,
    row: usize,
    dtype: konyok_core::DType,
    table: Option<&Tensor<1, Int>>,
) -> Result<Option<KvPairOut>> {
    let Some(launch) = pair_launch(p, conv, a, b, &rows, pos0)? else {
        return Ok(None);
    };
    let mode = match dtype {
        konyok_core::DType::F32 => 0,
        konyok_core::DType::F16 => 1,
        konyok_core::DType::BF16 => 2,
        _ => return Ok(None),
    };
    if std::env::var_os("KONYOK_UNFUSED_ROPE_KV").is_some() {
        return Ok(None);
    }
    Ok(fused_norm_rope_pair_kv(
        launch.first,
        launch.second,
        launch.angles,
        v.clone(),
        (pools.0.clone(), pools.1.clone()),
        [page, row, mode],
        table.cloned(),
        eps,
        !matches!(p.kind, RopeKind::Normal),
    ))
}

/// `(q, k, k_pool, v_pool)` of [`norm_rope_heads_pair_kv`].
pub type KvPairOut = (Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>);

/// A launch wrapper over a `crate::cube` kernel: its body with a CubeCL runtime compiled in, `None`
/// without one.
macro_rules! cube_launch {
    ($(#[$meta:meta])* fn $name:ident($($arg:ident: $input:ty),* $(,)?) -> Option<$output:ty> $body:block) => {
        konyok_backend::with_cube! {
            $(#[$meta])*
            fn $name($($arg: $input),*) -> Option<$output> $body
        }
        konyok_backend::without_cube! {
            $(#[$meta])*
            #[allow(unused_variables)]
            fn $name($($arg: $input),*) -> Option<$output> {
                None
            }
        }
    };
}

cube_launch! {
    #[allow(clippy::too_many_arguments)]
    fn fused_norm_rope_pair_kv(
        a: HeadLaunch,
        b: HeadLaunch,
        angles: AngleTable,
        v: Tensor<3>,
        pools: (Tensor<4>, Tensor<4>),
        at: [usize; 3],
        table: Option<Tensor<1, Int>>,
        eps: f32,
        rotate_half: bool,
    ) -> Option<KvPairOut> {
        crate::cube::norm_rope_pair_kv(a, b, angles.0, angles.1, eps, rotate_half, v, pools, at, table)
    }
}

/// The position input of the fused kernels: the step buffer read on the device
/// (`konyok_ops::step`) for the one-token step it holds, else the launch argument (the buffer is
/// then passed unread).
fn step_pos(dev: &burn::tensor::Device, pos0: usize, n: usize) -> (Tensor<1, Int>, bool) {
    match konyok_ops::step::active(dev, pos0).filter(|_| n == 1) {
        Some(t) => (t, true),
        None => (konyok_ops::step::buffer(dev), false),
    }
}

cube_launch! {
    fn fused_norm_rope_pair(
        a: HeadLaunch,
        b: HeadLaunch,
        angles: AngleTable,
        pos: (Tensor<1, Int>, bool),
        eps: f32,
        neox: bool,
    ) -> Option<(Tensor<4>, Tensor<4>)> {
        crate::cube::norm_rope_pair(a, b, angles.0, angles.1, pos, eps, neox)
    }
}

cube_launch! {
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::unnecessary_wraps)]
    fn fused_norm_rope(
        src: Tensor<2>,
        w: Tensor<1>,
        cos_t: Tensor<1>,
        sin_t: Tensor<1>,
        pos: (Tensor<1, Int>, bool),
        ints: [usize; 9],
        eps: f32,
        neox: bool,
    ) -> Option<Tensor<4>> {
        Some(crate::cube::norm_rope(src, w, cos_t, sin_t, pos, ints, eps, neox))
    }
}

struct DeviceTable {
    params: RopeParams,
    conv: FreqConvention,
    device: burn::tensor::Device,
    positions: usize,
    cos: Tensor<1>,
    sin: Tensor<1>,
}

static TABLES: std::sync::Mutex<Vec<DeviceTable>> = std::sync::Mutex::new(Vec::new());

static RESERVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Make every later [`device_table`] cover at least `positions` (a decode graph's context): the
/// table then never grows (a new allocation) while a recorded step that reads it is replayed.
/// Values do not depend on the table's size. Only ever raises the floor.
pub fn reserve_positions(positions: usize) {
    RESERVED.fetch_max(positions, std::sync::atomic::Ordering::Relaxed);
}

/// The positions [`reserve_positions`] asked for so far (the least a device table holds).
pub fn reserved_positions() -> usize {
    RESERVED.load(std::sync::atomic::Ordering::Relaxed)
}

/// `(cos, sin)` of text positions `0 .. ≥ need`, `[positions · n_rot/2]` row-major, on `device`:
/// built on the host with [`cos_sin`] (so bit-identical to [`apply`]'s per-call table), uploaded
/// once per `(params, convention, device)` and grown by doubling (at least 4096 positions, at
/// least [`reserve_positions`]).
pub fn device_table(
    p: &RopeParams,
    conv: FreqConvention,
    need: usize,
    device: &burn::tensor::Device,
) -> Result<(Tensor<1>, Tensor<1>)> {
    let need = need.max(RESERVED.load(std::sync::atomic::Ordering::Relaxed));
    let mut tables = TABLES
        .lock()
        .map_err(|_| Error::Internal("rope table cache poisoned".into()))?;
    if let Some(t) = tables
        .iter()
        .find(|t| t.params == *p && t.conv == conv && t.device == *device && t.positions >= need)
    {
        return Ok((t.cos.clone(), t.sin.clone()));
    }
    let positions = need.next_power_of_two().max(4096);
    let half = p.n_rot / 2;
    let mut cos = Vec::with_capacity(positions * half);
    let mut sin = Vec::with_capacity(positions * half);
    for pos in 0..positions {
        let (c, s) = cos_sin(p, conv, text_pos(pos as i64))?;
        cos.extend(c);
        sin.extend(s);
    }
    let n = positions * half;
    let cos = Tensor::<1>::from_data(TensorData::new(cos, [n]), device);
    let sin = Tensor::<1>::from_data(TensorData::new(sin, [n]), device);
    tables.retain(|t| !(t.params == *p && t.conv == conv && t.device == *device));
    tables.push(DeviceTable {
        params: p.clone(),
        conv,
        device: device.clone(),
        positions,
        cos: cos.clone(),
        sin: sin.clone(),
    });
    Ok((cos, sin))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn position_zero_is_identity() {
        let p = RopeParams {
            kind: RopeKind::Neox,
            n_rot: 4,
            theta: 10000.0,
            freq_scale: 1.0,
        };
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        apply_ref(&p, 0, &mut x).unwrap();
        assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
        apply_ref(&p, 3, &mut x).unwrap();
        let norm: f32 = x.iter().map(|v| v * v).sum();
        assert!((norm - 30.0).abs() < 1e-4);
    }

    #[test]
    fn imrope_sections_interleave_and_text_equals_neox() {
        let k = RopeKind::Multi {
            sections: [11, 11, 10, 0],
            interleaved: true,
        };
        let streams: Vec<usize> = (0..32).map(|i| stream_of_pair(&k, i)).collect();
        assert_eq!(&streams[..6], &[0, 1, 2, 0, 1, 2]);
        assert_eq!(streams[30], 0, "sector 30: 30 % 3 == 0 and 30 < 3 * 11");
        assert_eq!(streams[31], 1, "sector 31: 31 % 3 == 1 and 31 < 3 * 11");
        let mrope = RopeKind::Multi {
            sections: [11, 11, 10, 0],
            interleaved: false,
        };
        assert_eq!(stream_of_pair(&mrope, 10), 0);
        assert_eq!(stream_of_pair(&mrope, 11), 1);
        assert_eq!(stream_of_pair(&mrope, 22), 2);
        let p = RopeParams::qwen35(64, 1e7, [11, 11, 10, 0]);
        let n = RopeParams {
            kind: RopeKind::Neox,
            ..p.clone()
        };
        let x0 = data(256, 9);
        let (mut a, mut b) = (x0.clone(), x0.clone());
        rope_ref(&p, FreqConvention::Ggml, text_pos(77), &mut a).unwrap();
        rope_ref(&n, FreqConvention::Ggml, text_pos(77), &mut b).unwrap();
        assert_eq!(a, b);
        assert_eq!(&a[64..], &x0[64..], "dims past n_rot pass through");
        let mut c = x0.clone();
        rope_ref(&p, FreqConvention::Ggml, [77, 5, 9, 0], &mut c).unwrap();
        assert_ne!(a, c);
    }

    #[test]
    fn tensor_apply_matches_reference_for_every_kind() {
        let kinds = [
            RopeParams::modernbert(16, 160_000.0),
            RopeParams {
                kind: RopeKind::Normal,
                n_rot: 8,
                theta: 10_000.0,
                freq_scale: 0.5,
            },
            RopeParams::qwen35(8, 1e7, [2, 1, 1, 0]),
        ];
        for p in kinds {
            for conv in [FreqConvention::Ggml, FreqConvention::Hf] {
                let x = data(2 * 3 * 5 * 16, 4);
                let pos: Vec<RopePos> = (0..10).map(|i| [i * 7 + 3, i, 2 * i, 0]).collect();
                let got = konyok_ops::tensor::to_host(
                    apply(&p, conv, t4(x.clone(), [2, 3, 5, 16]), &pos).unwrap(),
                )
                .unwrap();
                let mut want = x.clone();
                for b in 0..2 {
                    for h in 0..3 {
                        for s in 0..5 {
                            let o = ((b * 3 + h) * 5 + s) * 16;
                            rope_ref(&p, conv, pos[b * 5 + s], &mut want[o..o + 16]).unwrap();
                        }
                    }
                }
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                        "{p:?} {conv:?}: {g} vs {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn bad_params_are_errors() {
        let mut x = vec![0.0f32; 8];
        let p = RopeParams::modernbert(10, 1e4);
        assert!(rope_ref(&p, FreqConvention::Hf, text_pos(1), &mut x).is_err());
        let odd = RopeParams {
            n_rot: 3,
            ..RopeParams::modernbert(8, 1e4)
        };
        assert!(rope_ref(&odd, FreqConvention::Hf, text_pos(1), &mut x).is_err());
        let sec = RopeParams::qwen35(8, 1e7, [3, 3, 0, 0]);
        assert!(rope_ref(&sec, FreqConvention::Ggml, text_pos(1), &mut x).is_err());
        let ok = RopeParams::modernbert(8, 1e4);
        assert!(
            apply(
                &ok,
                FreqConvention::Hf,
                t4(vec![0.0; 16], [1, 1, 2, 8]),
                &[text_pos(0)]
            )
            .is_err()
        );
    }
}
