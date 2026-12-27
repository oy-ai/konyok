// SPDX-License-Identifier: Apache-2.0

//! Core ops on burn tensors (any backend). Each matches its [`reference`](crate::reference) twin
//! within 1e-6 relative (conformance `kernels::tensor_ops_match_references`, on flex and, with
//! `KONYOK_CI_FEATURES=1`, on cube-cpu).
//!
//! These are compositions of burn ops (no CUDA-only path). Where a fused CubeCL kernel exists it is
//! chosen inside the function on CubeCL devices (`crate::cube`, compiled only with a cube runtime);
//! the composition stays the Flex path and the autodiff path.
//!
//! Functions that can be handed a bad shape validate it and return `Err` *before* calling burn
//! (burn panics on shape mismatches). [`rms_norm`] and [`swiglu`] keep their infallible signatures
//! for callers that validated already (`konyok_graph::blocks`); [`try_rms_norm`] / [`glu`] check.

use crate::reference::{GELU_COEF_A, SQRT_2_INV, SQRT_2_OVER_PI};
use burn::tensor::{Int, Tensor, TensorData, activation};
use konyok_core::{Error, Result};

fn last_dim<const D: usize>(what: &str, x: &Tensor<D>) -> Result<usize> {
    let dims = x.dims();
    match dims.last() {
        Some(&n) if n > 0 => Ok(n),
        _ => Err(Error::InvalidInput(format!(
            "{what}: input shape {dims:?} has no non-empty last dimension"
        ))),
    }
}

fn same_shape<const D: usize>(what: &str, a: &Tensor<D>, b: &Tensor<D>) -> Result<()> {
    if a.dims() != b.dims() {
        return Err(Error::InvalidInput(format!(
            "{what}: shapes {:?} and {:?} differ",
            a.dims(),
            b.dims()
        )));
    }
    Ok(())
}

/// Sum of squares over the last dimension, keeping it (`[.., 1]`). Summed in two levels (blocks of
/// 64, then the block sums) so f32 rounding stays ~1e-7 relative on 5120-wide rows whatever order
/// the backend's reduction uses.
fn sum_sq_last<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let dims = x.dims();
    let n = dims[D - 1];
    let sq = x.clone() * x;
    const BLK: usize = 64;
    if n > BLK && n.is_multiple_of(BLK) {
        let rows: usize = dims[..D - 1].iter().product();
        let partial = sq.reshape([rows, n / BLK, BLK]).sum_dim(2);
        let total = partial.sum_dim(1);
        let mut out = dims;
        out[D - 1] = 1;
        total.reshape(out)
    } else {
        sq.sum_dim(D - 1)
    }
}

konyok_backend::with_cube! {
    /// The fused CubeCL RMSNorm when `x` lives on a CubeCL device without autodiff.
    fn fused_rms_norm<const D: usize>(x: &Tensor<D>, w: &Tensor<1>, eps: f64) -> Option<Tensor<D>> {
        crate::cube::is_cube(&x.device()).then(|| crate::cube::rms_norm(x.clone(), w.clone(), eps))
    }

    /// The fused CubeCL LayerNorm on a CubeCL device without autodiff.
    fn fused_layer_norm<const D: usize>(x: &Tensor<D>, w: &Tensor<1>, b: &Option<Tensor<1>>, eps: f64) -> Option<Tensor<D>> {
        crate::cube::is_cube(&x.device()).then(|| crate::cube::layer_norm(x.clone(), w.clone(), b.clone(), eps))
    }

    /// The fused CubeCL FWHT on a CubeCL device without autodiff.
    fn fused_fwht<const D: usize>(x: &Tensor<D>, block: usize) -> Option<Tensor<D>> {
        crate::cube::is_cube(&x.device()).then(|| crate::cube::fwht(x.clone(), block))
    }
}

konyok_backend::without_cube! {
    fn fused_rms_norm<const D: usize>(_x: &Tensor<D>, _w: &Tensor<1>, _eps: f64) -> Option<Tensor<D>> {
        None
    }

    fn fused_layer_norm<const D: usize>(_x: &Tensor<D>, _w: &Tensor<1>, _b: &Option<Tensor<1>>, _eps: f64) -> Option<Tensor<D>> {
        None
    }

    fn fused_fwht<const D: usize>(_x: &Tensor<D>, _block: usize) -> Option<Tensor<D>> {
        None
    }
}

/// The fused light-op kernels, each switchable on its own (A/B and numerics bisection).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fusion {
    /// q/k RMSNorm + RoPE in place (`konyok_attn::rope::norm_rope_heads`).
    Rope,
    /// The in-place KV round-and-store ([`kv_store`]) and the single-page contiguous cache.
    Kv,
    /// The split-K merge kernel of `attn_flash_cube`.
    Combine,
    /// [`sigmoid_gate`].
    Gate,
    /// [`gdn_qkv`].
    GdnQkv,
    /// [`rms_norm_gated`].
    NormGated,
    /// [`swiglu`].
    Swiglu,
    /// [`hadamard_fused`].
    Hadamard,
    /// The producer + Hadamard kernels ([`norm_hadamard`], [`swiglu_hadamard`],
    /// [`gate_hadamard`], [`norm_gated_hadamard`]): a folded matmul's input written by the kernel
    /// that produces it. Needs [`Fusion::Hadamard`] too.
    Prologue,
    /// The single-kernel GDN decode step (`konyok_gdn` `GdnKernel::decode_fused`: conv, SiLU, q/k
    /// L2 norm, delta rule, gated RMSNorm).
    GdnDecode,
    /// A GDN layer's four input GEMVs (qkv, z on the folded input; `ssm_beta`, `ssm_alpha` plain)
    /// in one launch (`konyok_quant` `QMatmulKernel::matmul_many_with_plain`).
    GemvPlain,
    /// Several-token pair GEMVs (speculative verify) on activations pre-scaled once per launch
    /// with each unit's codes converted once for all tokens (`konyok_quant` `qgemv_pairs_tok`).
    GemvTok,
    /// The nGPT row kernels ([`ngpt_residual`], [`glu_norm`]): Dory's residual (three norms and
    /// the lerp) and its scaled GLU + norm, one launch each.
    Ngpt,
}

impl Fusion {
    pub const ALL: [Fusion; 13] = [
        Fusion::Rope,
        Fusion::Kv,
        Fusion::Combine,
        Fusion::Gate,
        Fusion::GdnQkv,
        Fusion::NormGated,
        Fusion::Swiglu,
        Fusion::Hadamard,
        Fusion::Prologue,
        Fusion::GdnDecode,
        Fusion::GemvPlain,
        Fusion::GemvTok,
        Fusion::Ngpt,
    ];

    /// The name `KONYOK_UNFUSED` lists.
    pub fn name(self) -> &'static str {
        match self {
            Fusion::Rope => "rope",
            Fusion::Kv => "kv",
            Fusion::Combine => "combine",
            Fusion::Gate => "gate",
            Fusion::GdnQkv => "gdn_qkv",
            Fusion::NormGated => "norm_gated",
            Fusion::Swiglu => "swiglu",
            Fusion::Hadamard => "hadamard",
            Fusion::Prologue => "prologue",
            Fusion::GdnDecode => "gdn_decode",
            Fusion::GemvPlain => "gemv_plain",
            Fusion::GemvTok => "gemv_tok",
            Fusion::Ngpt => "ngpt",
        }
    }

    fn bit(self) -> u32 {
        1 << (self as u32)
    }
}

/// Bit set of DISABLED fusions, plus `INIT` once read from the environment.
static UNFUSED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
const INIT: u32 = 1 << 31;

fn unfused_bits() -> u32 {
    use std::sync::atomic::Ordering;
    let v = UNFUSED.load(Ordering::Relaxed);
    if v & INIT != 0 {
        return v;
    }
    let mut bits = INIT;
    let disable = &konyok_config::section::<konyok_config::fixed::Fusion>().disable;
    for name in disable.iter().map(|s| s.trim()) {
        if name == "1" || name == "all" {
            bits |= Fusion::ALL.iter().fold(0, |b, f| b | f.bit());
        }
        if let Some(f) = Fusion::ALL.iter().find(|f| f.name() == name) {
            bits |= f.bit();
        }
    }
    UNFUSED.store(bits, Ordering::Relaxed);
    bits
}

/// Whether fusion `f` is used on CubeCL devices (see [`Fusion`]). All on by default;
/// `KONYOK_UNFUSED=1` (or `all`) turns every one off — the burn compositions, as before the fusion:
/// an A/B in one binary — and `KONYOK_UNFUSED=rope,hadamard` only the ones listed; [`set_fused`]
/// overrides the environment (tests).
pub fn fusion_on(f: Fusion) -> bool {
    unfused_bits() & f.bit() == 0
}

/// Every fusion on ([`fusion_on`] for all of them).
pub fn fused_enabled() -> bool {
    Fusion::ALL.iter().all(|&f| fusion_on(f))
}

/// Turn every fusion on or off for the whole process (overrides `KONYOK_UNFUSED`).
pub fn set_fused(on: bool) {
    let bits = if on {
        0
    } else {
        Fusion::ALL.iter().fold(0, |b, f| b | f.bit())
    };
    UNFUSED.store(INIT | bits, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `device` is a CubeCL device without autodiff (where the fused kernels run).
pub fn is_cube_device(device: &burn::tensor::Device) -> bool {
    is_cube_dev(device)
}

/// [`fusion_on`] on a CubeCL device.
pub fn use_fused(device: &burn::tensor::Device, f: Fusion) -> bool {
    is_cube_device(device) && fusion_on(f)
}

/// [`use_fused`] for a kernel that reads both `left` and `right`: in training one of them may carry
/// gradients and the other not, and a fused kernel has no backward.
fn both_fused<const D: usize>(left: &Tensor<D>, right: &Tensor<D>, fusion: Fusion) -> bool {
    [left, right]
        .iter()
        .all(|operand| use_fused(&operand.device(), fusion))
}

konyok_backend::with_cube! {
    fn is_cube_dev(device: &burn::tensor::Device) -> bool {
        crate::cube::is_cube(device)
    }
    /// See `cube::half_kv_pool`: F16 KV pools stored as f16 here.
    pub fn half_kv_pool(device: &burn::tensor::Device) -> bool {
        crate::cube::half_kv_pool(device)
    }
}

konyok_backend::without_cube! {
    fn is_cube_dev(_device: &burn::tensor::Device) -> bool {
        false
    }
    pub fn half_kv_pool(_device: &burn::tensor::Device) -> bool {
        false
    }
}

/// `a · sigmoid(g)` where element `i` of `a` (`[rows, cols]`, rows of `width`-wide groups) is
/// gated by `g_src[(i / width) · g_stride + g_off + i % width]` (`g_src`: `[rows, cols / width ·
/// g_stride]`): a gate interleaved with another tensor (qwen35's per-head query/gate) is read in
/// place. One kernel where [`use_fused`]; otherwise the narrow + [`sigmoid`] + multiply composition.
pub fn sigmoid_gate(
    a: Tensor<2>,
    g_src: Tensor<2>,
    width: usize,
    g_stride: usize,
    g_off: usize,
) -> Result<Tensor<2>> {
    let [rows, cols] = a.dims();
    let [g_rows, g_cols] = g_src.dims();
    if width == 0
        || !cols.is_multiple_of(width)
        || g_off + width > g_stride
        || g_rows != rows
        || g_cols != cols / width * g_stride
    {
        return Err(Error::InvalidInput(format!(
            "sigmoid_gate: a {:?}, gate source {:?}, width {width}, stride {g_stride}, offset {g_off}",
            a.dims(),
            g_src.dims()
        )));
    }
    if both_fused(&a, &g_src, Fusion::Gate) {
        return Ok(fused::sigmoid_gate(a, g_src, width, g_stride, g_off));
    }
    let groups = cols / width;
    let g = g_src
        .reshape([rows, groups, g_stride])
        .narrow(2, g_off, width)
        .reshape([rows, cols]);
    Ok(a * sigmoid(g))
}

/// nGPT residual over rows (`x`, `f`: `[rows, n]`; `alpha`, `w`: `[n]`): `a = norm(x)`,
/// `y = norm(a + (norm(f) − a) · alpha)`, and with `renorm` `norm(y)` once more, where
/// `norm = rms_norm(·, w, eps)` (Dory's layer residual and loop-end norm). One kernel where
/// [`use_fused`] ([`Fusion::Ngpt`]); otherwise the composition, op for op.
pub fn ngpt_residual(
    x: Tensor<2>,
    f: Tensor<2>,
    alpha: Tensor<1>,
    w: Tensor<1>,
    eps: f64,
    renorm: bool,
) -> Result<Tensor<2>> {
    same_shape("ngpt_residual", &x, &f)?;
    let n = last_dim("ngpt_residual", &x)?;
    if w.dims() != [n] || alpha.dims() != [n] {
        return Err(Error::InvalidInput(format!(
            "ngpt_residual: weight {:?}, alpha {:?} for rows of {n}",
            w.dims(),
            alpha.dims()
        )));
    }
    if both_fused(&x, &f, Fusion::Ngpt) {
        return Ok(fused::ngpt_residual(x, f, alpha, w, eps, renorm));
    }
    let a = rms_norm(x, w.clone(), eps);
    let b = rms_norm(f, w.clone(), eps);
    let y = rms_norm(a.clone() + (b - a) * alpha.unsqueeze::<2>(), w.clone(), eps);
    Ok(if renorm { rms_norm(y, w, eps) } else { y })
}

/// `rms_norm(act(g · gs) · (u [· us]), w, eps)` over rows (`g`, `u`: `[rows, n]`; `gs`, `us`,
/// `w`: `[n]`), `act` = SiLU, or sigmoid with `sigmoid` (nGPT's scaled SwiGLU and its gated
/// attention output). One kernel where [`use_fused`] ([`Fusion::Ngpt`]); otherwise the
/// composition.
#[allow(clippy::too_many_arguments)]
pub fn glu_norm(
    g: Tensor<2>,
    gs: Tensor<1>,
    u: Tensor<2>,
    us: Option<Tensor<1>>,
    w: Tensor<1>,
    eps: f64,
    sigmoid: bool,
) -> Result<Tensor<2>> {
    same_shape("glu_norm", &g, &u)?;
    let n = last_dim("glu_norm", &g)?;
    if w.dims() != [n] || gs.dims() != [n] || us.as_ref().is_some_and(|s| s.dims() != [n]) {
        return Err(Error::InvalidInput(format!(
            "glu_norm: a weight or scale is not [{n}]"
        )));
    }
    if both_fused(&g, &u, Fusion::Ngpt) {
        return Ok(fused::glu_norm(g, gs, u, us, w, eps, sigmoid));
    }
    let gv = g * gs.unsqueeze::<2>();
    let a = if sigmoid {
        activation::sigmoid(gv)
    } else {
        activation::silu(gv)
    };
    let uv = match us {
        Some(s) => u * s.unsqueeze::<2>(),
        None => u,
    };
    Ok(rms_norm(a * uv, w, eps))
}

/// `silu(z) · rms_norm(x, w)` over rows (`x`, `z`: `[rows, n]`, `w`: `[n]`): qwen35's gated norm.
/// One kernel where [`use_fused`]; otherwise [`rms_norm`] then [`swiglu`].
pub fn rms_norm_gated(x: Tensor<2>, w: Tensor<1>, z: Tensor<2>, eps: f64) -> Result<Tensor<2>> {
    same_shape("rms_norm_gated", &x, &z)?;
    let n = last_dim("rms_norm_gated", &x)?;
    if w.dims() != [n] {
        return Err(Error::InvalidInput(format!(
            "rms_norm_gated: weight {:?} for rows of {n}",
            w.dims()
        )));
    }
    if both_fused(&x, &z, Fusion::NormGated) {
        return Ok(fused::rms_norm_gated(x, w, z, eps));
    }
    Ok(swiglu(z, rms_norm(x, w, eps)))
}

/// GDN q/k/v after the short conv, fused (where [`use_fused`]; `None` elsewhere — the caller
/// composes [`silu`], [`l2_norm`] and narrows): `conv` `[tokens, (2·nk + nv)·d]` → SiLU, q and k
/// L2-normalised per head, as `[tokens, nk, d]`, `[tokens, nk, d]`, `[tokens, nv, d]`.
#[allow(clippy::type_complexity)]
pub fn gdn_qkv(
    conv: &Tensor<2>,
    nk: usize,
    nv: usize,
    d: usize,
    eps: f64,
) -> Result<Option<(Tensor<3>, Tensor<3>, Tensor<3>)>> {
    let [_, ch] = conv.dims();
    if d == 0 || ch != (2 * nk + nv) * d {
        return Err(Error::InvalidInput(format!(
            "gdn_qkv: conv {:?} for {nk} + {nk} + {nv} heads of {d}",
            conv.dims()
        )));
    }
    if !use_fused(&conv.device(), Fusion::GdnQkv) {
        return Ok(None);
    }
    Ok(Some(fused::gdn_qkv(conv.clone(), nk, nv, d, eps)))
}

/// The Hadamard input transform (`[rows, n]`; forward: grouped permutation, signs, FWHT;
/// `inverse`: FWHT, then signs — `konyok_graph::transform`'s order) in ONE kernel where [`use_fused`]
/// (bit-exact with the host path); `None` elsewhere. `block` must be a power of two dividing `n`,
/// `signs` `[n]`.
pub fn hadamard_fused(
    x: &Tensor<2>,
    signs: Option<&Tensor<1>>,
    block: usize,
    perm: Option<(usize, usize, usize)>,
    inverse: bool,
) -> Result<Option<Tensor<2>>> {
    let [_, n] = x.dims();
    if block == 0 || !block.is_power_of_two() || !n.is_multiple_of(block) {
        return Err(Error::InvalidInput(format!(
            "hadamard: block {block} must be a power of two dividing {n}"
        )));
    }
    if signs.is_some_and(|s| s.dims() != [n]) {
        return Err(Error::InvalidInput(format!(
            "hadamard: signs for {n} features"
        )));
    }
    if let Some((hd, nk, rep)) = perm.filter(|p| p.2 > 1)
        && hd.checked_mul(nk).and_then(|v| v.checked_mul(rep)) != Some(n)
    {
        return Err(Error::InvalidInput(format!(
            "hadamard: grouped permutation ({hd}, {nk}, {rep}) does not cover {n} features"
        )));
    }
    if !use_fused(&x.device(), Fusion::Hadamard) || block > 8192 {
        return Ok(None);
    }
    Ok(Some(fused::hadamard(
        x.clone(),
        signs.cloned(),
        block,
        perm,
        inverse,
    )))
}

/// A forward Hadamard input transform as the producer + Hadamard kernels take it: `block` (a power
/// of two), the `[n]` signs on the device, the grouped permutation `(hd, nk, rep)` (`rep > 1`).
#[derive(Debug, Clone)]
pub struct HadamardArgs {
    pub block: usize,
    pub signs: Option<Tensor<1>>,
    pub perm: Option<(usize, usize, usize)>,
    /// The consumer takes the transformed activations as f16 (a half-activation prefill GEMM,
    /// `konyok_graph`'s `Linear::device_hadamard_for`): the fused producers then write them as f16
    /// (round to nearest even, the conversion the GEMM would apply) instead of f32. The consumer
    /// then also never reads its untransformed input's values (no bias, no adapter rows: only
    /// its shape), so [`swiglu_hadamard`], [`gate_hadamard`] and [`norm_gated_hadamard`] skip
    /// writing their first output (`mid`, `gated`, `y`: same shape, contents undefined).
    /// [`norm_hadamard`] still writes `normed` (a GDN layer's plain alpha/beta GEMMs read it)
    /// unless `skip_normed`.
    pub half: bool,
    /// With `half`: [`norm_hadamard`] leaves `normed` unwritten (the caller passes it only to
    /// linears that read the transformed input, e.g. an FFN's or an attention block's input).
    pub skip_normed: bool,
}

/// The Hadamard block the producer + Hadamard kernels take: one cube of 256 units, four elements
/// each (the RMSNorm reductions they reproduce use 256 units). Other blocks keep the separate
/// kernels.
pub const PROLOGUE_BLOCK: usize = 1024;

impl HadamardArgs {
    fn perm(&self) -> Option<(usize, usize, usize)> {
        self.perm.filter(|p| p.2 > 1)
    }

    /// Whether a fused producer may run on `device` for rows of `n` (the kernels' block, the signs
    /// cover `n`).
    pub fn fusable(&self, device: &burn::tensor::Device, n: usize) -> bool {
        use_fused(device, Fusion::Hadamard)
            && use_fused(device, Fusion::Prologue)
            && self.block == PROLOGUE_BLOCK
            && n.is_multiple_of(self.block)
            && self.signs.as_ref().is_none_or(|s| s.dims() == [n])
    }
}

/// `a (+ b)` → [`rms_norm`] (`w`) → the Hadamard input transform `h` (no permutation), in ONE
/// kernel where [`use_fused`] (`Prologue` and `Hadamard`); bit-identical to the add, the fused
/// RMSNorm and [`hadamard_fused`]. Returns `(a + b` if `b`, `normed, transformed)`; `None` where
/// not fused (the caller composes).
#[allow(clippy::type_complexity)]
pub fn norm_hadamard(
    a: &Tensor<2>,
    b: Option<&Tensor<2>>,
    w: &Tensor<1>,
    eps: f64,
    h: &HadamardArgs,
) -> Result<Option<(Option<Tensor<2>>, Tensor<2>, Tensor<2>)>> {
    let n = last_dim("norm_hadamard", a)?;
    if let Some(b) = b {
        same_shape("norm_hadamard", a, b)?;
    }
    if w.dims() != [n] {
        return Err(Error::InvalidInput(format!(
            "norm_hadamard: weight {:?} for rows of {n}",
            w.dims()
        )));
    }
    let graph_free = b.is_none_or(|b| is_cube_device(&b.device()));
    if h.perm().is_some() || !graph_free || !h.fusable(&a.device(), n) {
        return Ok(None);
    }
    Ok(Some(fused::norm_hadamard(
        a.clone(),
        b.cloned(),
        w.clone(),
        h.signs.clone(),
        h.block,
        eps,
        [h.half, h.half && h.skip_normed],
    )))
}

/// [`swiglu`] → the Hadamard input transform (no permutation) in ONE kernel where fused (see
/// [`norm_hadamard`]). Returns `(silu(g) · u, transformed)`.
pub fn swiglu_hadamard(
    g: &Tensor<2>,
    u: &Tensor<2>,
    h: &HadamardArgs,
) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
    same_shape("swiglu_hadamard", g, u)?;
    let n = last_dim("swiglu_hadamard", g)?;
    if h.perm().is_some() || !both_fused(g, u, Fusion::Swiglu) || !h.fusable(&g.device(), n) {
        return Ok(None);
    }
    Ok(Some(fused::swiglu_hadamard(
        g.clone(),
        u.clone(),
        h.signs.clone(),
        h.block,
        h.half,
    )))
}

/// [`sigmoid_gate`] (same arguments) → the Hadamard input transform (no permutation) in ONE
/// kernel where fused. Returns `(gated, transformed)`.
pub fn gate_hadamard(
    a: &Tensor<2>,
    g_src: &Tensor<2>,
    width: usize,
    g_stride: usize,
    g_off: usize,
    h: &HadamardArgs,
) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
    let [rows, cols] = a.dims();
    let [g_rows, g_cols] = g_src.dims();
    if width == 0
        || !cols.is_multiple_of(width)
        || g_off + width > g_stride
        || g_rows != rows
        || g_cols != cols / width * g_stride
    {
        return Err(Error::InvalidInput(format!(
            "gate_hadamard: a {:?}, gate source {:?}, width {width}, stride {g_stride}, offset {g_off}",
            a.dims(),
            g_src.dims()
        )));
    }
    if h.perm().is_some() || !both_fused(a, g_src, Fusion::Gate) || !h.fusable(&a.device(), cols) {
        return Ok(None);
    }
    Ok(Some(fused::gate_hadamard(
        a.clone(),
        g_src.clone(),
        [width, g_stride, g_off],
        h.signs.clone(),
        h.block,
        h.half,
    )))
}

/// [`rms_norm_gated`] over groups of `w.dims()[0]` (`x`, `z`: `[rows, n]`, `n` a multiple of the
/// group) → the Hadamard input transform, with its grouped permutation when the permutation moves
/// whole groups (`hd` = the group), in ONE kernel where fused. Returns `(y, transformed)`.
pub fn norm_gated_hadamard(
    x: &Tensor<2>,
    w: &Tensor<1>,
    z: &Tensor<2>,
    eps: f64,
    h: &HadamardArgs,
) -> Result<Option<(Tensor<2>, Tensor<2>)>> {
    same_shape("norm_gated_hadamard", x, z)?;
    let n = last_dim("norm_gated_hadamard", x)?;
    let [d] = w.dims();
    if d == 0 || !n.is_multiple_of(d) {
        return Err(Error::InvalidInput(format!(
            "norm_gated_hadamard: weight {:?} for rows of {n}",
            w.dims()
        )));
    }
    let perm = match h.perm() {
        None => [1, 1],
        Some((hd, nk, rep)) if hd == d && hd * nk * rep == n => [nk, rep],
        Some(_) => return Ok(None),
    };
    if d > 256
        || !h.block.is_multiple_of(d)
        || !both_fused(x, z, Fusion::NormGated)
        || !h.fusable(&x.device(), n)
    {
        return Ok(None);
    }
    Ok(Some(fused::norm_gated_hadamard(
        x.clone(),
        w.clone(),
        z.clone(),
        d,
        perm,
        h.signs.clone(),
        h.block,
        eps,
        h.half,
    )))
}

/// KV append into a page pool in one kernel where [`use_fused`] (`None` elsewhere: the caller
/// rounds with a cast pair and `slice_assign`s): rows `t0 .. t0 + m` of `k`, `v` (`[h, n, d]`,
/// any layout) rounded to `dtype` (F16 / BF16 round-to-nearest-even, F32 kept) into page `page`,
/// rows `row .. row + m` of the pools `[pages, h, pt, d]`. Returns the updated pools.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn kv_store(
    k: &Tensor<3>,
    v: &Tensor<3>,
    k_pool: &Tensor<4>,
    v_pool: &Tensor<4>,
    t0: usize,
    m: usize,
    page: usize,
    row: usize,
    dtype: konyok_core::DType,
) -> Result<Option<(Tensor<4>, Tensor<4>)>> {
    kv_store_paged(k, v, k_pool, v_pool, t0, m, page, row, dtype, None)
}

/// [`kv_store`] for a paged sequence with a device block table (`table`, `[capacity]` i32, entry
/// `i` = the pool page of the sequence's tokens `i·pt ..`): one token of the active decode step
/// (`crate::step`) then takes its page from the table on the device as well as its row from the
/// step's position, so the launch is the same at every position (a recorded step replays across
/// page boundaries). `page` must equal the table's entry (the eager value).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn kv_store_paged(
    k: &Tensor<3>,
    v: &Tensor<3>,
    k_pool: &Tensor<4>,
    v_pool: &Tensor<4>,
    t0: usize,
    m: usize,
    page: usize,
    row: usize,
    dtype: konyok_core::DType,
    table: Option<&Tensor<1, burn::tensor::Int>>,
) -> Result<Option<(Tensor<4>, Tensor<4>)>> {
    let [h, n, d] = k.dims();
    let [pages, ph, pt, pd] = k_pool.dims();
    if v.dims() != k.dims()
        || v_pool.dims() != k_pool.dims()
        || ph != h
        || pd != d
        || t0 + m > n
        || page >= pages
        || row + m > pt
        || m == 0
    {
        return Err(Error::InvalidInput(format!(
            "kv_store: k {:?} rows {t0}+{m} into pool {:?} page {page} row {row}",
            k.dims(),
            k_pool.dims()
        )));
    }
    let mode = match dtype {
        konyok_core::DType::F32 => 0,
        konyok_core::DType::F16 => 1,
        konyok_core::DType::BF16 => 2,
        _ => return Ok(None),
    };
    if !both_fused(k, v, Fusion::Kv) {
        return Ok(None);
    }
    Ok(Some(fused::kv_store(
        k.clone(),
        v.clone(),
        k_pool.clone(),
        v_pool.clone(),
        t0,
        m,
        page,
        row,
        mode,
        table,
    )))
}

konyok_backend::with_cube! {
    mod fused {
        pub use crate::cube::{
            gate_hadamard, gdn_qkv, glu_norm, hadamard, kv_store, ngpt_residual, norm_gated_hadamard,
            norm_hadamard, rms_norm_gated, sigmoid_gate, swiglu, swiglu_hadamard,
        };
    }
}

konyok_backend::without_cube! {
    /// Never reached without a CubeCL runtime ([`use_fused`] is false): typed stand-ins.
    #[allow(clippy::unimplemented, unused_variables)]
    mod fused {
        use burn::tensor::Tensor;
        fn none() -> ! {
            unreachable!("fused kernels without a CubeCL runtime")
        }
        pub fn swiglu<const D: usize>(g: Tensor<D>, u: Tensor<D>) -> Tensor<D> {
            none()
        }
        pub fn ngpt_residual(x: Tensor<2>, f: Tensor<2>, a: Tensor<1>, w: Tensor<1>, eps: f64, r: bool) -> Tensor<2> {
            none()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn glu_norm(g: Tensor<2>, gs: Tensor<1>, u: Tensor<2>, us: Option<Tensor<1>>, w: Tensor<1>, eps: f64, s: bool) -> Tensor<2> {
            none()
        }
        pub fn sigmoid_gate(a: Tensor<2>, g: Tensor<2>, w: usize, s: usize, o: usize) -> Tensor<2> {
            none()
        }
        pub fn rms_norm_gated(x: Tensor<2>, w: Tensor<1>, z: Tensor<2>, eps: f64) -> Tensor<2> {
            none()
        }
        pub fn gdn_qkv(c: Tensor<2>, nk: usize, nv: usize, d: usize, eps: f64) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
            none()
        }
        pub fn hadamard(
            x: Tensor<2>,
            s: Option<Tensor<1>>,
            b: usize,
            p: Option<(usize, usize, usize)>,
            i: bool,
        ) -> Tensor<2> {
            none()
        }
        #[allow(clippy::type_complexity)]
        pub fn norm_hadamard(
            a: Tensor<2>,
            b: Option<Tensor<2>>,
            w: Tensor<1>,
            s: Option<Tensor<1>>,
            block: usize,
            eps: f64,
            half: [bool; 2],
        ) -> (Option<Tensor<2>>, Tensor<2>, Tensor<2>) {
            none()
        }
        pub fn swiglu_hadamard(g: Tensor<2>, u: Tensor<2>, s: Option<Tensor<1>>, block: usize, half: bool) -> (Tensor<2>, Tensor<2>) {
            none()
        }
        pub fn gate_hadamard(
            a: Tensor<2>,
            g: Tensor<2>,
            gate: [usize; 3],
            s: Option<Tensor<1>>,
            block: usize,
            half: bool,
        ) -> (Tensor<2>, Tensor<2>) {
            none()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn norm_gated_hadamard(
            x: Tensor<2>,
            w: Tensor<1>,
            z: Tensor<2>,
            d: usize,
            perm: [usize; 2],
            s: Option<Tensor<1>>,
            block: usize,
            eps: f64,
            half: bool,
        ) -> (Tensor<2>, Tensor<2>) {
            none()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn kv_store(
            k: Tensor<3>,
            v: Tensor<3>,
            kp: Tensor<4>,
            vp: Tensor<4>,
            t0: usize,
            m: usize,
            page: usize,
            row: usize,
            mode: u32,
            table: Option<&Tensor<1, burn::tensor::Int>>,
        ) -> (Tensor<4>, Tensor<4>) {
            none()
        }
    }
}

/// RMSNorm over the last dimension: `x · (1/sqrt(mean(x²) + eps)) · w` (ggml order: scale, then
/// weight). The caller guarantees `w.dims() == [last dim]` (see [`try_rms_norm`]). One fused
/// kernel on CubeCL devices.
pub fn rms_norm<const D: usize>(x: Tensor<D>, w: Tensor<1>, eps: f64) -> Tensor<D> {
    if let Some(y) = fused_rms_norm(&x, &w, eps) {
        return y;
    }
    let n = x.dims()[D - 1] as f64;
    let scale = (sum_sq_last(x.clone()) / n + eps).sqrt().recip();
    x * scale * w.unsqueeze::<D>()
}

/// [`rms_norm`] with shape validation.
pub fn try_rms_norm<const D: usize>(x: Tensor<D>, w: Tensor<1>, eps: f64) -> Result<Tensor<D>> {
    let n = last_dim("rms_norm", &x)?;
    if w.dims() != [n] || !(eps.is_finite() && eps >= 0.0) {
        return Err(Error::InvalidInput(format!(
            "rms_norm: weight {:?} / eps {eps} for rows of {n}",
            w.dims()
        )));
    }
    Ok(rms_norm(x, w, eps))
}

/// LayerNorm over the last dimension, torch semantics (biased variance, two-pass moments):
/// `(x − mean) · (1/sqrt(var + eps)) · w (+ b)`. One row-parallel host pass on Flex, one fused
/// kernel on CubeCL devices.
pub fn layer_norm<const D: usize>(
    x: Tensor<D>,
    w: Tensor<1>,
    b: Option<Tensor<1>>,
    eps: f64,
) -> Result<Tensor<D>> {
    let n = last_dim("layer_norm", &x)?;
    if w.dims() != [n] || b.as_ref().is_some_and(|b| b.dims() != [n]) || eps.is_nan() || eps < 0.0 {
        return Err(Error::InvalidInput(format!(
            "layer_norm: weight {:?} / bias {:?} / eps {eps} for rows of {n}",
            w.dims(),
            b.as_ref().map(|b| b.dims())
        )));
    }
    if konyok_backend::is_flex(&x.device()) {
        let w = to_host(w)?;
        let b = b.map(to_host).transpose()?;
        let (dims, device) = (x.dims(), x.device());
        let run = |xs: &[f32]| -> Result<Vec<f32>> {
            let mut out = vec![0.0f32; xs.len()];
            crate::host::layer_norm_rows(xs, &mut out, n, &w, b.as_deref(), eps as f32)?;
            Ok(out)
        };
        let out = match konyok_backend::with_flex_f32(&x, run) {
            Some(r) => r?,
            None => run(&to_host(x)?)?,
        };
        return Ok(Tensor::from_data(TensorData::new(out, dims), &device));
    }
    if let Some(y) = fused_layer_norm(&x, &w, &b, eps) {
        return Ok(y);
    }
    let mean = x.clone().mean_dim(D - 1);
    let centred = x - mean;
    let var = sum_sq_last(centred.clone()) / n as f64;
    let y = centred * (var + eps).sqrt().recip() * w.unsqueeze::<D>();
    Ok(match b {
        Some(b) => y + b.unsqueeze::<D>(),
        None => y,
    })
}

/// SiLU.
pub fn silu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    activation::silu(x)
}

/// Sigmoid `1/(1 + exp(−x))`.
pub fn sigmoid<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    (x.neg().exp() + 1.0).recip()
}

/// Softplus, ggml form: `x > 20 ? x : log(1 + exp(x))`.
pub fn softplus<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let big = x.clone().greater_elem(20.0);
    let soft = (x.clone().clamp_max(20.0).exp() + 1.0).log();
    soft.mask_where(big, x)
}

/// Exact GELU `0.5·x·(1 + erf(x/√2))` (torch `nn.GELU()`).
pub fn gelu_erf<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    (x.clone() * SQRT_2_INV).erf().add_scalar(1.0) * x * 0.5
}

/// tanh-approximated GELU in ggml's formula (`ggml_gelu_f32`).
pub fn gelu_tanh<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let inner = x.clone() * SQRT_2_OVER_PI * (x.clone() * x.clone() * GELU_COEF_A + 1.0);
    inner.tanh().add_scalar(1.0) * x * 0.5
}

/// Squared relu: `max(x, 0) * max(x, 0)`; plain tensor ops, so every device serves it.
pub fn relu_squared<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let r = x.clamp_min(0.0);
    r.clone() * r
}

/// `silu(gate) · up` (SwiGLU). The caller guarantees equal shapes (see [`glu`]).
/// One kernel where [`use_fused`] (ggml CUDA's `x / (1 + expf(−x))` SiLU).
pub fn swiglu<const D: usize>(gate: Tensor<D>, up: Tensor<D>) -> Tensor<D> {
    if both_fused(&gate, &up, Fusion::Swiglu) {
        return fused::swiglu(gate, up);
    }
    activation::silu(gate) * up
}

/// Gated-linear-unit activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glu {
    /// `silu(a)·b` (bonsai).
    Silu,
    /// `gelu_erf(a)·b` (ModernBERT / Laya).
    GeluErf,
    /// `gelu_tanh(a)·b` (ggml `geglu`).
    GeluTanh,
}

/// `act(a) · b` with shape validation. On the plain Flex device one fused row-parallel host pass
/// ([`crate::host::glu_in_place`], bit-equal to the reference); elsewhere the burn composition.
pub fn glu<const D: usize>(kind: Glu, a: Tensor<D>, b: Tensor<D>) -> Result<Tensor<D>> {
    same_shape("glu", &a, &b)?;
    if konyok_backend::is_flex(&a.device()) {
        return host_rows(a, |v| {
            match konyok_backend::with_flex_f32(&b, |bs| crate::host::glu_in_place(kind, v, bs)) {
                Some(r) => r,
                None => crate::host::glu_in_place(kind, v, &to_host(b.clone())?),
            }
        });
    }
    Ok(match kind {
        Glu::Silu => swiglu(a, b),
        Glu::GeluErf => gelu_erf(a) * b,
        Glu::GeluTanh => gelu_tanh(a) * b,
    })
}

/// Softmax over the last dimension.
pub fn softmax_last<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    activation::softmax(x, D - 1)
}

/// L2-normalise over the last dimension, ggml form: `x · 1/max(sqrt(Σx²), eps)`.
pub fn l2_norm<const D: usize>(x: Tensor<D>, eps: f64) -> Tensor<D> {
    let norm = sum_sq_last(x.clone()).sqrt().clamp_min(eps);
    x * norm.recip()
}

/// Embedding gather `table[ids]` → `[ids.len(), width]`. Ids are checked against the table first.
pub fn embedding(table: Tensor<2>, ids: &[u32]) -> Result<Tensor<2>> {
    let [vocab, _] = table.dims();
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(Error::InvalidInput(format!(
            "embedding: token id {bad} outside the vocabulary of {vocab}"
        )));
    }
    if ids.is_empty() {
        return Err(Error::InvalidInput("embedding: no ids".into()));
    }
    let idx: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
    let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [ids.len()]), &table.device());
    Ok(table.select(0, idx))
}

/// Normalised block FWHT over the last dimension (blocks of `block`), in ggml's op order
/// (scale first, butterflies of width 1, 2, 4, …): equals [`crate::hadamard::fwht_blocks`].
pub fn fwht<const D: usize>(x: Tensor<D>, block: usize) -> Result<Tensor<D>> {
    let dims = x.dims();
    let n = last_dim("fwht", &x)?;
    if block == 0 || !block.is_power_of_two() || !n.is_multiple_of(block) {
        return Err(Error::InvalidInput(format!(
            "fwht: block {block} must be a power of two dividing {n}"
        )));
    }
    if let Some(y) = fused_fwht(&x, block) {
        return Ok(y);
    }
    let total: usize = dims.iter().product();
    let groups = total / block;
    let mut y = x.reshape([groups, block]) * (1.0 / (block as f32).sqrt());
    let mut len = 1;
    while len < block {
        let v4 = y.reshape([groups, block / (2 * len), 2, len]);
        let u = v4.clone().narrow(2, 0, 1);
        let v = v4.narrow(2, 1, 1);
        y = Tensor::cat(vec![u.clone() + v.clone(), u - v], 2).reshape([groups, block]);
        len <<= 1;
    }
    Ok(y.reshape(dims))
}

/// The full Hadamard input transform on `[rows, n]`: grouped permutation (`(hd, nk, rep)`, applied
/// when `rep > 1`), signs (`[n]`, ±1), then [`fwht`]. Equals [`crate::hadamard::hadamard_input`].
pub fn hadamard_input(
    x: Tensor<2>,
    block: usize,
    signs: Option<Tensor<1>>,
    grouped_perm: Option<(usize, usize, usize)>,
) -> Result<Tensor<2>> {
    let [rows, n] = x.dims();
    let mut y = x;
    if let Some((hd, nk, rep)) = grouped_perm.filter(|p| p.2 > 1) {
        if hd.checked_mul(nk).and_then(|v| v.checked_mul(rep)) != Some(n) {
            return Err(Error::InvalidInput(format!(
                "hadamard: grouped permutation ({hd}, {nk}, {rep}) does not cover {n} features"
            )));
        }
        y = y
            .reshape([rows, rep, nk, hd])
            .swap_dims(1, 2)
            .reshape([rows, n]);
    }
    if let Some(s) = signs {
        if s.dims() != [n] {
            return Err(Error::InvalidInput(format!(
                "hadamard: signs {:?} for {n} features",
                s.dims()
            )));
        }
        y = y * s.unsqueeze::<2>();
    }
    fwht(y, block)
}

/// ggml CPU softmax (`ggml_compute_forward_soft_max_f32`, [`crate::ggml::soft_max_rows`]) over the
/// last dimension: the `GgmlCpu` profile's softmax. Runs on the host (the profile is CPU-only by
/// definition) and returns a tensor on `x`'s device.
pub fn softmax_ggml_cpu<const D: usize>(x: Tensor<D>, scale: f32) -> Result<Tensor<D>> {
    let n = last_dim("softmax_ggml_cpu", &x)?;
    host_rows(x, |v| crate::ggml::soft_max_rows(v, n, scale))
}

/// ggml CPU SiLU (`ggml_vec_silu_f32`, 8-lane `ggml_v_expf` body) over the last dimension.
pub fn silu_ggml_cpu<const D: usize>(x: Tensor<D>) -> Result<Tensor<D>> {
    let n = last_dim("silu_ggml_cpu", &x)?;
    host_rows(x, |v| crate::ggml::silu_rows(v, n))
}

/// ggml CPU SwiGLU (`ggml_vec_swiglu_f32`) over the last dimension.
pub fn swiglu_ggml_cpu<const D: usize>(gate: Tensor<D>, up: Tensor<D>) -> Result<Tensor<D>> {
    same_shape("swiglu_ggml_cpu", &gate, &up)?;
    let n = last_dim("swiglu_ggml_cpu", &gate)?;
    let u = to_host(up)?;
    host_rows(gate, |g| {
        let src = g.to_vec();
        crate::ggml::swiglu_rows(&src, &u, n, g)
    })
}

/// Download `x` as f32.
///
/// Task R03-mt1 (S, CUDA): a download whose buffer carries a backend failure (e.g. a buffer a
/// refused CUDA graph capture claimed: "The bytes were never written") used to panic inside
/// burn's `into_data()` (`expect`); it returned `Err(Error::Backend(..))` instead, by routing
/// the download through `read_host` (private).
pub fn to_host<const D: usize>(x: Tensor<D>) -> Result<Vec<f32>> {
    let _g = crate::graph::capture_guard(&x.device())?;
    read_host(x)
}

/// Download `x` as f32 without panicking: burn's `try_into_data()` (not `into_data()`, which
/// panics on a failed read), a read error → `Err(Error::Backend(format!("tensor download:
/// {e:?}")))`, then `try_into_vec_as::<f32>()` as [`to_host`] does. [`to_host`] calls it.
///
fn read_host<const D: usize>(x: Tensor<D>) -> Result<Vec<f32>> {
    let data = x
        .try_into_data()
        .map_err(|e| Error::Backend(format!("tensor download: {e:?}")))?;
    data.try_into_vec_as::<f32>()
        .map_err(|e| Error::Backend(format!("tensor download: {e:?}")))
}

konyok_backend::with_cube! {
    fn device_argmax(x: &Tensor<2>) -> Option<Result<Vec<Option<u32>>>> {
        crate::cube::is_cube(&x.device()).then(|| crate::cube::argmax_rows(x.clone()))
    }
}

konyok_backend::without_cube! {
    fn device_argmax(_x: &Tensor<2>) -> Option<Result<Vec<Option<u32>>>> {
        None
    }
}

/// Greedy selection: each row's first maximum (lowest index on ties, NaN skipped; `None` for a
/// row with no non-NaN value) — `konyok_decode::sampler::argmax` per row. On a CubeCL device it runs
/// there and only the indices come back (4 bytes a row instead of the row; `KONYOK_DEVICE_ARGMAX=0`
/// reads the rows back and scans them on the host instead); elsewhere the host scans.
pub fn argmax_rows(x: Tensor<2>) -> Result<Vec<Option<u32>>> {
    if konyok_config::section::<konyok_config::fixed::Exec>().device_argmax
        && let Some(r) = device_argmax(&x)
    {
        return r;
    }
    let [rows, n] = x.dims();
    let v = to_host(x)?;
    Ok((0..rows)
        .map(|r| {
            let mut best: Option<(usize, f32)> = None;
            for (i, &x) in v[r * n..(r + 1) * n].iter().enumerate() {
                if !x.is_nan() && best.is_none_or(|(_, b)| x > b) {
                    best = Some((i, x));
                }
            }
            best.and_then(|(i, _)| u32::try_from(i).ok())
        })
        .collect())
}

/// Run a host function over `x`'s f32 data and upload the result to `x`'s device.
pub fn host_rows<const D: usize>(
    x: Tensor<D>,
    f: impl FnOnce(&mut [f32]) -> Result<()>,
) -> Result<Tensor<D>> {
    let dims = x.dims();
    let device = x.device();
    let mut v = to_host(x)?;
    f(&mut v)?;
    Ok(Tensor::from_data(TensorData::new(v, dims), &device))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference as r;

    fn dev() -> burn::tensor::Device {
        konyok_backend::open(&"flex".parse().unwrap()).unwrap()
    }

    fn t2(v: &[f32], s: [usize; 2]) -> Tensor<2> {
        Tensor::from_data(TensorData::new(v.to_vec(), s), &dev())
    }

    fn data(n: usize, seed: u32) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                let h = i
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(97));
                ((h >> 8) % 2001) as f32 / 500.0 - 2.0
            })
            .collect()
    }

    fn close(got: &[f32], want: &[f32], rel: f32) {
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= rel * scale, "[{i}] {g} vs {w}");
        }
    }

    #[test]
    fn norms_match_reference() {
        let x = data(3 * 5120, 1);
        let w = data(5120, 2);
        let mut want = vec![0.0; x.len()];
        r::rms_norm(&x, &w, 1e-6, &mut want).unwrap();
        let wt = Tensor::<1>::from_data(TensorData::new(w.clone(), [5120]), &dev());
        let got = to_host(try_rms_norm(t2(&x, [3, 5120]), wt.clone(), 1e-6).unwrap()).unwrap();
        close(&got, &want, 1e-6);
        r::layer_norm(&x, &w, Some(&w), 1e-5, &mut want).unwrap();
        let got =
            to_host(layer_norm(t2(&x, [3, 5120]), wt.clone(), Some(wt.clone()), 1e-5).unwrap())
                .unwrap();
        close(&got, &want, 1e-6);
        assert!(try_rms_norm(t2(&x, [3, 5120]), wt.clone().narrow(0, 0, 10), 1e-6).is_err());
        assert!(layer_norm(t2(&x, [5120, 3]), wt, None, 1e-5).is_err());
    }

    #[test]
    fn activations_match_reference() {
        let x = data(4 * 96, 3);
        let y = data(4 * 96, 4);
        let tx = || t2(&x, [4, 96]);
        let mut want = x.clone();
        r::gelu_erf(&mut want).unwrap();
        close(&to_host(gelu_erf(tx())).unwrap(), &want, 1e-6);
        let mut want = x.clone();
        r::gelu_tanh(&mut want);
        close(&to_host(gelu_tanh(tx())).unwrap(), &want, 1e-6);
        let mut want = x.clone();
        r::silu(&mut want);
        close(&to_host(silu(tx())).unwrap(), &want, 1e-6);
        let mut want = x.clone();
        r::sigmoid(&mut want);
        close(&to_host(sigmoid(tx())).unwrap(), &want, 1e-6);
        let big: Vec<f32> = x.iter().map(|v| v * 15.0).collect();
        let mut want = big.clone();
        r::softplus(&mut want);
        close(&to_host(softplus(t2(&big, [4, 96]))).unwrap(), &want, 1e-6);
        let mut want = vec![0.0; x.len()];
        r::swiglu(&x, &y, &mut want).unwrap();
        close(
            &to_host(glu(Glu::Silu, tx(), t2(&y, [4, 96])).unwrap()).unwrap(),
            &want,
            1e-6,
        );
        r::geglu_erf(&x, &y, &mut want).unwrap();
        close(
            &to_host(glu(Glu::GeluErf, tx(), t2(&y, [4, 96])).unwrap()).unwrap(),
            &want,
            1e-6,
        );
        r::geglu_tanh(&x, &y, &mut want).unwrap();
        close(
            &to_host(glu(Glu::GeluTanh, tx(), t2(&y, [4, 96])).unwrap()).unwrap(),
            &want,
            1e-6,
        );
        assert!(glu(Glu::Silu, tx(), t2(&y, [96, 4])).is_err());
        let mut want = x.clone();
        r::softmax_rows(&mut want, 96).unwrap();
        close(&to_host(softmax_last(tx())).unwrap(), &want, 1e-6);
        let mut want = x.clone();
        r::l2_norm_rows(&mut want, 96, 1e-6).unwrap();
        close(&to_host(l2_norm(tx(), 1e-6)).unwrap(), &want, 1e-6);
    }

    #[test]
    fn ggml_variants_are_the_host_emulation() {
        let x = data(2 * 37, 5);
        let mut want = x.clone();
        crate::ggml::soft_max_rows(&mut want, 37, 0.5).unwrap();
        assert_eq!(
            to_host(softmax_ggml_cpu(t2(&x, [2, 37]), 0.5).unwrap()).unwrap(),
            want
        );
        let mut want = x.clone();
        crate::ggml::silu_rows(&mut want, 37).unwrap();
        assert_eq!(
            to_host(silu_ggml_cpu(t2(&x, [2, 37])).unwrap()).unwrap(),
            want
        );
    }

    #[test]
    fn embedding_and_fwht() {
        let table = data(10 * 8, 6);
        let got = to_host(embedding(t2(&table, [10, 8]), &[3, 0, 9]).unwrap()).unwrap();
        let mut want = vec![0.0; 24];
        r::embedding(&table, 8, &[3, 0, 9], &mut want).unwrap();
        assert_eq!(got, want);
        assert!(embedding(t2(&table, [10, 8]), &[10]).is_err());
        assert!(embedding(t2(&table, [10, 8]), &[]).is_err());

        let x = data(2 * 256, 7);
        let mut want = x.clone();
        crate::hadamard::fwht_blocks(&mut want, 128).unwrap();
        let got = to_host(fwht(t2(&x, [2, 256]), 128).unwrap()).unwrap();
        assert_eq!(got, want, "same op order => bit-exact");
        assert!(fwht(t2(&x, [2, 256]), 96).is_err());
        assert!(fwht(t2(&x, [2, 256]), 512).is_err());
    }
}
