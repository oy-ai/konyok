// SPDX-License-Identifier: Apache-2.0

//! The one linear layer every architecture uses: quant-aware, input-transform-aware, adapter-aware.
//!
//! `y = K(T(x), W) [+ b] [+ adapter.delta(site, x)]` where `K` is the selected
//! [`QMatmulKernel`](konyok_quant::QMatmulKernel), `T` the optional
//! [`InputTransform`](konyok_loader::transform::InputTransform) (Hadamard folding, see
//! [`transform`](crate::transform)) and the adapter delta is computed on the *untransformed* input,
//! as llama.cpp's `build_lora_mm` does.
//! Shared transforms (several folded weights reading the same activation) are memoised in
//! [`TransformMemo`] under an explicit [`MemoKey`] (burn tensors have no identity), like llama.cpp's
//! `memo_key`. Adapters are per *row segment*, so one batch can mix requests with different adapters
//! (and requests with none).
//!
//! Build `Linear`s at load time through a [`LinearFactory`] (kernel selection, weight preparation,
//! shared Hadamard matrices, validation); `forward` validates every shape before calling burn.

use crate::adapter::{AdapterSegment, validate_segments};
use crate::transform::{self, HadamardExec, HadamardMatrices, PreparedTransform};
use burn::tensor::{Device, Tensor};
use konyok_core::{Error, Result, SharedBytes};
use konyok_loader::transform::InputTransform;
use konyok_ops::KernelCtx;
use konyok_ops::numerics::{CudaClass, cuda_weight_class};
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight};
use std::sync::Arc;

/// What a model plugin supplies for one linear site.
#[derive(Debug, Clone)]
pub struct LinearParts {
    /// Logical site name (`layers.{i}.{logical}` from the arch spec); adapters and taps key on it.
    pub site: String,
    pub weight: QWeight,
    /// `[out_features]`.
    pub bias: Option<Tensor<1>>,
    /// Must be [`InputTransform::Hadamard`] (lookup transforms belong to
    /// [`Embedding`](crate::blocks::Embedding)).
    pub input_transform: Option<InputTransform>,
}

/// The per-weight class of `format` on `kctx`
/// ([`cuda_weight_class`](konyok_ops::numerics::cuda_weight_class)): `Some` only under `GgmlCuda`
/// numerics on a CUDA device for a block format. Plain (`F32`/`F16`/`BF16`) weights keep the
/// profile's own plain kernels and are not classed.
pub(crate) fn weight_class(
    kctx: &KernelCtx,
    format: &dyn konyok_quant::QuantFormat,
) -> Option<CudaClass> {
    (kctx.numerics == konyok_ops::NumericsProfile::GgmlCuda
        && kctx.caps.kind == konyok_backend::DeviceKind::Cuda
        && !matches!(format.codec(), konyok_quant::BlockCodec::Plain(_)))
    .then(|| cuda_weight_class(format.id(), kctx.numerics, &kctx.caps))
}

/// A `Cube`-class weight whose F32-class kernel runs on the host (neither a CubeCL kernel nor
/// burn ops on the device) would read every activation back to the host (graph capture dies,
/// then ~0.05 tok/s): refuse it at load instead of limping.
pub(crate) fn refuse_host_fallback_on_cuda(
    class: Option<CudaClass>,
    kernel: &dyn QMatmulKernel,
    format: &dyn konyok_quant::QuantFormat,
) -> std::result::Result<(), String> {
    if class == Some(CudaClass::Cube) && !kernel.needs_cubecl() && !kernel.input_differentiable() {
        return Err(format!(
            "weight format {} has no CUDA device kernel under the default (ggml_cuda) numerics \
             (host kernel {} only); rerun with --numerics f32",
            format.id(),
            konyok_core::Plugin::id(kernel)
        ));
    }
    Ok(())
}

/// Builds the `Linear`s of one model on one device: selects the matmul kernel per weight format,
/// prepares weights, and shares one Hadamard matrix per block size across all sites.
#[derive(Debug)]
pub struct LinearFactory {
    kctx: KernelCtx,
    device: Device,
    force: Option<String>,
    exec: HadamardExec,
    mats: HadamardMatrices,
}

impl LinearFactory {
    pub fn new(kctx: KernelCtx, device: &Device) -> LinearFactory {
        LinearFactory {
            kctx,
            device: device.clone(),
            force: None,
            exec: HadamardExec::for_ctx(&kctx),
            mats: HadamardMatrices::new(device),
        }
    }

    /// Pin the matmul kernel (`LoadOptions::kernel_force["qmatmul"]`).
    pub fn with_force(mut self, force: Option<String>) -> LinearFactory {
        self.force = force;
        self
    }

    /// Override how Hadamard transforms run (default [`HadamardExec::for_ctx`]). Training through
    /// a transformed activation needs `Dense` (the `Host` path leaves the autodiff graph).
    pub fn with_hadamard_exec(mut self, exec: HadamardExec) -> LinearFactory {
        self.exec = exec;
        self
    }

    pub fn kctx(&self) -> &KernelCtx {
        &self.kctx
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn hadamard_exec(&self) -> HadamardExec {
        self.exec
    }

    /// Shared Hadamard matrices (used by [`Embedding`](crate::blocks::Embedding) too).
    pub fn hadamard_matrices(&mut self) -> &mut HadamardMatrices {
        &mut self.mats
    }

    /// Select the best kernel for the weight's format and build the layer. Under `GgmlCuda` on a
    /// CUDA device the weight's class ([`weight_class`]) decides the profile it is selected and
    /// runs in: `Emulation` keeps the profile, `Cube` moves to the `F32` class, `Refuse` refuses.
    pub fn build(&mut self, parts: LinearParts) -> Result<Linear> {
        let format = parts.weight.format;
        let class = weight_class(&self.kctx, format);
        let candidates: Vec<&'static dyn QMatmulKernel> = QMatmulRegistry::all()
            .into_iter()
            .filter(|k| k.supports(format))
            .collect();
        let (kernel, kernel_ctx) = konyok_ops::select_weight(
            candidates,
            &self.kctx,
            self.force.as_deref(),
            format.id(),
            class,
        )
        .map_err(|e| {
            Error::Unsupported(format!(
                "{}: no matmul kernel for {}: {e}",
                parts.site,
                format.id()
            ))
        })?;
        refuse_host_fallback_on_cuda(class, kernel, format)
            .map_err(|e| Error::Unsupported(format!("{}: {e}", parts.site)))?;
        self.build_in(parts, kernel, kernel_ctx)
    }

    /// Build with an explicit kernel (tests, A/B).
    pub fn build_with_kernel(
        &mut self,
        parts: LinearParts,
        kernel: &'static dyn QMatmulKernel,
    ) -> Result<Linear> {
        self.build_in(parts, kernel, self.kctx)
    }

    /// Build with `kernel`, which runs in `kernel_ctx`.
    fn build_in(
        &mut self,
        parts: LinearParts,
        kernel: &'static dyn QMatmulKernel,
        kernel_ctx: KernelCtx,
    ) -> Result<Linear> {
        let LinearParts {
            site,
            weight,
            bias,
            input_transform,
        } = parts;
        if weight.rows == 0 || weight.cols == 0 {
            return Err(Error::InvalidInput(format!(
                "{site}: empty weight {}x{}",
                weight.rows, weight.cols
            )));
        }
        if !kernel.supports(weight.format) {
            return Err(Error::Unsupported(format!(
                "{site}: kernel {} does not support {}",
                konyok_core::Plugin::id(kernel),
                weight.format.id()
            )));
        }
        if let Some(b) = &bias {
            let [len] = b.dims();
            if len != weight.rows {
                return Err(Error::InvalidInput(format!(
                    "{site}: bias has {len} entries, weight has {} rows",
                    weight.rows
                )));
            }
        }
        let transform = match input_transform {
            None => None,
            Some(t @ InputTransform::Hadamard { .. }) => {
                let p = PreparedTransform::new(&t, weight.cols, self.exec, &mut self.mats)
                    .map_err(|e| Error::InvalidInput(format!("{site}: {e}")))?;
                Some((Arc::new(t), p))
            }
            Some(InputTransform::InverseHadamardAfterLookup { .. }) => {
                return Err(Error::InvalidInput(format!(
                    "{site}: an after-lookup transform cannot precede a matmul"
                )));
            }
        };
        let weight = kernel.prepare(weight, &self.device)?;
        let prepared = kernel.prepare_device(&weight, &self.device)?;
        Ok(Linear {
            site,
            weight,
            prepared,
            bias,
            transform,
            kernel,
            kctx: kernel_ctx,
        })
    }
}

/// A linear site.
pub struct Linear {
    site: String,
    weight: QWeight,
    /// The kernel's device-resident form of the weight (`QMatmulKernel::prepare_device`).
    prepared: Option<Tensor<2>>,
    bias: Option<Tensor<1>>,
    transform: Option<(Arc<InputTransform>, PreparedTransform)>,
    kernel: &'static dyn QMatmulKernel,
    kctx: KernelCtx,
}

impl std::fmt::Debug for Linear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Linear")
            .field("site", &self.site)
            .field("weight", &self.weight)
            .field("kernel", &konyok_core::Plugin::id(self.kernel))
            .field("prepared", &self.prepared.as_ref().map(|t| t.dims()))
            .field("bias", &self.bias.is_some())
            .field("transform", &self.transform.is_some())
            .finish()
    }
}

/// Which activation a transform result belongs to: the (virtual) layer slot and the logical input
/// of that layer (`"attn_in"`, `"ffn_in"`, `"gdn_v"`...), chosen by the model plugin. Two `Linear`s
/// with the same key and equal transforms share one result within a forward.
///
/// Contract: within one forward (between two [`TransformMemo::clear`]s) a key names exactly one
/// activation. The memo checks the shape, not the values: reusing a key for a different activation
/// of the same shape silently reuses the first one's transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoKey {
    pub slot: usize,
    pub input: &'static str,
}

impl MemoKey {
    pub fn new(slot: usize, input: &'static str) -> MemoKey {
        MemoKey { slot, input }
    }
}

struct MemoEntry {
    key: MemoKey,
    transform: Arc<InputTransform>,
    dims: [usize; 2],
    value: Tensor<2>,
}

/// Memo of transformed activations within one forward. Clear it (or make a new one) per forward.
#[derive(Default)]
pub struct TransformMemo {
    entries: Vec<MemoEntry>,
    computed: usize,
}

impl std::fmt::Debug for TransformMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransformMemo")
            .field("entries", &self.entries.len())
            .field("computed", &self.computed)
            .finish()
    }
}

impl TransformMemo {
    pub fn new() -> TransformMemo {
        TransformMemo::default()
    }

    /// Forget every entry (the computed counter keeps counting).
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Forget the entries of layer slot `slot`: a forward calls it once the layer is done, whose
    /// memoised inputs nothing reads again. Holding them to the end of the forward kept every
    /// layer's transformed FFN / attention / SSM-out inputs alive at once (bonsai, a 256-token
    /// prefill ubatch: ~34 MB per layer, ~2.1 GB at the last layer).
    pub fn forget_slot(&mut self, slot: usize) {
        self.entries.retain(|e| e.key.slot != slot);
    }

    /// Forget the entries whose key `keep` answers `false` for.
    pub fn retain(&mut self, mut keep: impl FnMut(&MemoKey) -> bool) {
        self.entries.retain(|entry| keep(&entry.key));
    }

    /// The device bytes of the memoised activations.
    pub fn bytes(&self) -> u64 {
        let bytes =
            |entry: &MemoEntry| entry.dims.iter().product::<usize>() * entry.value.dtype().size();
        self.entries.iter().map(bytes).sum::<usize>() as u64
    }

    /// Number of memoised activations.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many transforms were actually computed since creation (memo misses).
    pub fn computed(&self) -> usize {
        self.computed
    }

    fn insert(&mut self, key: MemoKey, t: &Arc<InputTransform>, value: Tensor<2>) -> Result<()> {
        if self
            .entries
            .iter()
            .any(|e| e.key == key && (Arc::ptr_eq(&e.transform, t) || *e.transform == **t))
        {
            return Err(Error::Internal(format!(
                "transform memo key {key:?} memoised twice in one forward"
            )));
        }
        self.computed += 1;
        self.entries.push(MemoEntry {
            key,
            transform: Arc::clone(t),
            dims: value.dims(),
            value,
        });
        Ok(())
    }

    fn get_or_compute(
        &mut self,
        key: MemoKey,
        t: &Arc<InputTransform>,
        x: &Tensor<2>,
        compute: impl FnOnce() -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        let dims = x.dims();
        for e in &self.entries {
            if e.key == key && (Arc::ptr_eq(&e.transform, t) || *e.transform == **t) {
                if e.dims != dims {
                    return Err(Error::Internal(format!(
                        "transform memo key {key:?} reused for a {dims:?} activation (memoised {:?})",
                        e.dims
                    )));
                }
                return Ok(e.value.clone());
            }
        }
        let value = compute()?;
        self.computed += 1;
        self.entries.push(MemoEntry {
            key,
            transform: Arc::clone(t),
            dims,
            value: value.clone(),
        });
        Ok(value)
    }
}

impl Linear {
    pub fn site(&self) -> &str {
        &self.site
    }

    pub fn weight(&self) -> &QWeight {
        &self.weight
    }

    /// Frees the weight's host bytes when the weight lives on the device: a weight converted while
    /// loading owns a real copy (a `Vec`), while one read straight from the file is a view of the
    /// mapped file. A weight with no device words (`device: None`, a host kernel reads the bytes)
    /// keeps them. Call after the weight is uploaded (`LinearFactory::build`).
    pub fn drop_host_bytes(&mut self) {
        if self.weight.device.is_some() {
            self.weight.host = SharedBytes::from_vec(Vec::new());
        }
    }

    pub fn in_features(&self) -> usize {
        self.weight.cols
    }

    pub fn out_features(&self) -> usize {
        self.weight.rows
    }

    pub fn bias(&self) -> Option<&Tensor<1>> {
        self.bias.as_ref()
    }

    pub fn input_transform(&self) -> Option<&InputTransform> {
        self.transform.as_ref().map(|(t, _)| t.as_ref())
    }

    /// The forward Hadamard input transform in the form a fused producer kernel takes
    /// (`konyok_ops::tensor::norm_hadamard` & co.), when it runs on the device (`HadamardExec::Dense`).
    /// A producer that wrote the transformed activation hands it over with [`Linear::memoize_input`].
    pub fn device_hadamard(&self) -> Option<konyok_ops::tensor::HadamardArgs> {
        let (t, p) = self.transform.as_ref()?;
        if p.exec != HadamardExec::Dense {
            return None;
        }
        match t.as_ref() {
            InputTransform::Hadamard {
                block,
                grouped_perm,
                ..
            } => Some(konyok_ops::tensor::HadamardArgs {
                block: *block,
                signs: p.signs.clone(),
                perm: grouped_perm.filter(|g| g.2 > 1),
                half: false,
                skip_normed: false,
            }),
            InputTransform::InverseHadamardAfterLookup { .. } => None,
        }
    }

    /// [`device_hadamard`](Self::device_hadamard) for an input of `tokens` rows, with `half` set
    /// where this linear's kernel takes that input as f16 (`QMatmulKernel::half_input`: a
    /// half-activation prefill GEMM), so the fused producer writes the transformed input as f16
    /// and the GEMM skips its conversion. Only for linears with no bias and no adapter rows
    /// (`adapters` empty), whose output is exactly the kernel's: the input passed to
    /// [`forward`](Self::forward) is then only checked for its shape, and the producer may leave
    /// its values unwritten (`HadamardArgs::half`).
    pub fn device_hadamard_for(
        &self,
        tokens: usize,
        adapters: &[AdapterSegment],
    ) -> Option<konyok_ops::tensor::HadamardArgs> {
        let mut h = self.device_hadamard()?;
        h.half = adapters.is_empty()
            && self.bias.is_none()
            && self.kernel.half_input(&self.weight, tokens, &self.kctx);
        Some(h)
    }

    /// Record `xt`, this linear's input transform applied to the activation `key` names (`[tokens,
    /// in_features]`, computed by a fused producer from [`Linear::device_hadamard`]), so that every
    /// linear with the same key and transform skips the transform this forward.
    pub fn memoize_input(
        &self,
        memo: &mut TransformMemo,
        key: MemoKey,
        xt: Tensor<2>,
    ) -> Result<()> {
        let (t, _) = self.transform.as_ref().ok_or_else(|| {
            Error::Internal(format!(
                "{}: memoize_input without an input transform",
                self.site
            ))
        })?;
        let [_, cols] = xt.dims();
        if cols != self.weight.cols {
            return Err(Error::InvalidInput(format!(
                "{}: memoised input has {cols} features, weight expects {}",
                self.site, self.weight.cols
            )));
        }
        memo.insert(key, t, xt)
    }

    /// The packed device words, the element type and `in_features` of a plain F32 / BF16 weight
    /// that runs on `qmatmul_plain_cube` with nothing around the GEMV (no input transform, no
    /// bias, no adapter rows, the `F32` profile: no activation rounding). A fused kernel may then
    /// compute this linear itself in that kernel's GEMV order (`konyok_gdn::DecodeGates::Gemv`);
    /// `None` otherwise.
    pub fn plain_device_weight(
        &self,
        adapters: &[AdapterSegment],
    ) -> Option<(Tensor<1, burn::tensor::Int>, konyok_core::DType, usize)> {
        const PLAIN: [&str; 2] = ["qmatmul_plain_cube", "qmatmul_msl_f32"];
        if !PLAIN.contains(&konyok_core::Plugin::id(self.kernel))
            || self.transform.is_some()
            || self.bias.is_some()
            || adapters.iter().any(|s| !s.rows.is_empty())
            || self.kctx.numerics != konyok_ops::NumericsProfile::F32
        {
            return None;
        }
        let dtype = match self.weight.format.codec() {
            konyok_quant::BlockCodec::Plain(
                d @ (konyok_core::DType::F32 | konyok_core::DType::BF16),
            ) => d,
            _ => return None,
        };
        let words = self.weight.device.clone()?;
        Some((words, dtype, self.weight.cols))
    }

    pub fn kernel(&self) -> &'static dyn QMatmulKernel {
        self.kernel
    }

    /// Bytes held on the device beyond the packed weight: the kernel's prepared form (a dense
    /// decoded matrix for `qmatmul_dense`) plus the bias (f32).
    pub fn device_bytes(&self) -> u64 {
        let elems = |d: &[usize]| d.iter().product::<usize>() as u64;
        let prepared = self.prepared.as_ref().map_or(0, |t| elems(&t.dims()));
        let bias = self.bias.as_ref().map_or(0, |b| elems(&b.dims()));
        4 * (prepared + bias)
    }

    /// `x`: `[tokens, in_features]`; `adapters`: disjoint row segments of `x` with their adapter
    /// (empty = base model for every row); `key`: the memo key of `x` (see [`MemoKey`]).
    /// Returns `[tokens, out_features]`.
    ///
    /// Shapes are validated here, before any burn call (burn panics on mismatches).
    pub fn forward(
        &self,
        x: Tensor<2>,
        adapters: &[AdapterSegment],
        memo: &mut TransformMemo,
        key: MemoKey,
    ) -> Result<Tensor<2>> {
        let [tokens, cols] = x.dims();
        if cols != self.weight.cols {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} features, weight expects {}",
                self.site, self.weight.cols
            )));
        }
        validate_segments(adapters, tokens)
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", self.site)))?;
        let rows = self.weight.rows;
        let xt = match &self.transform {
            None => x.clone(),
            Some((t, p)) => {
                memo.get_or_compute(key, t, &x, || transform::apply(x.clone(), t, p))?
            }
        };
        let y = konyok_ops::profile::time_matmul(
            &self.site,
            self.weight.format.id(),
            rows,
            cols,
            tokens,
            &xt.device(),
            || {
                self.kernel
                    .matmul_prepared(&self.weight, self.prepared.as_ref(), xt, &self.kctx)
            },
        )?;
        self.finish(y, &x, adapters)
    }

    /// Several linears of the SAME input `x` (same memo key), e.g. gate and up of one FFN: equal
    /// to calling [`forward`](Self::forward) on each in order, but when they share the kernel,
    /// its context and the input transform, the kernel gets them together
    /// ([`QMatmulKernel::matmul_many_prepared`](konyok_quant::QMatmulKernel::matmul_many_prepared):
    /// one launch for a decode GEMV on Metal). Bias and adapter deltas are applied per linear as
    /// `forward` does.
    pub fn forward_many(
        linears: &[&Linear],
        x: Tensor<2>,
        adapters: &[AdapterSegment],
        memo: &mut TransformMemo,
        key: MemoKey,
    ) -> Result<Vec<Tensor<2>>> {
        let Some(first) = linears.first() else {
            return Ok(Vec::new());
        };
        let same_transform = |a: &Linear, b: &Linear| match (&a.transform, &b.transform) {
            (None, None) => true,
            (Some((ta, _)), Some((tb, _))) => Arc::ptr_eq(ta, tb) || **ta == **tb,
            _ => false,
        };
        let together = linears.len() > 1
            && linears.iter().all(|l| {
                konyok_core::Plugin::id(l.kernel) == konyok_core::Plugin::id(first.kernel)
                    && l.kctx == first.kctx
                    && l.weight.cols == first.weight.cols
                    && same_transform(l, first)
            });
        if !together {
            return linears
                .iter()
                .map(|l| l.forward(x.clone(), adapters, memo, key))
                .collect();
        }
        let [tokens, cols] = x.dims();
        if cols != first.weight.cols {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} features, weight expects {}",
                first.site, first.weight.cols
            )));
        }
        validate_segments(adapters, tokens)
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", first.site)))?;
        let xt = match &first.transform {
            None => x.clone(),
            Some((t, p)) => {
                memo.get_or_compute(key, t, &x, || transform::apply(x.clone(), t, p))?
            }
        };
        let ws: Vec<_> = linears
            .iter()
            .map(|l| (&l.weight, l.prepared.as_ref()))
            .collect();
        let rows: usize = linears.iter().map(|l| l.weight.rows).sum();
        let ys = konyok_ops::profile::time_matmul(
            &first.site,
            first.weight.format.id(),
            rows,
            cols,
            tokens,
            &xt.device(),
            || first.kernel.matmul_many_prepared(&ws, xt, &first.kctx),
        )?;
        if ys.len() != linears.len() {
            return Err(Error::Internal(format!(
                "{}: kernel {} returned {} outputs for {} weights",
                first.site,
                konyok_core::Plugin::id(first.kernel),
                ys.len(),
                linears.len()
            )));
        }
        linears
            .iter()
            .zip(ys)
            .map(|(l, y)| l.finish(y, &x, adapters))
            .collect()
    }

    /// An FFN's `up` and `gate` of ONE token with the SwiGLU in the kernel's launch
    /// ([`QMatmulKernel::matmul_swiglu_prepared`](konyok_quant::QMatmulKernel::matmul_swiglu_prepared)):
    /// `Some(mid)` where the kernel has that path (one token, the same kernel and context, no
    /// input transform, no bias, no adapter rows), `None` otherwise (nothing ran).
    pub fn forward_swiglu(
        up: &Linear,
        gate: &Linear,
        x: Tensor<2>,
        adapters: &[AdapterSegment],
    ) -> Result<Option<Tensor<2>>> {
        let [tokens, cols] = x.dims();
        if tokens != 1
            || up.transform.is_some()
            || gate.transform.is_some()
            || konyok_core::Plugin::id(up.kernel) != konyok_core::Plugin::id(gate.kernel)
            || up.kctx != gate.kctx
            || cols != up.weight.cols
            || cols != gate.weight.cols
            || up.weight.rows != gate.weight.rows
            || up.bias.is_some()
            || gate.bias.is_some()
            || adapters.iter().any(|s| !s.rows.is_empty())
        {
            return Ok(None);
        }
        let rows = up.weight.rows;
        let out = konyok_ops::profile::time_matmul(
            &up.site,
            up.weight.format.id(),
            2 * rows,
            cols,
            tokens,
            &x.device(),
            || {
                up.kernel
                    .matmul_swiglu_prepared(&up.weight, &gate.weight, x.clone(), &up.kctx)
            },
        )?;
        if let Some(o) = &out
            && o.dims() != [1, rows]
        {
            return Err(Error::Internal(format!(
                "{}: fused SwiGLU returned {:?}",
                up.site,
                o.dims()
            )));
        }
        Ok(out)
    }

    /// [`forward_many`](Self::forward_many) of `linears` and [`forward`](Self::forward) of each of
    /// `plain`, all on the same input `x` (same memo key): equal to those calls, but when the
    /// first group goes together and every one of `plain` has no input transform and the same
    /// kernel context, the first group's kernel may compute all of them in one launch
    /// ([`QMatmulKernel::matmul_many_with_plain`](konyok_quant::QMatmulKernel::matmul_many_with_plain):
    /// a GDN layer's qkv + z + beta + alpha decode GEMVs on Metal). Bias and adapter deltas are
    /// applied per linear as `forward` does. Returns (`linears`' outputs, `plain`'s outputs).
    #[allow(clippy::type_complexity)]
    pub fn forward_many_plain(
        linears: &[&Linear],
        plain: &[&Linear],
        x: Tensor<2>,
        adapters: &[AdapterSegment],
        memo: &mut TransformMemo,
        key: MemoKey,
    ) -> Result<(Vec<Tensor<2>>, Vec<Tensor<2>>)> {
        let separate = |memo: &mut TransformMemo| -> Result<(Vec<Tensor<2>>, Vec<Tensor<2>>)> {
            let a = Linear::forward_many(linears, x.clone(), adapters, memo, key)?;
            let b = Linear::forward_many(plain, x.clone(), adapters, memo, key)?;
            Ok((a, b))
        };
        let Some(first) = linears.first() else {
            return separate(memo);
        };
        let same_transform = |a: &Linear, b: &Linear| match (&a.transform, &b.transform) {
            (None, None) => true,
            (Some((ta, _)), Some((tb, _))) => Arc::ptr_eq(ta, tb) || **ta == **tb,
            _ => false,
        };
        let [tokens, cols] = x.dims();
        let together = !plain.is_empty()
            && linears.iter().all(|l| {
                konyok_core::Plugin::id(l.kernel) == konyok_core::Plugin::id(first.kernel)
                    && l.kctx == first.kctx
                    && l.weight.cols == cols
                    && same_transform(l, first)
            })
            && plain.iter().all(|l| {
                konyok_core::Plugin::id(l.kernel) == konyok_core::Plugin::id(plain[0].kernel)
                    && l.kctx == first.kctx
                    && l.weight.cols == cols
                    && l.transform.is_none()
            });
        if !together {
            return separate(memo);
        }
        validate_segments(adapters, tokens)
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", first.site)))?;
        let xt = match &first.transform {
            None => x.clone(),
            Some((t, p)) => {
                memo.get_or_compute(key, t, &x, || transform::apply(x.clone(), t, p))?
            }
        };
        let ws: Vec<_> = linears
            .iter()
            .map(|l| (&l.weight, l.prepared.as_ref()))
            .collect();
        let pws: Vec<&QWeight> = plain.iter().map(|l| &l.weight).collect();
        let rows: usize = linears.iter().chain(plain).map(|l| l.weight.rows).sum();
        let got = konyok_ops::profile::time_matmul(
            &first.site,
            first.weight.format.id(),
            rows,
            cols,
            tokens,
            &xt.device(),
            || {
                first
                    .kernel
                    .matmul_many_with_plain(&ws, xt, &pws, x.clone(), &first.kctx)
            },
        )?;
        let Some((ys, ps)) = got else {
            return separate(memo);
        };
        if ys.len() != linears.len() || ps.len() != plain.len() {
            return Err(Error::Internal(format!(
                "{}: kernel {} returned {} + {} outputs for {} + {} weights",
                first.site,
                konyok_core::Plugin::id(first.kernel),
                ys.len(),
                ps.len(),
                linears.len(),
                plain.len()
            )));
        }
        let a = linears
            .iter()
            .zip(ys)
            .map(|(l, y)| l.finish(y, &x, adapters))
            .collect::<Result<Vec<_>>>()?;
        let b = plain
            .iter()
            .zip(ps)
            .map(|(l, y)| l.finish(y, &x, adapters))
            .collect::<Result<Vec<_>>>()?;
        Ok((a, b))
    }

    /// The kernel's output `y` of input `x`: shape check, bias, adapter deltas.
    fn finish(
        &self,
        mut y: Tensor<2>,
        x: &Tensor<2>,
        adapters: &[AdapterSegment],
    ) -> Result<Tensor<2>> {
        let [tokens, cols] = x.dims();
        let rows = self.weight.rows;
        if y.dims() != [tokens, rows] {
            return Err(Error::Internal(format!(
                "{}: kernel {} returned {:?}, expected [{tokens}, {rows}]",
                self.site,
                konyok_core::Plugin::id(self.kernel),
                y.dims()
            )));
        }
        if let Some(b) = &self.bias {
            y = y + b.clone().unsqueeze::<2>();
        }
        for seg in adapters {
            if seg.rows.is_empty() {
                continue;
            }
            let whole = seg.rows.start == 0 && seg.rows.end == tokens;
            let xs = if whole {
                x.clone()
            } else {
                x.clone().slice([seg.rows.clone(), 0..cols])
            };
            let Some(delta) = seg.hook.delta(&self.site, &xs)? else {
                continue;
            };
            let want = [seg.rows.len(), rows];
            if delta.dims() != want {
                return Err(Error::InvalidInput(format!(
                    "{}: adapter {} returned a {:?} delta, expected {want:?}",
                    self.site,
                    seg.hook.id(),
                    delta.dims()
                )));
            }
            y = if whole {
                y + delta
            } else {
                let r = [seg.rows.clone(), 0..rows];
                let part = y.clone().slice(r.clone()) + delta;
                y.slice_assign(r, part)
            };
        }
        Ok(y)
    }
}

#[cfg(test)]
mod cuda_refusal_tests {
    use super::*;
    use konyok_backend::{BackendCaps, DeviceKind};
    use konyok_core::{GgmlType, Plugin, SharedBytes};
    use konyok_format_kquant as _;
    use konyok_ops::NumericsProfile;
    use konyok_quant::{BlockCodec, QuantFormat, QuantRegistry};

    fn ctx(kind: DeviceKind, numerics: NumericsProfile) -> KernelCtx {
        KernelCtx {
            caps: BackendCaps {
                kind,
                ..Default::default()
            },
            numerics,
        }
    }

    fn cuda_default() -> LinearFactory {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        LinearFactory::new(ctx(DeviceKind::Cuda, NumericsProfile::GgmlCuda), &dev)
    }

    /// A zero `4 x 256` weight of `format` at site `site`.
    fn parts(site: &str, format: &'static dyn QuantFormat) -> LinearParts {
        let bytes = konyok_quant::row_bytes(format, 256).unwrap() * 4;
        LinearParts {
            site: site.into(),
            weight: QWeight {
                name: site.into(),
                format,
                rows: 4,
                cols: 256,
                host: SharedBytes::from_vec(vec![0; bytes]),
                device: None,
                ternary: false,
            },
            bias: None,
            input_transform: None,
        }
    }

    /// A codec no CubeCL kernel and no MMVQ emulation covers, under an id no format list names.
    struct OpaqueFormat;
    impl Plugin for OpaqueFormat {
        fn id(&self) -> &'static str {
            "opaque_test"
        }
    }
    impl QuantFormat for OpaqueFormat {
        fn ggml_type(&self) -> Option<GgmlType> {
            None
        }
        fn block_elems(&self) -> usize {
            32
        }
        fn block_bytes(&self) -> usize {
            32
        }
        fn decode_block(&self, _block: &[u8], _out: &mut [f32]) -> Result<()> {
            Err(Error::Internal("opaque_test: decode".into()))
        }
    }

    /// Registered block formats without a registered matmul kernel, with the issue that adds one.
    const WITHOUT_KERNEL: [(&str, &str); 1] = [("mxfp8", "not supported yet")];

    fn kernel_issue(format: &dyn QuantFormat) -> Option<&'static str> {
        WITHOUT_KERNEL
            .iter()
            .find(|(id, _)| *id == format.id())
            .map(|(_, issue)| *issue)
    }

    #[test]
    fn default_numerics_class_every_registered_format() {
        let cuda = ctx(DeviceKind::Cuda, NumericsProfile::GgmlCuda);
        for f in QuantRegistry::all() {
            let class = weight_class(&cuda, f);
            match f.codec() {
                BlockCodec::Plain(_) => assert_eq!(class, None, "{}", f.id()),
                _ if konyok_quant::cuda_emu::CudaDot::of(f).is_ok() => {
                    assert_eq!(class, Some(CudaClass::Emulation), "{}", f.id())
                }
                _ if let Some(issue) = kernel_issue(f) => {
                    assert_eq!(
                        class,
                        Some(CudaClass::Refuse),
                        "{}: refused until {issue} registers its matmul kernel",
                        f.id()
                    );
                    assert!(
                        !QMatmulRegistry::all()
                            .into_iter()
                            .any(|k| k.supports(f) && k.needs_cubecl()),
                        "{} has a kernel now ({issue}): add it to CUDA_CUBE_FORMATS",
                        f.id()
                    );
                }
                _ => assert_eq!(class, Some(CudaClass::Cube), "{}", f.id()),
            }
            for c in [
                ctx(DeviceKind::Cuda, NumericsProfile::F32),
                ctx(DeviceKind::Cpu, NumericsProfile::GgmlCuda),
                ctx(DeviceKind::Metal, NumericsProfile::GgmlCuda),
            ] {
                assert_eq!(weight_class(&c, f), None, "{}", f.id());
            }
            let built = cuda_default().build(parts("w", f));
            match built {
                Ok(l) if class == Some(CudaClass::Cube) => {
                    assert_eq!(l.kctx.numerics, NumericsProfile::F32, "{}", f.id());
                    assert!(l.kernel.input_differentiable() || l.kernel.needs_cubecl());
                }
                Ok(l) => {
                    assert_ne!(class, Some(CudaClass::Refuse), "{}", f.id());
                    assert_eq!(l.kctx, cuda, "{}", f.id());
                }
                Err(e) => {
                    let refused = match kernel_issue(f) {
                        Some(_) => CudaClass::Refuse,
                        None => CudaClass::Cube,
                    };
                    assert_eq!(class, Some(refused), "{}: {e}", f.id());
                    assert!(e.to_string().contains("--numerics f32"), "{e}");
                }
            }
        }
    }

    #[test]
    fn cuda_class_linear_q6k_selects_cube() {
        let q6k = QuantRegistry::require("q6_k").unwrap();
        let l = cuda_default().build(parts("blk.0.ffn_down", q6k)).unwrap();
        assert_eq!(l.kctx.numerics, NumericsProfile::F32);
        assert_eq!(Plugin::id(l.kernel), "qmatmul_kquant_dense");
        let q8 = QuantRegistry::require("q8_0").unwrap();
        let l = cuda_default().build(parts("blk.0.attn_q", q8)).unwrap();
        assert_eq!(l.kctx.numerics, NumericsProfile::GgmlCuda);
    }

    #[test]
    fn cuda_class_linear_host_only_refused() {
        let e = cuda_default()
            .build(parts("blk.3.ffn_up", &OpaqueFormat))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("blk.3.ffn_up") && e.contains("opaque_test"),
            "{e}"
        );
        assert!(e.contains("no CUDA path"), "{e}");
        let uncovered = QuantRegistry::require("q3_k").unwrap();
        let e = cuda_default()
            .build(parts("blk.3.ffn_gate", uncovered))
            .unwrap_err()
            .to_string();
        assert!(e.contains("blk.3.ffn_gate") && e.contains("q3_k"), "{e}");
        assert!(e.contains("no CUDA device kernel"), "{e}");
    }
}
