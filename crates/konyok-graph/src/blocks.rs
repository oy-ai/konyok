// SPDX-License-Identifier: Apache-2.0

//! The shared block vocabulary every architecture plugin builds from: norms, embedding lookup and
//! gated FFNs. Each block validates its input shapes and returns `Err` before calling burn.
//! Built from `konyok_ops::tensor` ops where one exists (RMSNorm, SwiGLU); LayerNorm and the GELU gates
//! are compositions of burn ops here (move them to `konyok-ops` when a fused kernel appears).

use crate::linear::{Linear, MemoKey, TransformMemo};
use crate::sites::LinearSites;
use crate::transform::{self, HadamardMatrices, PreparedTransform};
use crate::{AdapterSegment, HadamardExec};
use burn::tensor::{Device, Int, Tensor, TensorData};
use konyok_core::{Error, Result};
use konyok_loader::transform::InputTransform;
use konyok_quant::QWeight;
use konyok_tokenizer::TokenId;

fn last_dim_check<const D: usize>(what: &str, x: &Tensor<D>, want: usize) -> Result<()> {
    let dims = x.dims();
    if D == 0 || dims[D - 1] != want {
        return Err(Error::InvalidInput(format!(
            "{what}: input shape {dims:?}, last dimension must be {want}"
        )));
    }
    Ok(())
}

/// RMSNorm over the last dimension: `x / sqrt(mean(x²) + eps) · w` (ggml `rms_norm` + `mul`).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor<1>,
    eps: f64,
}

impl RmsNorm {
    pub fn new(weight: Tensor<1>, eps: f64) -> Result<RmsNorm> {
        let [n] = weight.dims();
        if n == 0 || !(eps.is_finite() && eps >= 0.0) {
            return Err(Error::InvalidInput(format!(
                "rms_norm: width {n}, eps {eps}"
            )));
        }
        Ok(RmsNorm { weight, eps })
    }

    pub fn width(&self) -> usize {
        self.weight.dims()[0]
    }

    /// The weight `w` (`[width]`).
    pub fn weight(&self) -> &Tensor<1> {
        &self.weight
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Result<Tensor<D>> {
        last_dim_check("rms_norm", &x, self.width())?;
        Ok(konyok_ops::tensor::rms_norm(
            x,
            self.weight.clone(),
            self.eps,
        ))
    }
}

konyok_backend::with_cube! {
    fn is_cube(device: &Device) -> bool {
        konyok_ops::cube::is_cube(device)
    }
}

konyok_backend::without_cube! {
    fn is_cube(_device: &Device) -> bool {
        false
    }
}

/// LayerNorm over the last dimension with biased variance (torch `nn.LayerNorm`):
/// `(x − mean) / sqrt(var + eps) · w [+ b]`.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    weight: Tensor<1>,
    bias: Option<Tensor<1>>,
    eps: f64,
}

impl LayerNorm {
    pub fn new(weight: Tensor<1>, bias: Option<Tensor<1>>, eps: f64) -> Result<LayerNorm> {
        let [n] = weight.dims();
        if n == 0 || !(eps.is_finite() && eps >= 0.0) {
            return Err(Error::InvalidInput(format!(
                "layer_norm: width {n}, eps {eps}"
            )));
        }
        if let Some(b) = &bias
            && b.dims() != [n]
        {
            return Err(Error::InvalidInput(format!(
                "layer_norm: bias {:?} for width {n}",
                b.dims()
            )));
        }
        Ok(LayerNorm { weight, bias, eps })
    }

    pub fn width(&self) -> usize {
        self.weight.dims()[0]
    }

    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Result<Tensor<D>> {
        last_dim_check("layer_norm", &x, self.width())?;
        if konyok_backend::is_flex(&x.device()) || is_cube(&x.device()) {
            return konyok_ops::tensor::layer_norm(
                x,
                self.weight.clone(),
                self.bias.clone(),
                self.eps,
            );
        }
        let (var, mean) = x.clone().var_mean_bias(D - 1);
        let y = (x - mean) * (var + self.eps).sqrt().recip();
        let y = y * self.weight.clone().unsqueeze::<D>();
        Ok(match &self.bias {
            Some(b) => y + b.clone().unsqueeze::<D>(),
            None => y,
        })
    }
}

/// An embedding table: dense rows (f32 on the device) or a quantised weight decoded per lookup on
/// the host (`[vocab, width]`, rows = tokens).
#[derive(Debug, Clone)]
pub enum EmbeddingTable {
    Dense(Tensor<2>),
    Quant(QWeight),
}

/// Whether a packed embedding table is copied into owned host memory at load
/// (`KONYOK_EMBED_MMAP=1` keeps the zero-copy view of the weight file).
///
/// The lookup decodes rows on the host, so with the view every new token id touches a page of the
/// mmapped file. Once the kernel has reclaimed those file pages (the weights are uploaded, nothing
/// else reads the file, and the bench container's 32 GB limit or the host is under memory
/// pressure), each row is a major fault and a read from disk: the Linux Vulkan box / Qwen3.6, the "slow
/// processes" of vk-moe rounds 3-4 had 300-2,600 major faults per 512-token prefill, the GPU idle
/// between them (pp512 107-290 t/s instead of ~1,100) and decode at 45-51 instead of 57 t/s. The
/// copy costs the table's packed size in RAM (a few hundred MB) and nothing per lookup.
fn embed_resident() -> bool {
    konyok_config::section::<konyok_config::fixed::Mem>().embed_resident
}

/// Token-embedding lookup, optionally followed by an after-lookup transform
/// ([`InputTransform::InverseHadamardAfterLookup`]: rows stored in a rotated basis).
#[derive(Debug)]
pub struct Embedding {
    site: String,
    table: EmbeddingTable,
    vocab: usize,
    width: usize,
    device: Device,
    transform: Option<(InputTransform, PreparedTransform)>,
}

impl Embedding {
    /// `exec`/`mats`: how the after-lookup transform runs (take them from the model's
    /// [`LinearFactory`](crate::LinearFactory)).
    pub fn new(
        site: impl Into<String>,
        table: EmbeddingTable,
        transform: Option<InputTransform>,
        exec: HadamardExec,
        mats: &mut HadamardMatrices,
        device: &Device,
    ) -> Result<Embedding> {
        let site = site.into();
        let table = match table {
            EmbeddingTable::Quant(mut q) if embed_resident() => {
                q.host = konyok_core::SharedBytes::from_vec(q.host.as_slice().to_vec());
                EmbeddingTable::Quant(q)
            }
            t => t,
        };
        let (vocab, width) = match &table {
            EmbeddingTable::Dense(t) => {
                let [v, w] = t.dims();
                (v, w)
            }
            EmbeddingTable::Quant(q) => {
                konyok_quant::row_bytes(q.format, q.cols)?;
                (q.rows, q.cols)
            }
        };
        if vocab == 0 || width == 0 {
            return Err(Error::InvalidInput(format!(
                "{site}: empty table {vocab}x{width}"
            )));
        }
        let transform = match transform {
            None => None,
            Some(t @ InputTransform::InverseHadamardAfterLookup { .. }) => {
                let p = PreparedTransform::new(&t, width, exec, mats)
                    .map_err(|e| Error::InvalidInput(format!("{site}: {e}")))?;
                Some((t, p))
            }
            Some(InputTransform::Hadamard { .. }) => {
                return Err(Error::InvalidInput(format!(
                    "{site}: a before-matmul transform cannot follow a lookup"
                )));
            }
        };
        Ok(Embedding {
            site,
            table,
            vocab,
            width,
            device: device.clone(),
            transform,
        })
    }

    pub fn site(&self) -> &str {
        &self.site
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// `[ids.len(), width]` rows (after the transform, if any).
    pub fn forward(&self, ids: &[TokenId]) -> Result<Tensor<2>> {
        if ids.is_empty() {
            return Err(Error::InvalidInput(format!("{}: no tokens", self.site)));
        }
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= self.vocab) {
            return Err(Error::InvalidInput(format!(
                "{}: token id {bad} out of range (vocab {})",
                self.site, self.vocab
            )));
        }
        let rows = match &self.table {
            EmbeddingTable::Dense(t) => {
                let idx: Vec<i32> = ids
                    .iter()
                    .map(|&id| {
                        i32::try_from(id).map_err(|_| {
                            Error::InvalidInput(format!("{}: token id {id} too large", self.site))
                        })
                    })
                    .collect::<Result<_>>()?;
                let idx =
                    Tensor::<1, Int>::from_data(TensorData::new(idx, [ids.len()]), &t.device());
                t.clone().select(0, idx)
            }
            EmbeddingTable::Quant(_) => {
                let out = self.host_rows(ids)?.ok_or_else(|| {
                    Error::Internal(format!("{}: packed table without host rows", self.site))
                })?;
                Tensor::<2>::from_data(TensorData::new(out, [ids.len(), self.width]), &self.device)
            }
        };
        self.after_lookup(rows)
    }

    /// The rows of `ids` decoded on the host (`[ids.len() · width]`, before the after-lookup
    /// transform) for a packed table; `None` for a dense (device) table. With
    /// [`after_lookup`](Self::after_lookup) on a device buffer holding them this is
    /// [`forward`](Self::forward) split at the upload: a replayed decode step writes the row into
    /// its fixed input buffer, and only the transform's launches are recorded.
    pub fn host_rows(&self, ids: &[TokenId]) -> Result<Option<Vec<f32>>> {
        let EmbeddingTable::Quant(q) = &self.table else {
            return Ok(None);
        };
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= self.vocab) {
            return Err(Error::InvalidInput(format!(
                "{}: token id {bad} out of range (vocab {})",
                self.site, self.vocab
            )));
        }
        let rb = konyok_quant::row_bytes(q.format, q.cols)?;
        let mut out = Vec::with_capacity(ids.len() * self.width);
        for &id in ids {
            let start = (id as usize).checked_mul(rb).ok_or_else(|| {
                Error::InvalidInput(format!("{}: row offset overflows", self.site))
            })?;
            let row = q.host.slice(start..start.saturating_add(rb))?;
            out.extend(konyok_quant::decode_row(q.format, row.as_slice(), q.cols)?);
        }
        Ok(Some(out))
    }

    /// The rows of `ids` looked up on the device (`[ids.len(), width]`, before the after-lookup
    /// transform) for a dense table; `None` for a packed one ([`host_rows`](Self::host_rows)).
    pub fn device_rows(&self, ids: &[TokenId]) -> Result<Option<Tensor<2>>> {
        let EmbeddingTable::Dense(t) = &self.table else {
            return Ok(None);
        };
        let idx: Vec<i32> = ids
            .iter()
            .map(|&id| {
                i32::try_from(id)
                    .ok()
                    .filter(|&i| (i as usize) < self.vocab)
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "{}: token id {id} out of range (vocab {})",
                            self.site, self.vocab
                        ))
                    })
            })
            .collect::<Result<_>>()?;
        let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [ids.len()]), &t.device());
        Ok(Some(t.clone().select(0, idx)))
    }

    /// The after-lookup transform (if any) of looked-up rows `[n, width]`.
    pub fn after_lookup(&self, rows: Tensor<2>) -> Result<Tensor<2>> {
        match &self.transform {
            Some((t, p)) => transform::apply(rows, t, p),
            None => Ok(rows),
        }
    }
}

/// Activation of a gated FFN's gate half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GluActivation {
    /// SwiGLU (`silu(gate) · up`; ggml `LLM_FFN_SILU` + `LLM_FFN_PAR`).
    Silu,
    /// GeGLU with exact erf GELU (torch `nn.GELU()`, ModernBERT).
    GeluErf,
    /// GeGLU with the tanh approximation (ggml `ggml_gelu`).
    GeluTanh,
}

/// The input projections of a gated FFN.
#[derive(Debug)]
pub enum GluProj {
    /// Separate gate and up weights (llama.cpp `ffn_gate`, `ffn_up`).
    Separate { gate: Box<Linear>, up: Box<Linear> },
    /// One fused weight whose output is `[gate | up]` along features: the *first* half is
    /// activated (HF ModernBERT `Wi`: `input, gate = Wi(x).chunk(2); act(input) · gate`).
    Fused { gate_up: Box<Linear> },
}

/// `down(act(gate(x)) · up(x))`.
#[derive(Debug)]
pub struct GluFfn {
    proj: GluProj,
    down: Linear,
    act: GluActivation,
    hidden: usize,
}

impl GluFfn {
    pub fn new(proj: GluProj, down: Linear, act: GluActivation) -> Result<GluFfn> {
        let (d_in, hidden) = match &proj {
            GluProj::Separate { gate, up } => {
                if gate.in_features() != up.in_features()
                    || gate.out_features() != up.out_features()
                {
                    return Err(Error::InvalidInput(format!(
                        "ffn: gate {} is {}x{}, up {} is {}x{}",
                        gate.site(),
                        gate.out_features(),
                        gate.in_features(),
                        up.site(),
                        up.out_features(),
                        up.in_features()
                    )));
                }
                (gate.in_features(), gate.out_features())
            }
            GluProj::Fused { gate_up } => {
                if !gate_up.out_features().is_multiple_of(2) {
                    return Err(Error::InvalidInput(format!(
                        "ffn: fused {} has an odd output width {}",
                        gate_up.site(),
                        gate_up.out_features()
                    )));
                }
                (gate_up.in_features(), gate_up.out_features() / 2)
            }
        };
        if down.in_features() != hidden || down.out_features() != d_in {
            return Err(Error::InvalidInput(format!(
                "ffn: down {} is {}x{}, expected {d_in}x{hidden}",
                down.site(),
                down.out_features(),
                down.in_features()
            )));
        }
        Ok(GluFfn {
            proj,
            down,
            act,
            hidden,
        })
    }

    pub fn d_model(&self) -> usize {
        self.down.out_features()
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// `x`: `[tokens, d_model]`. Memo keys: `(slot, "ffn_in")` for the input projections,
    /// `(slot, "ffn_down_in")` for the down projection.
    pub fn forward(
        &self,
        x: Tensor<2>,
        adapters: &[AdapterSegment],
        memo: &mut TransformMemo,
        slot: usize,
    ) -> Result<Tensor<2>> {
        let [tokens, d] = x.dims();
        if d != self.d_model() {
            return Err(Error::InvalidInput(format!(
                "ffn: input has {d} features, expected {}",
                self.d_model()
            )));
        }
        let key_in = MemoKey::new(slot, "ffn_in");
        let (gate, up) = match &self.proj {
            GluProj::Separate { gate, up } => (
                gate.forward(x.clone(), adapters, memo, key_in)?,
                up.forward(x, adapters, memo, key_in)?,
            ),
            GluProj::Fused { gate_up } => {
                let y = gate_up.forward(x, adapters, memo, key_in)?;
                let h = self.hidden;
                (
                    y.clone().slice([0..tokens, 0..h]),
                    y.slice([0..tokens, h..2 * h]),
                )
            }
        };
        let mid = konyok_ops::tensor::glu(
            match self.act {
                GluActivation::Silu => konyok_ops::tensor::Glu::Silu,
                GluActivation::GeluErf => konyok_ops::tensor::Glu::GeluErf,
                GluActivation::GeluTanh => konyok_ops::tensor::Glu::GeluTanh,
            },
            gate,
            up,
        )?;
        self.down
            .forward(mid, adapters, memo, MemoKey::new(slot, "ffn_down_in"))
    }
}

impl LinearSites for GluFfn {
    fn visit_linears(&self, f: &mut dyn FnMut(&Linear)) {
        match &self.proj {
            GluProj::Separate { gate, up } => {
                f(gate);
                f(up);
            }
            GluProj::Fused { gate_up } => f(gate_up),
        }
        f(&self.down);
    }
}
