// SPDX-License-Identifier: Apache-2.0

//! Task E02 (H): weights from bound weights ← `plugins/konyok-model-qwen35/src/weights.rs` (whole
//! file) + `model.rs:91–196` (`Loader::{linear, linear_flat, bank, dense, norm, vec1}`) at
//! `4c1df10`. The input is a [`BoundWeight`] (its `file`, `ty`, `site`) instead of a
//! `ResolvedTensor`; `wi` is an index into `Loader::r.weights`. Every function adds the bytes it
//! loads to `Loader::bytes`; `linear` and `bank` load each weight once (`Loader::{linears,banks}`).
//! An absent optional weight (`file: None`) is `Error::Internal` here (callers check first).
//! V12-03: `linear_b` adds the `b` slot as the linear's bias. 5E05: [`Loader::raw`] reads the file
//! tensor by `konyok_mdf::layout::key` and realises its `via` chain (`konyok_mdf::layout::realize`:
//! `split` axis 0 stays a view, `dequant` owns its bytes).

use crate::eager::cx::Loader;
use crate::eager::lightops::NormWeight;
use crate::open::Files;
use crate::seams::ExpertBank;
use burn::tensor::{Tensor, TensorData};
use konyok_core::{DType, Error, GgmlType, Result, SharedBytes};
use konyok_graph::{Linear, LinearParts};
use konyok_loader::source::RawTensor;
use konyok_loader::transform::InputTransform;
use konyok_mdf::layout::Data;
use konyok_mdf::resolved::{BoundWeight, HParams};
use konyok_quant::{QWeight, QuantFormat, QuantRegistry};
use std::sync::Arc;

/// `weights.rs::format_of`.
pub fn format_of(raw: &RawTensor) -> Result<&'static dyn QuantFormat> {
    if let Some(t) = raw.ggml_type {
        return konyok_quant::format_for_ggml(t);
    }
    let id = match &raw.dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        other => {
            return Err(Error::Unsupported(format!(
                "{}: stored as {other:?}, no quant plugin",
                raw.name
            )));
        }
    };
    QuantRegistry::require(id)
}

/// `Tensors::qweight` / `qweight_any` after the shape check: the packed weight of `raw`.
fn packed(raw: RawTensor, rows: usize, cols: usize) -> Result<QWeight> {
    let format = format_of(&raw)?;
    let need = konyok_quant::row_bytes(format, cols)?
        .checked_mul(rows)
        .ok_or_else(|| Error::Format(format!("{}: size overflows", raw.name)))?;
    if raw.bytes.len() != need {
        return Err(Error::Format(format!(
            "{}: {} bytes, {} needs {need}",
            raw.name,
            raw.bytes.len(),
            format.id()
        )));
    }
    Ok(QWeight {
        name: raw.name,
        format,
        rows,
        cols,
        host: raw.bytes,
        device: None,
        ternary: false,
    })
}

/// The shape of `w` as `usize`s: the file shape after its `via` chain
/// (`konyok_mdf::adapter::ty_after`, frozen literals: an empty env).
fn dims(w: &BoundWeight) -> Result<Vec<usize>> {
    let mut ty =
        w.ty.clone()
            .ok_or_else(|| Error::Internal(format!("{}: no file type", w.site)))?;
    let env = HParams::default();
    for a in &w.via {
        ty = konyok_mdf::adapter::ty_after(&ty, a, &env)?;
    }
    Ok(ty.shape.iter().map(|&d| d as usize).collect())
}

/// Whether the `via` chain of `w` copies bytes: any step for which
/// [`konyok_mdf::layout::copies`] is true. Such a weight is an owned conversion made while loading
/// (not a view of the file), so after its device upload its host bytes can be freed.
fn converted(w: &BoundWeight) -> Result<bool> {
    let mut ty =
        w.ty.clone()
            .ok_or_else(|| Error::Internal(format!("{}: no file type", w.site)))?;
    let env = HParams::default();
    let mut copied = false;
    for a in &w.via {
        copied |= konyok_mdf::layout::copies(a, &ty);
        ty = konyok_mdf::adapter::ty_after(&ty, a, &env)?;
    }
    Ok(copied)
}

/// The dtype of a tensor of ggml type `g` (`old` when no plugin names one).
fn dtype_of(g: GgmlType, old: DType) -> DType {
    match g {
        GgmlType::F32 => DType::F32,
        GgmlType::F16 => DType::F16,
        GgmlType::BF16 => DType::BF16,
        _ => konyok_quant::format_for_ggml(g)
            .ok()
            .and_then(|f| DType::quant(f.id()))
            .unwrap_or(old),
    }
}

impl Loader {
    /// The bound weight `wi`.
    pub fn bound(&self, wi: u32) -> Result<&BoundWeight> {
        self.r
            .weights
            .get(wi as usize)
            .ok_or_else(|| Error::Internal(format!("weight {wi} out of range")))
    }

    /// `Tensors::raw`: the file tensor of `w` by `konyok_mdf::layout::key` (`<src>/<name>` in a
    /// composite source); with a `via` chain, `konyok_mdf::layout::realize` (a `View` slices the file
    /// bytes, `Owned` bytes are the result) with the type after the chain.
    pub fn raw(&self, w: &BoundWeight) -> Result<RawTensor> {
        let name = w
            .file
            .as_deref()
            .ok_or_else(|| Error::Internal(format!("{}: absent optional weight", w.site)))?;
        let composite = self.source.format() == "mdf";
        let mut t = self
            .source
            .tensor(&konyok_mdf::layout::key(composite, &w.src, name))?;
        if w.via.is_empty() {
            return Ok(t);
        }
        let laid = konyok_mdf::layout::realize(w, &Files(self.source.as_ref()))?;
        t.bytes = match laid.data {
            Data::View { off, len } => {
                let (off, len) = (usize::try_from(off), usize::try_from(len));
                let (Ok(off), Ok(len)) = (off, len) else {
                    return Err(Error::Format(format!("{}: view past usize", w.site)));
                };
                t.bytes.slice(off..off + len)?
            }
            Data::Owned(b) => SharedBytes::from_vec(b),
        };
        t.shape = laid.ty.shape.iter().map(|&d| d as usize).collect();
        if t.ggml_type != Some(laid.ty.ggml) {
            t.dtype = dtype_of(laid.ty.ggml, t.dtype);
            t.ggml_type = Some(laid.ty.ggml);
        }
        Ok(t)
    }

    /// `Tensors::dense`: `numel` f32 values (any float type decoded).
    pub fn dense(&mut self, wi: u32, numel: usize) -> Result<Vec<f32>> {
        let raw = self.raw(self.bound(wi)?)?;
        let have: usize = raw.shape.iter().product();
        if have != numel {
            return Err(Error::Format(format!(
                "{}: shape {:?} ({have} values), expected {numel}",
                raw.name, raw.shape
            )));
        }
        let v = konyok_quant::decode_row(format_of(&raw)?, raw.bytes.as_slice(), numel)?;
        self.bytes += 4 * numel as u64;
        Ok(v)
    }

    /// `Tensors::qweight`: a `[rows, cols]` matmul weight.
    pub fn qweight(&self, w: &BoundWeight, rows: usize, cols: usize) -> Result<QWeight> {
        let raw = self.raw(w)?;
        if raw.shape != [rows, cols] {
            return Err(Error::Format(format!(
                "{}: shape {:?}, expected [{rows}, {cols}]",
                raw.name, raw.shape
            )));
        }
        packed(raw, rows, cols)
    }

    /// `Tensors::qweight_any`: `rows · cols` values in any shape.
    pub fn qweight_any(&self, w: &BoundWeight, rows: usize, cols: usize) -> Result<QWeight> {
        let raw = self.raw(w)?;
        let have: usize = raw.shape.iter().product();
        if have != rows * cols {
            return Err(Error::Format(format!(
                "{}: shape {:?}, expected {rows} x {cols} values",
                raw.name, raw.shape
            )));
        }
        packed(raw, rows, cols)
    }

    /// The memo index of weight `wi`: the first bound weight with the same `(src, file, via)`,
    /// so two nodes that bind one tensor (dory's loops) share one linear or bank.
    fn memo_key(&self, wi: u32) -> Result<u32> {
        let w = self.bound(wi)?;
        let first = self
            .r
            .weights
            .iter()
            .position(|b| b.src == w.src && b.file == w.file && b.via == w.via);
        Ok(first.map_or(wi, |j| j as u32))
    }

    /// Records a linear of weight `wi` (bytes counted, memoised in `linears`). A weight converted
    /// while loading (`converted`) gives up its host bytes once built on the device.
    fn put_linear(
        &mut self,
        wi: u32,
        site: String,
        weight: QWeight,
        input_transform: Option<InputTransform>,
        bias: Option<Tensor<1>>,
    ) -> Result<Arc<Linear>> {
        self.bytes += weight.host.len() as u64;
        let mut l = self.factory.build(LinearParts {
            site,
            weight,
            bias,
            input_transform,
        })?;
        if converted(self.bound(wi)?)? {
            l.drop_host_bytes();
        }
        let l = Arc::new(l);
        self.linears.insert(wi, l.clone());
        Ok(l)
    }

    /// `Loader::linear`: site `w.site`, rows × cols from the bound type (leading 1 dims dropped,
    /// then `[n]` = `[1, n]`: N07 re-spec), the input transform from
    /// `transforms`; memoised in `linears`.
    pub fn linear(&mut self, wi: u32) -> Result<Arc<Linear>> {
        self.linear_with(wi, None)
    }

    /// [`Loader::linear`] with an optional bias (memoised by the weight; a cached linear whose
    /// bias presence differs is rebuilt). The site is the requesting weight's, so a tied output is
    /// `output`; the memo key is the first weight that binds the same tensor.
    fn linear_with(&mut self, wi: u32, bias: Option<Tensor<1>>) -> Result<Arc<Linear>> {
        let site = self.bound(wi)?.site.clone();
        let wi = self.memo_key(wi)?;
        if let Some(l) = self.linears.get(&wi)
            && l.bias().is_some() == bias.is_some()
        {
            return Ok(l.clone());
        }
        let w = self.bound(wi)?.clone();
        let d = dims(&w)?;
        let m = &d[d.iter().position(|&x| x != 1).unwrap_or(d.len())..];
        let (rows, cols) = match *m {
            [] => (1, 1),
            [n] => (1, n),
            [r, c] => (r, c),
            _ => return Err(Error::Format(format!("{}: not a matrix", w.site))),
        };
        let weight = if d == [rows, cols] {
            self.qweight(&w, rows, cols)?
        } else {
            self.qweight_any(&w, rows, cols)?
        };
        let input_transform = match self.transforms.get(&weight.name) {
            None => None,
            Some(tr @ InputTransform::Hadamard { .. }) => Some(tr.clone()),
            Some(InputTransform::InverseHadamardAfterLookup { .. }) => {
                return Err(Error::Unsupported(format!(
                    "{}: weight {} carries an after-lookup transform (tied output of a rotated \
                     embedding is not supported)",
                    w.site, weight.name
                )));
            }
        };
        self.put_linear(wi, site, weight, input_transform, bias)
    }

    /// `Loader::linear_flat` (e.g. the `[n_embd]` shared-expert gate as a `[1, n_embd]` linear);
    /// memoised in `linears`.
    pub fn linear_flat(&mut self, wi: u32, rows: usize, cols: usize) -> Result<Arc<Linear>> {
        let site = self.bound(wi)?.site.clone();
        let wi = self.memo_key(wi)?;
        if let Some(l) = self.linears.get(&wi) {
            return Ok(l.clone());
        }
        let w = self.bound(wi)?.clone();
        let weight = self.qweight_any(&w, rows, cols)?;
        self.put_linear(wi, site, weight, None, None)
    }

    /// `Loader::linear` with a bias (task V12-03): weight `wi` as [`Loader::linear`] does, the
    /// `b` slot `bi` (a bound `[rows]` vector, `None` = no bias) as [`konyok_graph::Linear::bias`];
    /// memoised with the weight.
    pub fn linear_b(&mut self, wi: u32, bi: Option<u32>) -> Result<Arc<Linear>> {
        let bias = match bi {
            None => None,
            Some(bi) => {
                let n = dims(self.bound(bi)?)?.iter().product();
                Some(self.vec1(bi, n)?)
            }
        };
        self.linear_with(wi, bias)
    }

    /// `Loader::bank`: a `[n_expert, rows, cols]` expert bank (`ExpertBank::new`, F13); memoised.
    pub fn bank(&mut self, wi: u32) -> Result<Arc<ExpertBank>> {
        let wi = self.memo_key(wi)?;
        if let Some(b) = self.banks.get(&wi) {
            return Ok(b.clone());
        }
        let w = self.bound(wi)?.clone();
        let [n_expert, rows, cols] = dims(&w)?[..] else {
            return Err(Error::Format(format!("{}: not a 3-D bank", w.site)));
        };
        let raw = self.raw(&w)?;
        if raw.shape != [n_expert, rows, cols] {
            return Err(Error::Format(format!(
                "{}: shape {:?}, expected [{n_expert}, {rows}, {cols}]",
                raw.name, raw.shape
            )));
        }
        if self.transforms.contains_key(&raw.name) {
            return Err(Error::Unsupported(format!(
                "{}: input transforms on expert weights",
                w.site
            )));
        }
        let format = format_of(&raw)?;
        self.bytes += raw.bytes.len() as u64;
        let b = Arc::new(ExpertBank::new(
            w.site,
            format,
            n_expert,
            rows,
            cols,
            raw.bytes,
            &self.kctx,
            &self.device,
        )?);
        self.banks.insert(wi, b.clone());
        Ok(b)
    }

    /// `Loader::norm`: an `n`-wide norm weight.
    pub fn norm(&mut self, wi: u32, n: usize) -> Result<NormWeight> {
        let v = self.dense(wi, n)?;
        NormWeight::new(v, &self.device)
    }

    /// `Loader::vec1`: an `n`-long vector on the device.
    pub fn vec1(&mut self, wi: u32, n: usize) -> Result<Tensor<1>> {
        let v = self.dense(wi, n)?;
        Ok(Tensor::from_data(TensorData::new(v, [n]), &self.device))
    }
}
