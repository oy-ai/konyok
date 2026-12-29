// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O). The byte-level effect of a `via` chain (2.5,  D8); the
//! type-level effect stays [`crate::adapter::ty_after`]. Header-only planning ([`plan`], [`total`])
//! and load-time realisation ([`realize`]): a step keeps a zero-copy view of the file tensor
//! when it can ([`copies`] is `false`), else it owns its bytes. The opt adapters (`permute`,
//! `transpose(true)`, `split` axis ≥ 1, `concat`, `scale`) answer `Unsupported` until 5L05–5L07.

use crate::resolved::{Resolved, TensorTy};
use crate::schema::{Adapter, DequantTo};
use konyok_core::{Error, GgmlType, Result, SharedBytes};
use konyok_loader::WeightSource;
use std::collections::BTreeSet;

mod dequant;
mod noop;
mod plan;
mod split;

pub use plan::{plan, realize, total};

/// A tensor's bytes after some steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Data {
    /// Bytes `off..off + len` of the FILE tensor (zero-copy).
    View {
        off: u64,
        len: u64,
    },
    Owned(Vec<u8>),
}

/// A tensor after some steps: its type and bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Laid {
    pub ty: TensorTy,
    pub data: Data,
}

/// The header-only result of a chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Planned {
    pub ty: TensorTy,
    /// 0 = zero-copy; else the stored bytes of the result (V6 counts them).
    pub copy_bytes: u64,
}

/// File tensors by (source id, name).
pub trait Tensors {
    fn ty(&self, src: &str, name: &str) -> Option<TensorTy>;
    fn bytes(&self, src: &str, name: &str) -> Result<SharedBytes>;
}

impl Tensors for dyn WeightSource + '_ {
    fn ty(&self, src: &str, name: &str) -> Option<TensorTy> {
        let t = self.tensor(&key(self.format() == "mdf", src, name)).ok()?;
        crate::tensors::ty_of(&t).ok()
    }
    fn bytes(&self, src: &str, name: &str) -> Result<SharedBytes> {
        Ok(self.tensor(&key(self.format() == "mdf", src, name))?.bytes)
    }
}

/// The tensor key in a source: `<src>/<name>` in a composite (format `"mdf"`) source, else `name`.
pub fn key(composite: bool, src: &str, name: &str) -> String {
    if composite {
        format!("{src}/{name}")
    } else {
        name.to_string()
    }
}

/// Stored bytes of a tensor of type `ty`: rows · `konyok_quant::row_bytes(fmt, innermost)`, checked.
pub fn stored_bytes(ty: &TensorTy) -> Result<u64> {
    let fmt = konyok_quant::format_for_ggml(ty.ggml)?;
    let (inner, outer) = match ty.shape.split_last() {
        Some((i, o)) => (*i, o),
        None => (1, &[][..]),
    };
    let overflow = || Error::Format(format!("tensor size of {:?} overflows", ty.shape));
    let rows = outer
        .iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d))
        .ok_or_else(overflow)?;
    let row = konyok_quant::row_bytes(fmt, usize::try_from(inner).map_err(|_| overflow())?)?;
    rows.checked_mul(row as u64).ok_or_else(overflow)
}

/// Whether `a` on a tensor of type `ty` copies bytes. `false`: `split` axis 0, `reshape`,
/// `transform`, `transpose(false)`, an identity `permute`, `dequant` to the same type.
pub fn copies(a: &Adapter, ty: &TensorTy) -> bool {
    match a {
        Adapter::Split { axis, .. } => *axis != 0,
        Adapter::Reshape(_) | Adapter::Transform(_) | Adapter::Transpose(false) => false,
        Adapter::Permute(p) => !identity(p),
        Adapter::Dequant(to) => dequant_ty(*to) != ty.ggml,
        Adapter::Transpose(true) | Adapter::Concat(_) | Adapter::Scale(_) => true,
    }
}

/// One step: `x` after `a`. `file` is the whole file tensor (what a `View` points into), `src`
/// its source id, `t` resolves the tensors an adapter names (`concat`, `scale`).
#[allow(dead_code)]
pub(crate) fn step(a: &Adapter, x: Laid, file: &[u8], src: &str, t: &dyn Tensors) -> Result<Laid> {
    match a {
        Adapter::Split { axis: 0, .. } => split::apply(a, x, file, src, t),
        Adapter::Reshape(_) | Adapter::Transform(_) | Adapter::Transpose(false) => {
            noop::apply(a, x, file, src, t)
        }
        Adapter::Permute(p) if identity(p) => noop::apply(a, x, file, src, t),
        Adapter::Dequant(_) => dequant::apply(a, x, file, src, t),
        other => Err(Error::Unsupported(format!(
            "layout: adapter {other:?} is not implemented (5L05–5L07 not queued)"
        ))),
    }
}

/// The load option `dense`: appends [`Adapter::Dequant(to)`] at the end of `via` of every weight
/// that stores a dense matrix (slot `w` or `bank`, file type F32 / F16 / BF16, two or more
/// dimensions, innermost dimension a multiple of 32), one matrix after the other at load. A tensor
/// a slot `table` also references is left alone: the same tensor must get the same `via` everywhere
/// (rule D1), and the token table is read on the host from the mapped file, so it needs no device
/// memory. Slot `table`, convolution weights (slot `k`), norms and biases stay as they are.
/// Returns how many weights were adapted.
pub fn convert_dense(resolved: &mut Resolved, to: DequantTo) -> usize {
    let table: BTreeSet<(String, String)> = resolved
        .weights
        .iter()
        .filter(|w| w.slot == "table")
        .filter_map(|w| Some((w.src.clone(), w.file.clone()?)))
        .collect();
    let mut count = 0;
    for w in &mut resolved.weights {
        if w.slot != "w" && w.slot != "bank" {
            continue;
        }
        let Some(file) = w.file.as_deref() else {
            continue;
        };
        if table.contains(&(w.src.clone(), file.to_string())) {
            continue;
        }
        let dense_float = w.ty.as_ref().is_some_and(|ty| {
            ty.ggml == GgmlType::F32 || ty.ggml == GgmlType::F16 || ty.ggml == GgmlType::BF16
        });
        if !dense_float {
            continue;
        }
        let aligned = w
            .ty
            .as_ref()
            .is_some_and(|ty| ty.shape.len() >= 2 && ty.shape.last().is_some_and(|&d| d % 32 == 0));
        if !aligned {
            continue;
        }
        w.via.push(Adapter::Dequant(to));
        count += 1;
    }
    count
}

/// The ggml type `dequant: to` produces.
pub(crate) fn dequant_ty(to: DequantTo) -> GgmlType {
    match to {
        DequantTo::F32 => GgmlType::F32,
        DequantTo::F16 => GgmlType::F16,
        DequantTo::Q8_0 => GgmlType::Q8_0,
    }
}

fn identity(p: &[u32]) -> bool {
    p.iter().enumerate().all(|(i, &v)| v as usize == i)
}
