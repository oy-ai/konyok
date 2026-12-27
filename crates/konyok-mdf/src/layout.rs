// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O). The byte-level effect of a `via` chain (2.5,  D8); the
//! type-level effect stays [`crate::adapter::ty_after`]. Header-only planning ([`plan`], [`total`])
//! and load-time realisation ([`realize`]): a step keeps a zero-copy view of the file tensor
//! when it can ([`copies`] is `false`), else it owns its bytes. The opt adapters (`permute`,
//! `transpose(true)`, `split` axis ≥ 1, `concat`, `scale`) answer `Unsupported` until 5L05–5L07.

use crate::resolved::TensorTy;
use crate::schema::{Adapter, DequantTo};
use konyok_core::{Error, GgmlType, Result, SharedBytes};
use konyok_loader::WeightSource;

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
