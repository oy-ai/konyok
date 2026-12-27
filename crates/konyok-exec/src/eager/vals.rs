// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). [`Dyn`]: a value of the eager executor, the
//! device form of [`konyok_ir::ty::HostVal`].

use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use konyok_core::{Error, Result};
use konyok_ir::ty::HostVal;
use konyok_tokenizer::TokenId;

/// Expert picks `sel[T,K]`: ids on the host (row-major), weights `[T, K]` on the device.
#[derive(Debug, Clone)]
pub struct Sel {
    pub k: usize,
    pub ids: Vec<u32>,
    pub w: Tensor<2>,
}

/// A value. Activations keep the layout their writer produced: `A2` = `[T, W]` (trailing dims
/// flattened), `A3` = `[T, H, D]`; [`Dyn::a2`] and [`Dyn::a3`] convert by reshape.
#[derive(Debug, Clone)]
pub enum Dyn {
    A2(Tensor<2>),
    A3(Tensor<3>),
    /// `ids[T]`, on the host.
    Ids(Vec<TokenId>),
    Sel(Sel),
    /// A selection `idx[T,K]` on the device: `[T, 1 + K]`, always I32. Row t is `[count, ids..]`:
    /// `count` in `0..=K`, then `count` ids, strictly ascending, then -1 up to the width (the host
    /// form's `u32::MAX`, bit for bit). A reader stops at `count` and never looks at the padding.
    /// What an id names is the reader's `block` attr: block b is the key positions
    /// `b * block .. (b + 1) * block`, and `count` 0 lifts the restriction (it does not mean "no
    /// keys").
    Idx(Tensor<2, Int>),
}

fn kind_err(want: &str, got: &Dyn) -> Error {
    let g = match got {
        Dyn::A2(_) | Dyn::A3(_) => "activation",
        Dyn::Ids(_) => "ids",
        Dyn::Sel(_) => "sel",
        Dyn::Idx(_) => "idx",
    };
    Error::Internal(format!("value: expected {want}, found {g}"))
}

impl Dyn {
    /// `[T, W]`.
    pub fn a2(&self) -> Result<Tensor<2>> {
        match self {
            Dyn::A2(t) => Ok(t.clone()),
            Dyn::A3(t) => {
                let [n, h, d] = t.dims();
                Ok(t.clone().reshape([n, h * d]))
            }
            o => Err(kind_err("an activation", o)),
        }
    }

    /// `[T, heads, W / heads]`.
    pub fn a3(&self, heads: usize) -> Result<Tensor<3>> {
        let t = self.a2()?;
        let [n, w] = t.dims();
        if heads == 0 || !w.is_multiple_of(heads) {
            return Err(Error::Internal(format!(
                "value: width {w} is not {heads} heads"
            )));
        }
        Ok(t.reshape([n, heads, w / heads]))
    }

    pub fn ids(&self) -> Result<&[TokenId]> {
        match self {
            Dyn::Ids(v) => Ok(v),
            o => Err(kind_err("ids", o)),
        }
    }

    pub fn sel(&self) -> Result<&Sel> {
        match self {
            Dyn::Sel(s) => Ok(s),
            o => Err(kind_err("sel", o)),
        }
    }

    /// The device form of a selection from its host form, `width` = `1 + K` values per row
    /// ([`Dyn::Idx`]).
    pub fn idx_from_host(ids: &[u32], width: usize, dev: &Device) -> Result<Dyn> {
        if width == 0 || !ids.len().is_multiple_of(width) {
            return Err(Error::InvalidInput(format!(
                "host idx: {} values in rows of {width}",
                ids.len()
            )));
        }
        let signed: Vec<i32> = ids.iter().map(|id| id.cast_signed()).collect();
        let data = TensorData::new(signed, [ids.len() / width, width]);
        Ok(Dyn::Idx(Tensor::from_data(data, (dev, DType::I32))))
    }

    /// The selection `[T, 1 + K]` ([`Dyn::Idx`]); any integer type but I32 is refused, so a kernel
    /// can bind the buffer as it is.
    pub fn idx(&self) -> Result<&Tensor<2, Int>> {
        match self {
            Dyn::Idx(ids) if ids.dtype() == DType::I32 => Ok(ids),
            Dyn::Idx(ids) => Err(Error::Internal(format!(
                "value: idx of {:?}, want I32",
                ids.dtype()
            ))),
            other => Err(kind_err("idx", other)),
        }
    }

    /// Rows (`T`).
    pub fn rows(&self) -> usize {
        match self {
            Dyn::A2(t) => t.dims()[0],
            Dyn::A3(t) => t.dims()[0],
            Dyn::Ids(v) => v.len(),
            Dyn::Sel(s) => s.w.dims()[0],
            Dyn::Idx(ids) => ids.dims()[0],
        }
    }

    /// The host form (tests, reference comparisons).
    pub fn to_host(&self) -> Result<HostVal> {
        Ok(match self {
            Dyn::A2(t) => HostVal::F32 {
                shape: t.dims().to_vec(),
                data: konyok_ops::tensor::to_host(t.clone())?,
            },
            Dyn::A3(t) => HostVal::F32 {
                shape: t.dims().to_vec(),
                data: konyok_ops::tensor::to_host(t.clone())?,
            },
            Dyn::Ids(v) => HostVal::U32 {
                shape: vec![v.len()],
                data: v.clone(),
            },
            Dyn::Sel(s) => HostVal::Sel {
                k: s.k,
                ids: s.ids.clone(),
                w: konyok_ops::tensor::to_host(s.w.clone())?,
            },
            Dyn::Idx(_) => {
                let ids = self.idx()?;
                let data = ids
                    .clone()
                    .try_into_data()
                    .map_err(|e| Error::Internal(format!("idx read-back: {e:?}")))?;
                HostVal::U32 {
                    shape: ids.dims().to_vec(),
                    data: data.iter::<i32>().map(i32::cast_unsigned).collect(),
                }
            }
        })
    }

    /// The device form of a host value: `F32` of rank 1–2 → `A2` (rank 1 = one row), rank 3 →
    /// `A3`, higher ranks flatten to `A2`; `U32` → `Ids` (a selection has the same host kind and
    /// takes [`Dyn::idx_from_host`]); `Sel` → `Sel`.
    pub fn from_host(v: &HostVal, dev: &Device) -> Result<Dyn> {
        Ok(match v {
            HostVal::F32 { shape, data } => {
                let n: usize = shape.iter().product();
                if n != data.len() {
                    return Err(Error::InvalidInput(format!(
                        "host value: shape {shape:?}, {} values",
                        data.len()
                    )));
                }
                match shape.as_slice() {
                    [h, d, w] => Dyn::A3(Tensor::from_data(
                        TensorData::new(data.clone(), [*h, *d, *w]),
                        dev,
                    )),
                    [w] => Dyn::A2(Tensor::from_data(
                        TensorData::new(data.clone(), [1, *w]),
                        dev,
                    )),
                    [t, ..] => Dyn::A2(Tensor::from_data(
                        TensorData::new(data.clone(), [*t, n / t.max(&1)]),
                        dev,
                    )),
                    [] => return Err(Error::InvalidInput("host value: rank 0".into())),
                }
            }
            HostVal::U32 { data, .. } => Dyn::Ids(data.clone()),
            HostVal::Sel { k, ids, w } => {
                if *k == 0 || ids.len() != w.len() || !w.len().is_multiple_of(*k) {
                    return Err(Error::InvalidInput(format!(
                        "host sel: k {k}, {} ids, {} weights",
                        ids.len(),
                        w.len()
                    )));
                }
                Dyn::Sel(Sel {
                    k: *k,
                    ids: ids.clone(),
                    w: Tensor::from_data(TensorData::new(w.clone(), [w.len() / k, *k]), dev),
                })
            }
        })
    }
}
