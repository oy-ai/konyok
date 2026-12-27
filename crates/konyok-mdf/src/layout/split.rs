// SPDX-License-Identifier: Apache-2.0

//! 5L02 (H). Layout adapter `split`.

use crate::adapter::ty_after;
use crate::expr::eval_str;
use crate::layout::{Data, Laid, Tensors, stored_bytes};
use crate::limits::Limits;
use crate::resolved::{Val, VarEnv};
use crate::schema::Adapter;
use konyok_core::{Error, Result};

/// 5L02. `split` axis 0: a row range (`rb` = stored bytes / rows); a `View` stays a view, `Owned` is cut. Axis ≥ 1 → `Unsupported` naming the adapter.
pub(crate) fn apply(
    a: &Adapter,
    x: Laid,
    _file: &[u8],
    _src: &str,
    _t: &dyn Tensors,
) -> Result<Laid> {
    let Adapter::Split { axis, sizes, take } = a else {
        return Err(Error::Internal(format!("split::apply on {a:?}")));
    };
    if *axis != 0 {
        return Err(Error::Unsupported(format!(
            "layout: adapter {a:?} on axis {axis} is not implemented (5L05 not queued)"
        )));
    }
    let env = VarEnv::default();
    let ty = ty_after(&x.ty, a, &env)?;
    let sizes = sizes
        .iter()
        .map(|s| match eval_str(&s.0, &env, &Limits::DEFAULT)? {
            Val::Int(v) if v > 0 => Ok(v as u64),
            other => Err(Error::Format(format!(
                "split size {:?} must be a positive integer, got {other:?}",
                s.0
            ))),
        })
        .collect::<Result<Vec<u64>>>()?;
    let rb = stored_bytes(&x.ty)? / x.ty.shape[0];
    let take = *take as usize;
    let start = sizes[..take].iter().sum::<u64>() * rb;
    let len = sizes[take] * rb;
    let data = match x.data {
        Data::View { off, len: all } if start + len <= all => Data::View {
            off: off + start,
            len,
        },
        Data::View { .. } => {
            return Err(Error::Format(format!(
                "split rows {start}+{len} past the view"
            )));
        }
        Data::Owned(b) => {
            let bytes = b
                .get(start as usize..(start + len) as usize)
                .ok_or_else(|| {
                    Error::Format(format!("split rows {start}+{len} past the tensor"))
                })?;
            Data::Owned(bytes.to_vec())
        }
    };
    Ok(Laid { ty, data })
}
