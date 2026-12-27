// SPDX-License-Identifier: Apache-2.0

//! 5C0 (O). Frozen `via` ( D2): adapters are expanded with the node, so
//! [`crate::resolved::BoundWeight::via`] holds literals only and needs no context later.

use crate::expr::eval_str;
use crate::resolved::{Cx, Env, Val};
use crate::schema::{Adapter, ExprText, TensorSpec};
use konyok_core::{Error, Result};

/// Deepest nesting of `via` chains (a `concat` or `scale` tensor carries its own `via`).
const MAX_NEST: usize = 4;

/// D2. Every expression in `split.sizes` and `reshape` becomes its integer text; every tensor
/// template in `concat` and `scale` (name, fallback, its own `via`) is expanded. Nesting ≤ 4.
pub fn freeze(via: &[Adapter], cx: &Cx<'_>) -> Result<Vec<Adapter>> {
    chain(via, cx, 1)
}

fn chain(via: &[Adapter], cx: &Cx<'_>, depth: usize) -> Result<Vec<Adapter>> {
    if depth > MAX_NEST && !via.is_empty() {
        return Err(Error::Format(format!(
            "via: adapters nest deeper than {MAX_NEST}"
        )));
    }
    via.iter()
        .map(|a| {
            Ok(match a {
                Adapter::Split { axis, sizes, take } => Adapter::Split {
                    axis: *axis,
                    sizes: ints(sizes, cx)?,
                    take: *take,
                },
                Adapter::Reshape(dims) => Adapter::Reshape(ints(dims, cx)?),
                Adapter::Concat(ts) => Adapter::Concat(
                    ts.iter()
                        .map(|t| tensor(t, cx, depth))
                        .collect::<Result<_>>()?,
                ),
                Adapter::Scale(t) => Adapter::Scale(Box::new(tensor(t, cx, depth)?)),
                other => other.clone(),
            })
        })
        .collect()
}

fn ints(xs: &[ExprText], cx: &Cx<'_>) -> Result<Vec<ExprText>> {
    xs.iter()
        .map(|x| match eval_str(&x.0, cx, &cx.lim)? {
            Val::Int(v) => Ok(ExprText(v.to_string())),
            other => Err(Error::Format(format!(
                "via: {:?} must be an integer, got {other:?}",
                x.0
            ))),
        })
        .collect()
}

fn tensor(t: &TensorSpec, cx: &Cx<'_>, depth: usize) -> Result<TensorSpec> {
    Ok(match t {
        TensorSpec::Name(n) => TensorSpec::Name(cx.expand(n)?),
        TensorSpec::Full(f) => {
            let mut f = f.clone();
            f.name = cx.expand(&f.name)?;
            f.fallback = f.fallback.map(|s| cx.expand(&s)).transpose()?;
            f.via = chain(&f.via, cx, depth + 1)?;
            TensorSpec::Full(f)
        }
    })
}
