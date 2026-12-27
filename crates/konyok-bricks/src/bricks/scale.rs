// SPDX-License-Identifier: Apache-2.0

//! Brick `scale` (B08, extended by BX-scale): `x · fn(s · mul)` per element, `s` cycled over
//! `over` values; no `s`: `x · fn(mul)`.
//! Attrs: `over` (int ≥ 1: 1 or a product of trailing dims; default the last dim; weight
//! `s?[over]`), `mul` (number, default 1), `fn` `id` | `sq` | `abs` | `softplus` (default `id`).
//! The fold `fn(s · mul)` is done in f32. Refusals in `infer` are `Error::Format` (helpers in
//! `crate::attr`; unknown attrs refused).
//!
//! 3v NV1: `y = (x·by − b)·fn(s·mul)`: attr `by` (a nonzero number or the word `sqrt_width`, √ of
//! the last dim; default 1), weight `b?[W]` (W the last dim); with neither it is the above
//! (gemma4v `(h·√E − std_bias)·std_scale`).
//!
//! a → a (same type).

use crate::attr::{bad, f32s, int, kinds, num, only, row, weight, word};
use crate::attr::prelude::*;
use konyok_ops::reference as r;

const FNS: &[&str] = &["id", "sq", "abs", "softplus"];

#[derive(Debug)]
pub struct Scale;

impl Plugin for Scale {
    fn id(&self) -> &'static str {
        "scale"
    }
}

/// `fn` applied to `v` (f32).
fn fold(f: &str, v: f32) -> f32 {
    match f {
        "sq" => v * v,
        "abs" => v.abs(),
        "softplus" => r::softplus_one(v),
        _ => v,
    }
}

/// `by` for rows of width `w` (`None` when absent).
fn by(a: &Attrs, w: usize) -> Result<Option<f32>> {
    let v = match a.get("by") {
        None => return Ok(None),
        Some(AttrVal::Lit(s) | AttrVal::Val(Val::Str(s))) if s == "sqrt_width" => (w as f32).sqrt(),
        Some(_) => num(a, "by")?.unwrap_or(0.0) as f32,
    };
    if v == 0.0 || !v.is_finite() {
        return Err(bad("attr `by`: want a nonzero number or sqrt_width"));
    }
    Ok(Some(v))
}

/// `mul` (default 1) and `fn` (default `id`).
fn mul_fn(a: &Attrs) -> Result<(f32, &'static str)> {
    let mul = num(a, "mul")?.unwrap_or(1.0) as f32;
    Ok((mul, word(a, "fn", FNS)?.unwrap_or("id")))
}

impl Brick for Scale {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["over", "mul", "fn", "by"])?;
        kinds("scale", ins, &[VKind::Act])?;
        let dims = row(&ins[0])?;
        let width = dims.last().map_or(1, |&d| u64::from(d));
        by(a, width as usize)?;
        let mut trailing = vec![1u64];
        for &d in dims.iter().rev() {
            let p = trailing.last().copied().unwrap_or(1) * u64::from(d);
            trailing.push(p);
        }
        let over = match int(a, "over", 1, i64::MAX)? {
            Some(v) => v as u64,
            None => dims.last().map_or(1, |&d| u64::from(d)),
        };
        if !trailing.contains(&over) {
            return Err(bad(format!(
                "scale: over={over} is not 1 or a product of trailing dims {dims:?}"
            )));
        }
        mul_fn(a)?;
        Ok(Sig {
            outs: vec![ins[0].clone()],
            weights: vec![
                WTy {
                    slot: "s",
                    shape: vec![over],
                    optional: true,
                },
                WTy {
                    slot: "b",
                    shape: vec![width],
                    optional: true,
                },
            ],
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let _ = (st, seqs);
        only(a, &["over", "mul", "fn", "by"])?;
        let [x] = ins else {
            return Err(bad("scale: want one input"));
        };
        let (shape, data) = f32s(x)?;
        let width = shape.last().copied().unwrap_or(1);
        let byv = by(a, width)?;
        let bv = match w.get(1) {
            Some(Some(b)) => Some(weight(b)?),
            _ => None,
        };
        if bv.as_ref().is_some_and(|b| b.len() != width) {
            return Err(bad(format!("scale: b wants {width} values")));
        }
        let pre = |i: usize, v: f32| match (byv, &bv) {
            (None, None) => v,
            _ => v * byv.unwrap_or(1.0) - bv.as_ref().map_or(0.0, |b| b[i % width]),
        };
        let over = match int(a, "over", 1, i64::MAX)? {
            Some(v) => v as usize,
            None => shape.last().copied().unwrap_or(1),
        };
        let (mul, f) = mul_fn(a)?;
        let out = match w.first() {
            Some(Some(s)) => {
                let sv = weight(s)?;
                if sv.len() != over {
                    return Err(bad(format!(
                        "scale: s has {} values, want {over}",
                        sv.len()
                    )));
                }
                data.iter()
                    .enumerate()
                    .map(|(i, v)| pre(i, *v) * fold(f, sv[i % over] * mul))
                    .collect()
            }
            _ => {
                let g = fold(f, mul);
                data.iter()
                    .enumerate()
                    .map(|(i, v)| pre(i, *v) * g)
                    .collect()
            }
        };
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, Scale);
