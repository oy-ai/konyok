// SPDX-License-Identifier: Apache-2.0

//! Task B08-lerp (T-B, H): brick `lerp`; accept `cargo test -p konyok-bricks --test b_lerp`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (x, f) → a, both of one type. Attrs: `t` a number (optional); `mul` a number and `fn` one of
//! `id|abs|sq` (both optional, as on `scale`). Weights: `s?[W]` (W = last dim).
//! Eval: `x + (f − x) · α`, α = `fn(s · mul)` along the last dim, or `t` without `s`; `mul`/`fn`
//! without `s` and neither `s` nor `t` are errors.
//! Reference: the inner step of konyok-ops `tensor.rs::ngpt_residual`.

use crate::attr::{bad, f32s, num, only, row, weight, word};
use crate::attr::prelude::*;

const FNS: &[&str] = &["id", "abs", "sq"];

#[derive(Debug)]
pub struct Lerp;

impl Plugin for Lerp {
    fn id(&self) -> &'static str {
        "lerp"
    }
}

impl Brick for Lerp {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["t", "mul", "fn"])?;
        num(a, "t")?;
        num(a, "mul")?;
        word(a, "fn", FNS)?;
        match ins {
            [x, y] if x == y && x.kind == VKind::Act => {
                let w = u64::from(
                    row(x)?
                        .last()
                        .copied()
                        .ok_or_else(|| bad("lerp: no row dim"))?,
                );
                Ok(Sig {
                    outs: vec![x.clone()],
                    weights: vec![WTy {
                        slot: "s",
                        shape: vec![w],
                        optional: true,
                    }],
                    state: None,
                })
            }
            _ => Err(bad("lerp: want two activations of one type")),
        }
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        _: Option<&mut HostState>,
        _: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        only(a, &["t", "mul", "fn"])?;
        let t = num(a, "t")?;
        let mul = num(a, "mul")?;
        let fun = word(a, "fn", FNS)?;
        let [x, f] = ins else {
            return Err(bad("lerp: want two inputs"));
        };
        let ((shape, xs), (_, fs)) = (f32s(x)?, f32s(f)?);
        let n = shape
            .last()
            .copied()
            .ok_or_else(|| bad("lerp: scalar input"))?;
        let alpha: Vec<f32> = match (w.first().copied().flatten(), t) {
            (Some(s), _) => {
                let sv = weight(&s)?;
                if sv.len() != n {
                    return Err(bad(format!(
                        "lerp: `s` has {} values, rows have {n}",
                        sv.len()
                    )));
                }
                let g: fn(f32) -> f32 = match fun {
                    Some("abs") => f32::abs,
                    Some("sq") => |v| v * v,
                    _ => |v| v,
                };
                let k = mul.unwrap_or(1.0) as f32;
                sv.into_iter().map(|v| g(v * k)).collect()
            }
            (None, _) if mul.is_some() || fun.is_some() => {
                return Err(bad("lerp: `mul` / `fn` need weight `s`"));
            }
            (None, Some(t)) => vec![t as f32; n],
            (None, None) => return Err(bad("lerp: neither weight `s` nor attr `t`")),
        };
        let data = xs
            .iter()
            .zip(fs)
            .enumerate()
            .map(|(i, (&x, &f))| x + (f - x) * alpha[i % n])
            .collect();
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data,
        }])
    }
}

konyok_core::register!(BrickRegistry, Lerp);
