// SPDX-License-Identifier: Apache-2.0

//! Task B06-l2_norm (T-B, H): brick `l2_norm`; accept `cargo test -p konyok-bricks --test b_l2_norm`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type), in groups of `over` as `rms_norm`. Attrs: `eps` in (0, 1] (default 1e-6);
//! `over` (default the last dim). No weights. Eval: `konyok_ops::reference::l2_norm_rows`.
//! `mode`: `clamp` (default, that reference) or `add`: `x / sqrt(Σx² + eps)` (nGPT, dory `l2_norm_block`).

use crate::attr::{bad, f32s, int, kinds, num, only, row, row_len, word};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct L2Norm;

impl Plugin for L2Norm {
    fn id(&self) -> &'static str {
        "l2_norm"
    }
}

/// `(over, eps, add)` for rows of `x` values whose last dim is `last`; refuses what `infer` refuses.
fn params(a: &Attrs, x: usize, last: usize) -> Result<(usize, f32, bool)> {
    only(a, &["eps", "over", "mode"])?;
    let add = word(a, "mode", &["clamp", "add"])? == Some("add");
    let eps = num(a, "eps")?.unwrap_or(1e-6);
    if !(eps > 0.0 && eps <= 1.0) {
        return Err(bad(format!("attr `eps` = {eps}: want a number in (0, 1]")));
    }
    let over = int(a, "over", 1, i64::from(u32::MAX))?.map_or(last, |v| v as usize);
    if over > x || !x.is_multiple_of(over) {
        return Err(bad(format!("attr `over` = {over}: want a divisor of {x}")));
    }
    Ok((over, eps as f32, add))
}

impl Brick for L2Norm {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        kinds("l2_norm", ins, &[VKind::Act])?;
        let last = row(&ins[0])?.last().map_or(1, |&d| d as usize);
        params(a, row_len(&ins[0])? as usize, last)?;
        Ok(Sig {
            outs: vec![ins[0].clone()],
            weights: vec![],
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
        let _ = (w, st, seqs);
        let [x] = ins else {
            return Err(bad("l2_norm: want one input"));
        };
        let (shape, data) = f32s(x)?;
        let width: usize = shape.iter().skip(1).product();
        let (over, eps, add) = params(a, width, shape.last().copied().unwrap_or(1))?;
        let mut out = data.to_vec();
        if add {
            for g in out.chunks_exact_mut(over) {
                let ss: f64 = g.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let r = 1.0 / (ss + f64::from(eps)).sqrt();
                for v in g.iter_mut() {
                    *v = (f64::from(*v) * r) as f32;
                }
            }
        } else {
            konyok_ops::reference::l2_norm_rows(&mut out, over, eps)?;
        }
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, L2Norm);
