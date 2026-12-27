// SPDX-License-Identifier: Apache-2.0

//! Task B06-rms_norm (T-B, H): brick `rms_norm`; accept `cargo test -p konyok-bricks --test b_rms_norm`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type). The row (all dims after T, X values) is normed in groups of `over`
//! consecutive values. Attrs: `eps` in (0, 1] (default 1e-6); `over` 1..=X dividing X (default the
//! last dim). Weights: `g?[over]` (absent = ones). Eval: `konyok_ops::reference::rms_norm` with `eps` as
//! f32. Reference: konyok-ops `{tensor,cube,reference}.rs::rms_norm`.

use crate::attr;
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct RmsNorm;

impl Plugin for RmsNorm {
    fn id(&self) -> &'static str {
        "rms_norm"
    }
}

/// `(eps, over)` for a row of `width` values whose last dim is `last`.
fn params(a: &Attrs, width: u64, last: u64) -> Result<(f32, usize)> {
    let eps = attr::num(a, "eps")?.unwrap_or(1e-6);
    if !(eps > 0.0 && eps <= 1.0) {
        return Err(attr::bad(format!(
            "attr `eps` = {eps}: want a number in (0, 1]"
        )));
    }
    let over = attr::int(a, "over", 1, i64::try_from(width).unwrap_or(i64::MAX))?
        .map_or(last, |v| v as u64);
    if over == 0 || !width.is_multiple_of(over) {
        return Err(attr::bad(format!(
            "attr `over` = {over}: want a divisor of {width}"
        )));
    }
    Ok((eps as f32, over as usize))
}

impl Brick for RmsNorm {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        attr::only(a, &["eps", "over"])?;
        attr::kinds("rms_norm", ins, &[VKind::Act])?;
        let x = &ins[0];
        let last = attr::row(x)?.last().map_or(0, |&c| u64::from(c));
        let (_, over) = params(a, attr::row_len(x)?, last)?;
        Ok(Sig {
            outs: vec![x.clone()],
            weights: vec![WTy {
                slot: "g",
                shape: vec![over as u64],
                optional: true,
            }],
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
        attr::only(a, &["eps", "over"])?;
        let (shape, data) = attr::f32s(&ins[0])?;
        let row = shape.get(1..).unwrap_or(&[]);
        let width = row.iter().map(|&d| d as u64).product();
        let last = row.last().map_or(0, |&d| d as u64);
        let (eps, over) = params(a, width, last)?;
        let g = match w.first() {
            Some(Some(g)) => attr::weight(g)?,
            _ => vec![1.0; over],
        };
        let mut out = vec![0.0; data.len()];
        konyok_ops::reference::rms_norm(data, &g, eps, &mut out)?;
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, RmsNorm);
