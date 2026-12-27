// SPDX-License-Identifier: Apache-2.0

//! Task B09-view (T-B, H): brick `view`; accept `cargo test -p konyok-bricks --test b_view`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,X] → a[T,heads,width]. Attrs: `heads` (required, divides X); `stride` (default X/heads;
//! `heads·stride == X`); `off` (default 0); `width` ≥ 1 (default `stride − off`); `off + width ≤
//! stride`. Eval: head `h` of row `t` = `x[t, h·stride + off ..][..width]`.
//! `flat` bool (default false; opset-1 amendment, N07 re-spec): true takes a[T,…] with the dims
//! after T flattened to X, so a per-head slice of a[T,H,D] is `heads: H, stride: D, off, width`
//! (MLA: the latent part of an `attend` output over `[latent | k_rope]` rows, hy:model.rs:316–319
//! at 4c1df10); false keeps a[T,X] only.
//! Reference: konyok-attn `rope.rs::HeadLayout`.

use crate::attr::{bad, f32s, flag, int, kinds, need, only, row, ty};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct View;

impl Plugin for View {
    fn id(&self) -> &'static str {
        "view"
    }
}

/// `[heads, stride, off, width]` for rows of `x` values (checked by both `infer` and `eval`).
fn layout(a: &Attrs, x: i64) -> Result<[i64; 4]> {
    only(a, &["heads", "stride", "off", "width", "flat"])?;
    let heads = need(int(a, "heads", 1, x)?, "heads")?;
    if x % heads != 0 {
        return Err(bad(format!("view: heads = {heads} must divide {x}")));
    }
    let stride = int(a, "stride", 1, x / heads)?.unwrap_or(x / heads);
    if heads * stride != x {
        return Err(bad(format!(
            "view: heads·stride = {} ≠ {x}",
            heads * stride
        )));
    }
    let off = int(a, "off", 0, stride - 1)?.unwrap_or(0);
    let width = int(a, "width", 1, stride - off)?.unwrap_or(stride - off);
    Ok([heads, stride, off, width])
}

impl Brick for View {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        kinds("view", ins, &[VKind::Act])?;
        let x = match (row(&ins[0])?.as_slice(), flag(a, "flat")?.unwrap_or(false)) {
            ([x], _) => i64::from(*x),
            (r, true) => r
                .iter()
                .try_fold(1i64, |p, &d| p.checked_mul(i64::from(d)))
                .ok_or_else(|| bad("view: input too large"))?,
            _ => return Err(bad("view: input want a[T,X] (or `flat: true`)")),
        };
        let [heads, _, _, width] = layout(a, x)?;
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[heads as u32, width as u32])],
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
        let [v] = ins else {
            return Err(bad("view: one input"));
        };
        let (shape, data) = f32s(v)?;
        let (t, x) = match (shape, flag(a, "flat")?.unwrap_or(false)) {
            (&[t, x], _) => (t, x),
            ([t, r @ ..], true) if !r.is_empty() => (*t, r.iter().product()),
            _ => return Err(bad("view: input want a[T,X] (or `flat: true`)")),
        };
        let [heads, stride, off, width] = layout(a, x as i64)?;
        let (heads, stride, off, width) = (
            heads as usize,
            stride as usize,
            off as usize,
            width as usize,
        );
        let mut out = Vec::with_capacity(t * heads * width);
        for r in data.chunks_exact(x) {
            for h in 0..heads {
                let s = h * stride + off;
                out.extend_from_slice(&r[s..s + width]);
            }
        }
        Ok(vec![HostVal::F32 {
            shape: vec![t, heads, width],
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, View);
