// SPDX-License-Identifier: Apache-2.0

//! Task 5E02 (T-B, H, konyok-m5m6 D3): brick `adapt` (B21), the composer's width and lane
//! adapters; accept `cargo test -p konyok-bricks --test b_adapt`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! One input `a[T,W]` or `a[T,L,W]`. Attrs: `kind` pad | slice | lanes (required), `to` (required).
//! `to` is at most 2^20 (V3 dims). No weights, no state.
//! * `pad`: `to ≥ W` → `a[T,(L,)to]`, the row then zeros.
//! * `slice`: `1 ≤ to ≤ W` → `a[T,(L,)to]`, the first `to` values of each row.
//! * `lanes`: expand `a[T,W]` with `2 ≤ to ≤ 16` → `a[T,to,W]` (each lane a copy of the row);
//!   collapse `a[T,L,W]` with `to = 1` → `a[T,W]`, the mean in lane order
//!   `((x0 + x1) + x2 + …) · (1/L)` (the order of `ds_hc_mean`, `deepseek41/src/metal/dspark.rs:76–88
//!   @4c`). Anything else is refused.

use crate::attr::{bad, f32s, int, kinds, need, only, row, ty, word};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct Adapt;

impl Plugin for Adapt {
    fn id(&self) -> &'static str {
        "adapt"
    }
}

/// The kind, `to`, and the input and output rows (`[W]` or `[L, W]`).
fn plan(a: &Attrs, x: &VTy) -> Result<(&'static str, usize, Vec<u32>, Vec<u32>)> {
    only(a, &["kind", "to"])?;
    let kind = need(word(a, "kind", &["pad", "slice", "lanes"])?, "kind")?;
    let to = need(int(a, "to", 1, 1 << 20)?, "to")? as u32;
    let r = row(x)?;
    let out = match (kind, r.as_slice()) {
        ("pad", [.., w]) if r.len() <= 2 && to >= *w => [&r[..r.len() - 1], &[to]].concat(),
        ("slice", [.., w]) if r.len() <= 2 && to <= *w => [&r[..r.len() - 1], &[to]].concat(),
        ("lanes", [w]) if (2..=16).contains(&to) => vec![to, *w],
        ("lanes", [_, w]) if to == 1 => vec![*w],
        _ => return Err(bad(format!("adapt {kind} to {to}: not from row {r:?}"))),
    };
    Ok((kind, to as usize, r, out))
}

impl Brick for Adapt {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        kinds("adapt", ins, &[VKind::Act])?;
        let (_, _, _, out) = plan(a, &ins[0])?;
        Ok(Sig {
            outs: vec![ty(VKind::Act, &out)],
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
            return Err(bad("adapt: want one input"));
        };
        let (shape, data) = f32s(x)?;
        let (&t, rest) = shape
            .split_first()
            .ok_or_else(|| bad("adapt: empty shape"))?;
        let dims: Vec<u32> = rest
            .iter()
            .map(|&d| u32::try_from(d).map_err(|_| bad("adapt: dim too large")))
            .collect::<Result<_>>()?;
        let (kind, to, r, out) = plan(a, &ty(VKind::Act, &dims))?;
        let w = *r.last().ok_or_else(|| bad("adapt: no row"))? as usize;
        let n_in: usize = r.iter().map(|&d| d as usize).product();
        if data.len() != t * n_in {
            return Err(bad(format!(
                "adapt: {} values for shape {shape:?}",
                data.len()
            )));
        }
        let mut v = Vec::with_capacity(t * out.iter().map(|&d| d as usize).product::<usize>());
        match kind {
            "pad" => {
                for row in data.chunks(w) {
                    v.extend_from_slice(row);
                    v.resize(v.len() + (to - w), 0.0);
                }
            }
            "slice" => {
                for row in data.chunks(w) {
                    v.extend_from_slice(&row[..to]);
                }
            }
            _ if r.len() == 1 => {
                for row in data.chunks(w) {
                    for _ in 0..to {
                        v.extend_from_slice(row);
                    }
                }
            }
            _ => {
                let l = r[0] as usize;
                let inv = 1.0 / l as f32;
                for tok in data.chunks(l * w) {
                    for c in 0..w {
                        let mut s = tok[c];
                        for k in 1..l {
                            s += tok[k * w + c];
                        }
                        v.push(s * inv);
                    }
                }
            }
        }
        let mut shape = vec![t];
        shape.extend(out.iter().map(|&d| d as usize));
        Ok(vec![HostVal::F32 { shape, data: v }])
    }
}

konyok_core::register!(BrickRegistry, Adapt);
