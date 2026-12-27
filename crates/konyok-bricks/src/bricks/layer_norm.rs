// SPDX-License-Identifier: Apache-2.0

//! Task B06-layer_norm (T-B, H): brick `layer_norm`; accept `cargo test -p konyok-bricks --test b_layer_norm`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type), in groups of `over` as `rms_norm`. Attrs: `eps` in (0, 1] (default 1e-6);
//! `over` (default the last dim). Weights: `g?[over]` (absent = ones), `b?[over]`.
//! Eval: `konyok_ops::reference::layer_norm`. Reference: konyok-ops `reference.rs::layer_norm`.

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, int, kinds, num, only, row, row_len, ty, weight};

#[derive(Debug)]
pub struct LayerNorm;

impl Plugin for LayerNorm {
    fn id(&self) -> &'static str {
        "layer_norm"
    }
}

/// `(eps, over)` of the attrs for a row of `x` values whose last dim is `last`; `over` divides `x`.
fn attrs(a: &Attrs, x: usize, last: usize) -> Result<(f64, usize)> {
    only(a, &["eps", "over"])?;
    let eps = num(a, "eps")?.unwrap_or(1e-6);
    if !(eps > 0.0 && eps <= 1.0) {
        return Err(bad(format!("layer_norm: eps {eps} must be in (0, 1]")));
    }
    let over = int(a, "over", 1, x as i64)?.map_or(last, |v| v as usize);
    if !x.is_multiple_of(over) {
        return Err(bad(format!("layer_norm: over {over} must divide {x}")));
    }
    Ok((eps, over))
}

/// The weight at input `i` (shape `[over]`), `None` when absent.
fn opt(w: &[Option<HostW<'_>>], i: usize, over: usize, k: &str) -> Result<Option<Vec<f32>>> {
    match w.get(i).and_then(Option::as_ref) {
        None => Ok(None),
        Some(v) if v.shape == [over as u64] => weight(v).map(Some),
        Some(v) => Err(bad(format!(
            "layer_norm: {k} shape {:?}, want [{over}]",
            v.shape
        ))),
    }
}

impl Brick for LayerNorm {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        kinds("layer_norm", ins, &[VKind::Act])?;
        let r = row(&ins[0])?;
        let (_, over) = attrs(
            a,
            row_len(&ins[0])? as usize,
            *r.last().unwrap_or(&1) as usize,
        )?;
        Ok(Sig {
            outs: vec![ty(VKind::Act, &r)],
            weights: vec![
                WTy {
                    slot: "g",
                    shape: vec![over as u64],
                    optional: true,
                },
                WTy {
                    slot: "b",
                    shape: vec![over as u64],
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
        let [xin] = ins else {
            return Err(bad("layer_norm: one input"));
        };
        let (shape, x) = f32s(xin)?;
        let Some((&t, rest)) = shape.split_first() else {
            return Err(bad("layer_norm: input has no T dim"));
        };
        let n: usize = rest.iter().product();
        if rest.is_empty() || n == 0 || x.len() != t * n {
            return Err(bad(format!("layer_norm: input {shape:?}")));
        }
        let (eps, over) = attrs(a, n, rest[rest.len() - 1])?;
        let g = opt(w, 0, over, "g")?.unwrap_or_else(|| vec![1.0; over]);
        let b = opt(w, 1, over, "b")?;
        let mut y = vec![0.0f32; x.len()];
        konyok_ops::reference::layer_norm(x, &g, b.as_deref(), eps as f32, &mut y)?;
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: y,
        }])
    }
}

konyok_core::register!(BrickRegistry, LayerNorm);
