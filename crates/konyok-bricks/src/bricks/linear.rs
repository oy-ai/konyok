// SPDX-License-Identifier: Apache-2.0

//! Task B02-linear (T-B, H): brick `linear`; accept `cargo test -p konyok-bricks --test b_linear`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,d1..dn] → a[T,out]; the input row is flattened, I = Π di. Attrs: `out` 1..=2^24 (required),
//! `groups` 1..=1024 (default 1; divides I and `out`). Weights: `w[out, I/groups]`, `b?[out]`.
//! Eval: group `j` maps input columns `[j·I/g, (j+1)·I/g)` to outputs `[j·out/g, (j+1)·out/g)` with
//! the rows of `w` there: `y[t,o] = Σ_i x[t, j·I/g + i] · w[o, i] (+ b[o])`; `w` decoded by
//! `attr::weight`. Reference: konyok-graph `linear.rs::Linear::forward` (oracle `konyok_ops::host::matmul`).

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, int, kinds, need, only, row_len, ty, weight};

#[derive(Debug)]
pub struct Linear;

impl Plugin for Linear {
    fn id(&self) -> &'static str {
        "linear"
    }
}

/// `(out, groups)` of the attrs; `groups` divides `out`.
fn attrs(a: &Attrs) -> Result<(usize, usize)> {
    only(a, &["out", "groups"])?;
    let out = need(int(a, "out", 1, 1 << 24)?, "out")? as usize;
    let g = int(a, "groups", 1, 1024)?.unwrap_or(1) as usize;
    if !out.is_multiple_of(g) {
        return Err(bad(format!("linear: groups {g} must divide out {out}")));
    }
    Ok((out, g))
}

impl Brick for Linear {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        kinds("linear", ins, &[VKind::Act])?;
        let (out, g) = attrs(a)?;
        let i = row_len(&ins[0])? as usize;
        if !i.is_multiple_of(g) {
            return Err(bad(format!("linear: groups {g} must divide in {i}")));
        }
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[out as u32])],
            weights: vec![
                WTy {
                    slot: "w",
                    shape: vec![out as u64, (i / g) as u64],
                    optional: false,
                },
                WTy {
                    slot: "b",
                    shape: vec![out as u64],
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
        let (out, g) = attrs(a)?;
        let [xin] = ins else {
            return Err(bad("linear: one input"));
        };
        let (shape, x) = f32s(xin)?;
        let Some((&t, rest)) = shape.split_first() else {
            return Err(bad("linear: input has no T dim"));
        };
        let i: usize = rest.iter().product();
        if rest.is_empty() || i == 0 || !i.is_multiple_of(g) || x.len() != t * i {
            return Err(bad(format!(
                "linear: input {shape:?} does not fit groups {g}"
            )));
        }
        let (ig, og) = (i / g, out / g);
        let wv = w
            .first()
            .and_then(Option::as_ref)
            .ok_or_else(|| bad("linear: weight `w` missing"))?;
        if wv.shape != [out as u64, ig as u64] {
            return Err(bad(format!(
                "linear: w shape {:?}, want [{out}, {ig}]",
                wv.shape
            )));
        }
        let wd = weight(wv)?;
        let bd = match w.get(1).and_then(Option::as_ref) {
            Some(b) if b.shape == [out as u64] => Some(weight(b)?),
            Some(b) => return Err(bad(format!("linear: b shape {:?}, want [{out}]", b.shape))),
            None => None,
        };
        let mut y = vec![0.0f32; t * out];
        for j in 0..g {
            let mut xs = Vec::with_capacity(t * ig);
            for r in 0..t {
                xs.extend_from_slice(&x[r * i + j * ig..r * i + (j + 1) * ig]);
            }
            let mut wt = vec![0.0f32; ig * og];
            for c in 0..ig {
                for r in 0..og {
                    wt[c * og + r] = wd[(j * og + r) * ig + c];
                }
            }
            let yj = konyok_ops::host::matmul(&xs, t, ig, &wt, og)?;
            for r in 0..t {
                y[r * out + j * og..r * out + (j + 1) * og]
                    .copy_from_slice(&yj[r * og..(r + 1) * og]);
            }
        }
        if let Some(b) = bd {
            for (k, v) in y.iter_mut().enumerate() {
                *v += b[k % out];
            }
        }
        Ok(vec![HostVal::F32 {
            shape: vec![t, out],
            data: y,
        }])
    }
}

konyok_core::register!(BrickRegistry, Linear);
