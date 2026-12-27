// SPDX-License-Identifier: Apache-2.0

//! Task V08-pixel_merge (T-B, H): brick `pixel_merge`; accept `cargo test -p konyok-bricks --test b_pixel_merge`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (a[T,E], pos ids[T,4]) → (a[T,E·r²] (avg: a[T,E]), pos ids[T,4]). Attrs: `r` 1..=8 (required);
//! `mode` unfold | concat | avg (default unfold). Eval: the rows must be a whole gh×gw grid in
//! row-major order (row n has h = n / gw, w = n % gw in streams 1 and 2), else an error. Cell
//! (cy, cx), window element (ky, kx) reads grid (cy·r+ky, cx·r+kx). unfold: ceil(gh/r)×ceil(gw/r)
//! cells, zero past the grid, column `c·r² + ky·r + kx`; concat: gh, gw divisible by r, column
//! `(ky·r + kx)·E + c`; avg: divisible, the mean. Positions `(0, cy, cx, 0)`, cells row-major.
//! Reference: deepseek41 `vision/msl.rs::v_merge` (3×3 unfold).

use crate::attr::{bad, f32s, int, kinds, need, only, row, ty, u32s, word};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct PixelMerge;

impl Plugin for PixelMerge {
    fn id(&self) -> &'static str {
        "pixel_merge"
    }
}

impl Brick for PixelMerge {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["r", "mode"])?;
        let r = need(int(a, "r", 1, 8)?, "r")? as u32;
        let mode = word(a, "mode", &["unfold", "concat", "avg"])?.unwrap_or("unfold");
        kinds("pixel_merge", ins, &[VKind::Act, VKind::Ids])?;
        let &[e] = row(&ins[0])?.as_slice() else {
            return Err(bad("pixel_merge: a must be [T, E]"));
        };
        if row(&ins[1])? != [4] {
            return Err(bad("pixel_merge: pos must be [T, 4]"));
        }
        let cols = if mode == "avg" {
            e
        } else {
            e.checked_mul(r * r)
                .ok_or_else(|| bad("pixel_merge: row size overflows"))?
        };
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[cols]), ty(VKind::Ids, &[4])],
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
        only(a, &["r", "mode"])?;
        let r = need(int(a, "r", 1, 8)?, "r")? as usize;
        let mode = word(a, "mode", &["unfold", "concat", "avg"])?.unwrap_or("unfold");
        let (xs, x) = f32s(&ins[0])?;
        let (ps, pos) = u32s(&ins[1])?;
        let &[n, e] = xs else {
            return Err(bad("pixel_merge: a must be [T, E]"));
        };
        if ps != [n, 4].as_slice() {
            return Err(bad("pixel_merge: pos must be [T, 4] with T rows of a"));
        }
        let gw = pos.as_chunks::<4>().0.iter().filter(|p| p[1] == 0).count();
        let whole = |gw: usize| {
            pos.as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .all(|(i, p)| p[1] as usize == i / gw && p[2] as usize == i % gw)
        };
        if gw == 0 || n % gw != 0 || !whole(gw) {
            return Err(bad(
                "pixel_merge: rows are not a whole grid in row-major order",
            ));
        }
        let gh = n / gw;
        let (oh, ow) = if mode == "unfold" {
            (gh.div_ceil(r), gw.div_ceil(r))
        } else if gh % r == 0 && gw % r == 0 {
            (gh / r, gw / r)
        } else {
            return Err(bad(
                "pixel_merge: concat and avg need gh and gw divisible by r",
            ));
        };
        let rr = r * r;
        let cols = if mode == "avg" { e } else { e * rr };
        let mut out = vec![0f32; oh * ow * cols];
        for cy in 0..oh {
            for cx in 0..ow {
                let cell = (cy * ow + cx) * cols;
                for ky in 0..r {
                    for kx in 0..r {
                        let (y, xx) = (cy * r + ky, cx * r + kx);
                        if y >= gh || xx >= gw {
                            continue;
                        }
                        let src = (y * gw + xx) * e;
                        for c in 0..e {
                            let dst = match mode {
                                "unfold" => c * rr + ky * r + kx,
                                "concat" => (ky * r + kx) * e + c,
                                _ => c,
                            };
                            out[cell + dst] += x[src + c];
                        }
                    }
                }
            }
        }
        if mode == "avg" {
            for v in &mut out {
                *v /= rr as f32;
            }
        }
        let pos_out: Vec<u32> = (0..oh * ow)
            .flat_map(|i| [0, (i / ow) as u32, (i % ow) as u32, 0])
            .collect();
        Ok(vec![
            HostVal::F32 {
                shape: vec![oh * ow, cols],
                data: out,
            },
            HostVal::U32 {
                shape: vec![oh * ow, 4],
                data: pos_out,
            },
        ])
    }
}

konyok_core::register!(BrickRegistry, PixelMerge);
