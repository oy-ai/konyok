// SPDX-License-Identifier: Apache-2.0

//! Task V07-patch_embed (T-B, H): brick `patch_embed`; accept `cargo test -p konyok-bricks --test b_patch_embed`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! pix[T,T,3] (an image [H,W,3]; a vision graph's input `image`) → (a[T,dim], pos ids[T,4]). Attrs: `patch` p 1..=64, `dim`
//! 1..=2^16 (required); `pos` none | learned_xy (default none); `grid` 1..=65536 (required with
//! learned_xy, refused without). Weights: `w[dim, 3·p·p]`, `b?[dim]`; learned_xy adds
//! `pos_x[grid,dim]`, `pos_y[grid,dim]`. Eval: H and W multiples of p (else an error); patch
//! (py, px) is row `py·(W/p) + px`; its column `c·p² + ky·p + kx` = `pix[py·p+ky, px·p+kx, c]`;
//! row = `w · column (+ b) (+ pos_x[px] + pos_y[py])` (px or py ≥ grid is an error); positions
//! `(0, py, px, 0)`. Reference: deepseek41 `vision/msl.rs::{v_im2col, v_gemm}`.
//! Attr `w_layout` flat | conv (default flat; N07 re-spec): conv declares `w[dim, 3, p, p]`, the
//! GGUF layout of `v.patch_embd.weight` (ne `[p, p, 3, E]`, ds:vision/metal.rs:114), so it binds
//! without a reshape adapter. Same bytes and the same column order `c·p² + ky·p + kx` (each row
//! of 3·p² values is read as is, ds:vision/metal.rs:134–143, msl.rs:37–40); eval is unchanged.
//! 3v NV1: `pos: learned_grid` (needs `grid` = G, the side): weight `pos_g[G·G, dim]` (row `y·G + x`),
//! resized to the patch grid gh × gw bilinearly with aligned corners (ggml `upscale`, clip.cpp
//! `resize_position_embeddings`; as is when gh = gw = G) and added like learned_xy (qwen3vl). Attrs
//! `scale` (default 1), `shift` (default 0): the column value is `pix · scale + shift` (gemma4v
//! `2·x − 1`).

use crate::attr::{bad, f32s, int, kinds, need, num, only, ty, weight, word};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct PatchEmbed;

/// The validated attrs: patch size, output dim, learned grid (`None` = no position tables).
struct Cfg {
    p: usize,
    dim: usize,
    grid: Option<usize>,
    conv: bool,
    /// `pos: learned_grid`: one `pos_g[G·G, dim]` table instead of `pos_x`, `pos_y`.
    lg: bool,
    scale: f32,
    shift: f32,
}

fn cfg(a: &Attrs) -> Result<Cfg> {
    only(
        a,
        &["patch", "dim", "pos", "grid", "w_layout", "scale", "shift"],
    )?;
    let conv = word(a, "w_layout", &["flat", "conv"])? == Some("conv");
    let p = need(int(a, "patch", 1, 64)?, "patch")? as usize;
    let dim = need(int(a, "dim", 1, 1 << 16)?, "dim")? as usize;
    let pos = word(a, "pos", &["none", "learned_xy", "learned_grid"])?;
    let (learned, lg) = (
        pos.is_some_and(|w| w != "none"),
        pos == Some("learned_grid"),
    );
    let grid = int(a, "grid", 1, 65536)?.map(|g| g as usize);
    let scale = num(a, "scale")?.unwrap_or(1.0) as f32;
    let shift = num(a, "shift")?.unwrap_or(0.0) as f32;
    match (learned, grid.is_some()) {
        (true, false) => Err(bad("patch_embed: pos=learned_xy / learned_grid needs grid")),
        (false, true) => Err(bad("patch_embed: grid needs pos=learned_xy / learned_grid")),
        _ => Ok(Cfg {
            p,
            dim,
            grid,
            conv,
            lg,
            scale,
            shift,
        }),
    }
}

/// B1 (ggml `upscale` bilinear, aligned corners) on one axis: patch `i` of `n` from a table side
/// `g` → (i0, i1, frac); `n == g` samples row `i` exactly.
fn axis(n: usize, g: usize, i: usize) -> (usize, usize, f32) {
    let sf = if n > 1 && g > 1 {
        (n - 1) as f32 / (g - 1) as f32
    } else {
        n as f32 / g as f32
    };
    let f = i as f32 / sf;
    let i0 = (f.floor() as usize).min(g - 1);
    (i0, (i0 + 1).min(g - 1), (f - i0 as f32).clamp(0.0, 1.0))
}

impl Plugin for PatchEmbed {
    fn id(&self) -> &'static str {
        "patch_embed"
    }
}

impl Brick for PatchEmbed {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let c = cfg(a)?;
        kinds("patch_embed", ins, &[VKind::Pix])?;
        if ins[0].dims.as_slice() != [Dim::T, Dim::T, Dim::C(3)] {
            return Err(bad(format!(
                "patch_embed: pix {:?}, want [T,T,3]",
                ins[0].dims
            )));
        }
        let (d, k) = (c.dim as u64, 3 * (c.p * c.p) as u64);
        let w = if c.conv {
            vec![d, 3, c.p as u64, c.p as u64]
        } else {
            vec![d, k]
        };
        let mut weights = vec![
            WTy {
                slot: "w",
                shape: w,
                optional: false,
            },
            WTy {
                slot: "b",
                shape: vec![d],
                optional: true,
            },
        ];
        if let (Some(g), true) = (c.grid, c.lg) {
            weights.push(WTy {
                slot: "pos_g",
                shape: vec![(g * g) as u64, d],
                optional: false,
            });
        } else if let Some(g) = c.grid {
            for slot in ["pos_x", "pos_y"] {
                weights.push(WTy {
                    slot,
                    shape: vec![g as u64, d],
                    optional: false,
                });
            }
        }
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[c.dim as u32]), ty(VKind::Ids, &[4])],
            weights,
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
        let c = cfg(a)?;
        let (p, d) = (c.p, c.dim);
        let (shape, pix) = f32s(&ins[0])?;
        let &[h, wd, 3] = shape else {
            return Err(bad("patch_embed: pix must be [H,W,3]"));
        };
        let kk = 3 * p * p;
        let wv = weight(&need(w.first().copied().flatten(), "w")?)?;
        let bv = w
            .get(1)
            .copied()
            .flatten()
            .map(|x| weight(&x))
            .transpose()?;
        let table = match (c.grid, c.lg) {
            (Some(g), true) => Some((g, weight(&need(w.get(2).copied().flatten(), "pos_g")?)?)),
            _ => None,
        };
        let tables = match c.grid {
            Some(_) if c.lg => None,
            None => None,
            Some(g) => {
                let x = weight(&need(w.get(2).copied().flatten(), "pos_x")?)?;
                let y = weight(&need(w.get(3).copied().flatten(), "pos_y")?)?;
                Some((g, x, y))
            }
        };
        let fits = wv.len() == d * kk
            && bv.as_ref().is_none_or(|b| b.len() == d)
            && tables
                .as_ref()
                .is_none_or(|(g, x, y)| x.len() == g * d && y.len() == g * d)
            && table.as_ref().is_none_or(|(g, t)| t.len() == g * g * d);
        if !fits || pix.len() != h * wd * 3 || h % p != 0 || wd % p != 0 {
            return Err(bad(
                "patch_embed: H, W must be multiples of patch; weight shapes",
            ));
        }
        let (gh, gw) = (h / p, wd / p);
        if tables.as_ref().is_some_and(|(g, ..)| gh.max(gw) > *g) {
            return Err(bad("patch_embed: patch position beyond the learned grid"));
        }
        let (mut out, mut pos) = (
            Vec::with_capacity(gh * gw * d),
            Vec::with_capacity(gh * gw * 4),
        );
        for py in 0..gh {
            for px in 0..gw {
                let col: Vec<f32> = (0..kk)
                    .map(|i| {
                        pix[((py * p + (i % (p * p)) / p) * wd + px * p + i % p) * 3 + i / (p * p)]
                    })
                    .map(|v| {
                        if c.scale != 1.0 || c.shift != 0.0 {
                            v * c.scale + c.shift
                        } else {
                            v
                        }
                    })
                    .collect();
                let at = table
                    .as_ref()
                    .map(|&(g, _)| (axis(gh, g, py), axis(gw, g, px)));
                for o in 0..d {
                    let mut v: f32 = wv[o * kk..(o + 1) * kk]
                        .iter()
                        .zip(&col)
                        .map(|(a, b)| a * b)
                        .sum();
                    if let Some(b) = &bv {
                        v += b[o];
                    }
                    if let Some((_, x, y)) = &tables {
                        v += x[px * d + o] + y[py * d + o];
                    }
                    if let (Some((g, t)), Some(((y0, y1, dy), (x0, x1, dx)))) = (&table, at) {
                        let tv = |y: usize, x: usize| t[(y * g + x) * d + o];
                        v += tv(y0, x0) * (1.0 - dx) * (1.0 - dy)
                            + tv(y0, x1) * dx * (1.0 - dy)
                            + tv(y1, x0) * (1.0 - dx) * dy
                            + tv(y1, x1) * dx * dy;
                    }
                    out.push(v);
                }
                pos.extend([0, py as u32, px as u32, 0]);
            }
        }
        Ok(vec![
            HostVal::F32 {
                shape: vec![gh * gw, d],
                data: out,
            },
            HostVal::U32 {
                shape: vec![gh * gw, 4],
                data: pos,
            },
        ])
    }
}

konyok_core::register!(BrickRegistry, PatchEmbed);
