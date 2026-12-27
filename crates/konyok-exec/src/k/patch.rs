// SPDX-License-Identifier: Apache-2.0

//! Task V12-04 (H, 3v): `k_patch_embed` and `k_pixel_merge` (konyok-m3v.md §5.1; contract NV4).
//!
//! `k_patch_embed`: `A3 [H,W,3]` → reshape `[gh,p,gw,p,3]` → permute `[gh,gw,3,p,p]` → `[N, 3p²]` →
//! `·scale + shift` → `Linear::forward` (weight by `Loader::linear_flat`, bias) → `+ pos_x[px] + pos_y[py]`
//! (device `select`) or the host-resized grid (B1); pos `(0, py, px, 0)`. `k_pixel_merge`: `[gh,gw,E]` reshape
//! and permute per mode (unfold pads with zeros; avg = mean over the window); pos of the merged grid.
//! Replace the `not_yet` bodies so that `cargo test -p konyok-exec --test k_patch` passes; the reference is
//! `Brick::eval` of `patch_embed` / `pixel_merge`.

use crate::eager::prelude::*;
use crate::eager::cx::memo_key;
use konyok_graph::Linear;
use std::sync::Arc;

eager_kernels! {
    K_PATCH_EMBED = "k_patch_embed", single("patch_embed", 1), 0, false, None;
    K_PIXEL_MERGE = "k_pixel_merge", single("pixel_merge", 2), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

/// The learned position tables of `patch_embed`, on the host.
enum PosTab {
    None,
    /// `pos_x[g, d]`, `pos_y[g, d]`.
    Xy(usize, Vec<f32>, Vec<f32>),
    /// `pos_g[g·g, d]`, resized to the patch grid (B1).
    Grid(usize, Vec<f32>),
}

struct Embed {
    lin: Arc<Linear>,
    bias: Option<Vec<f32>>,
    pos: PosTab,
    p: usize,
    d: usize,
    scale: f32,
    shift: f32,
}

/// `pixel_merge`: `r`, mode (0 unfold, 1 concat, 2 avg).
struct Merge {
    r: usize,
    mode: u8,
}

/// An optional attr: `None` when absent.
fn opt_float(a: &Attrs, k: &str) -> Result<Option<f64>> {
    Ok(match a.get(k) {
        None => None,
        Some(AttrVal::Val(Val::Int(_) | Val::Float(_))) => Some(float(a, k)?),
        Some(v) => return Err(Error::Format(format!("attr `{k}` = {v:?}: want a number"))),
    })
}

fn opt_text<'a>(a: &'a Attrs, k: &str) -> Result<Option<&'a str>> {
    Ok(if a.get(k).is_some() {
        Some(text(a, k)?)
    } else {
        None
    })
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let n = node(ld.g, m.root)?;
    let a = &n.attrs;
    if k.id == "k_pixel_merge" {
        let r = int(a, "r")? as usize;
        let mode = match opt_text(a, "mode")?.unwrap_or("unfold") {
            "unfold" => 0,
            "concat" => 1,
            "avg" => 2,
            o => return Err(Error::Format(format!("k_pixel_merge: mode {o}"))),
        };
        return Ok(Prep(Box::new(Merge { r, mode })));
    }
    let (p, d) = (int(a, "patch")? as usize, int(a, "dim")? as usize);
    let pos = opt_text(a, "pos")?.unwrap_or("none");
    let scale = opt_float(a, "scale")?.unwrap_or(1.0) as f32;
    let shift = opt_float(a, "shift")?.unwrap_or(0.0) as f32;
    let ldr = loader(ld)?;
    let wi = weight(n, "w")?.ok_or_else(|| Error::Internal("k_patch_embed: `w` unbound".into()))?;
    let lin = ldr.linear_flat(wi, d, 3 * p * p)?;
    let bias = match weight(n, "b")? {
        Some(bi) => Some(ldr.dense(bi, d)?),
        None => None,
    };
    let need = |slot: &str| -> Result<u32> {
        weight(n, slot)?.ok_or_else(|| Error::Internal(format!("k_patch_embed: `{slot}` unbound")))
    };
    let pos = match pos {
        "none" => PosTab::None,
        "learned_xy" => {
            let g = int(a, "grid")? as usize;
            let (xi, yi) = (need("pos_x")?, need("pos_y")?);
            PosTab::Xy(g, ldr.dense(xi, g * d)?, ldr.dense(yi, g * d)?)
        }
        "learned_grid" => {
            let g = int(a, "grid")? as usize;
            let ti = need("pos_g")?;
            PosTab::Grid(g, ldr.dense(ti, g * g * d)?)
        }
        o => return Err(Error::Format(format!("k_patch_embed: pos {o}"))),
    };
    Ok(Prep(Box::new(Embed {
        lin,
        bias,
        pos,
        p,
        d,
        scale,
        shift,
    })))
}

/// B1 (ggml `upscale` bilinear, aligned corners) on one axis, as the brick.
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

/// The host part added after the matmul: bias + position terms, `[gh·gw, d]` (`None` = nothing).
fn extra(e: &Embed, gh: usize, gw: usize) -> Result<Option<Vec<f32>>> {
    if e.bias.is_none() && matches!(e.pos, PosTab::None) {
        return Ok(None);
    }
    let d = e.d;
    let mut out = vec![0f32; gh * gw * d];
    for py in 0..gh {
        for px in 0..gw {
            let row = &mut out[(py * gw + px) * d..][..d];
            if let Some(b) = &e.bias {
                row.copy_from_slice(b);
            }
            match &e.pos {
                PosTab::None => {}
                PosTab::Xy(g, x, y) => {
                    if gh.max(gw) > *g {
                        return Err(Error::Format(
                            "k_patch_embed: patch position beyond the learned grid".into(),
                        ));
                    }
                    for (o, v) in row.iter_mut().enumerate() {
                        *v += x[px * d + o] + y[py * d + o];
                    }
                }
                PosTab::Grid(g, t) => {
                    let ((y0, y1, dy), (x0, x1, dx)) = (axis(gh, *g, py), axis(gw, *g, px));
                    let tv = |y: usize, x: usize, o: usize| t[(y * g + x) * d + o];
                    for (o, v) in row.iter_mut().enumerate() {
                        *v += tv(y0, x0, o) * (1.0 - dx) * (1.0 - dy)
                            + tv(y0, x1, o) * dx * (1.0 - dy)
                            + tv(y1, x0, o) * (1.0 - dx) * dy
                            + tv(y1, x1, o) * dx * dy;
                    }
                }
            }
        }
    }
    Ok(Some(out))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    if k.id == "k_pixel_merge" {
        let mg =
            p.0.downcast_ref::<Merge>()
                .ok_or_else(|| Error::Internal("k_pixel_merge: foreign prep".into()))?;
        return merge(mg, m, cx);
    }
    let e =
        p.0.downcast_ref::<Embed>()
            .ok_or_else(|| Error::Internal("k_patch_embed: foreign prep".into()))?;
    let n = node(cx.g, m.root)?;
    let mut px = parts(cx)?;
    let Dyn::A3(img) = px.input(n, 0)? else {
        return Err(Error::Internal(
            "k_patch_embed: the image is not [H, W, 3]".into(),
        ));
    };
    let img = img.clone();
    let [h, w, c] = img.dims();
    let pp = e.p;
    if c != 3 || h % pp != 0 || w % pp != 0 {
        return Err(Error::Format(format!(
            "k_patch_embed: image [{h}, {w}, {c}], patch {pp}"
        )));
    }
    let (gh, gw) = (h / pp, w / pp);
    let mut cols: Tensor<2> = img
        .reshape([gh, pp, gw, pp, 3])
        .permute([0, 2, 4, 1, 3])
        .reshape([gh * gw, 3 * pp * pp]);
    if e.scale != 1.0 || e.shift != 0.0 {
        cols = cols.mul_scalar(e.scale).add_scalar(e.shift);
    }
    let key = memo_key(n.ins[0]);
    let ad = px.adapters_for(gh * gw).to_vec();
    let mut y = e.lin.forward(cols, &ad, px.pass.memo, key)?;
    if let Some(x) = extra(e, gh, gw)? {
        let dev = y.device();
        y = y + Tensor::from_data(TensorData::new(x, [gh * gw, e.d]), &dev);
    }
    let pos: Vec<u32> = (0..gh * gw)
        .flat_map(|i| [0, (i / gw) as u32, (i % gw) as u32, 0])
        .collect();
    px.output(n, 0, Dyn::A2(y))?;
    px.output(n, 1, Dyn::Ids(pos))?;
    Ok(Ran::Done)
}

/// `k_pixel_merge`: the grid from the positions (as the brick), device reshape / permute per mode.
fn merge(mg: &Merge, m: &Match, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let n = node(cx.g, m.root)?;
    let mut px = parts(cx)?;
    let x = px.input(n, 0)?.a2()?;
    let pos = px.input(n, 1)?.ids()?.to_vec();
    let [rows, e] = x.dims();
    let (r, rr) = (mg.r, mg.r * mg.r);
    if pos.len() != rows * 4 {
        return Err(Error::Format("k_pixel_merge: pos must be [T, 4]".into()));
    }
    let q = pos.as_chunks::<4>().0;
    let gw = q.iter().filter(|p| p[1] == 0).count();
    let whole = gw > 0
        && rows % gw == 0
        && q.iter()
            .enumerate()
            .all(|(i, p)| p[1] as usize == i / gw && p[2] as usize == i % gw);
    if !whole {
        return Err(Error::Format(
            "k_pixel_merge: rows are not a whole grid in row-major order".into(),
        ));
    }
    let gh = rows / gw;
    let (oh, ow) = if mg.mode == 0 {
        (gh.div_ceil(r), gw.div_ceil(r))
    } else if gh % r == 0 && gw % r == 0 {
        (gh / r, gw / r)
    } else {
        return Err(Error::Format(
            "k_pixel_merge: concat and avg need gh and gw divisible by r".into(),
        ));
    };
    let dev = x.device();
    let mut grid: Tensor<3> = x.reshape([gh, gw, e]);
    if mg.mode == 0 && (oh * r != gh || ow * r != gw) {
        if ow * r != gw {
            let z = Tensor::<3>::zeros([gh, ow * r - gw, e], &dev);
            grid = Tensor::cat(vec![grid, z], 1);
        }
        if oh * r != gh {
            let z = Tensor::<3>::zeros([oh * r - gh, ow * r, e], &dev);
            grid = Tensor::cat(vec![grid, z], 0);
        }
    }
    let cells: Tensor<5> = grid.reshape([oh, r, ow, r, e]);
    let y: Tensor<2> = match mg.mode {
        0 => cells.permute([0, 2, 4, 1, 3]).reshape([oh * ow, e * rr]),
        1 => cells.permute([0, 2, 1, 3, 4]).reshape([oh * ow, rr * e]),
        _ => {
            let w: Tensor<3> = cells.permute([0, 2, 1, 3, 4]).reshape([oh * ow, rr, e]);
            w.mean_dim(1).reshape([oh * ow, e])
        }
    };
    let pos_out: Vec<u32> = (0..oh * ow)
        .flat_map(|i| [0, (i / ow) as u32, (i % ow) as u32, 0])
        .collect();
    px.output(n, 0, Dyn::A2(y))?;
    px.output(n, 1, Dyn::Ids(pos_out))?;
    Ok(Ran::Done)
}
