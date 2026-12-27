// SPDX-License-Identifier: Apache-2.0

//! V06: plan, resize, pad, normalize `(x / 255 - mean) / std` (optionally bf16-rounded) → the
//! encoder input, bit-identical to mtmd's. Source: deepseek41 `vision/mod.rs` 371–424 at 4c1df10.

use crate::{Filter, Img, Pad, Pre, Preprocess, Rgb, plan, resize};
use konyok_core::{Error, Result};

/// The encoder input of `img` under `p`. With an overview (llava-uhd) the refined image (mtmd's
/// `image_pad_rf`: `Ceil`) is cut into row-major slices, and the overview (`p.pad`) is a separate
/// image.
pub fn preprocess(img: &Rgb, p: &Preprocess) -> Result<Pre> {
    if img.w == 0 || img.h == 0 {
        return Err(Error::InvalidInput("empty image".into()));
    }
    let g = plan(p, img.w, img.h)?;
    let Some(ov) = g.overview else {
        let Some(&[w, h]) = g.entries.first() else {
            return Err(Error::InvalidInput("empty grid".into()));
        };
        return Ok(Pre {
            entries: vec![normalize(&fit(img, w, h, p)?, p)],
            tiles: g.tiles,
            overview: None,
        });
    };
    let mut entries = Vec::with_capacity(g.entries.len());
    if let Some(&[w, h]) = g.entries.first() {
        let [cols, rows] = g.tiles;
        let rf = Preprocess {
            pad: Pad::Ceil,
            ..p.clone()
        };
        let refined = fit(img, cols * w, rows * h, &rf)?;
        for r in 0..rows {
            for c in 0..cols {
                entries.push(normalize(&crop(&refined, c * w, r * h, w, h), p));
            }
        }
    }
    Ok(Pre {
        entries,
        tiles: g.tiles,
        overview: Some(normalize(&fit(img, ov[0], ov[1], p)?, p)),
    })
}

/// `img` fitted to `tw` × `th` as mtmd `img_tool::resize` does: a stretch, or a contain-resize
/// centred on a `pad_color` canvas (Ceil: mtmd's float scale and integer offsets; Nearest: the
/// deepseek41v paste, half to even).
fn fit(img: &Rgb, tw: u32, th: u32, p: &Preprocess) -> Result<Rgb> {
    let (nw, nh, ox, oy) = match p.pad {
        Pad::None => return resample(img, tw, th, p.filter),
        Pad::Ceil => {
            let s = (tw as f32 / img.w as f32).min(th as f32 / img.h as f32);
            let nw = ((img.w as f32 * s).ceil() as u32).min(tw);
            let nh = ((img.h as f32 * s).ceil() as u32).min(th);
            (nw, nh, (tw - nw) / 2, (th - nh) / 2)
        }
        Pad::Nearest => {
            let s = (f64::from(tw) / f64::from(img.w)).min(f64::from(th) / f64::from(img.h));
            let nw = ((f64::from(img.w) * s).round_ties_even() as u32).min(tw);
            let nh = ((f64::from(img.h) * s).round_ties_even() as u32).min(th);
            let off = |t: u32, n: u32| ((f64::from(t - n)) * 0.5).round_ties_even() as u32;
            (nw, nh, off(tw, nw), off(th, nh))
        }
    };
    let rs = resample(img, nw, nh, p.filter)?;
    if (nw, nh) == (tw, th) {
        return Ok(rs);
    }
    let mut px: Vec<u8> = p
        .pad_color
        .iter()
        .copied()
        .cycle()
        .take((tw * th * 3) as usize)
        .collect();
    let (row, canvas) = ((nw * 3) as usize, (tw * 3) as usize);
    for y in 0..nh as usize {
        let d = (y + oy as usize) * canvas + ox as usize * 3;
        px[d..d + row].copy_from_slice(&rs.px[y * row..(y + 1) * row]);
    }
    Ok(Rgb { w: tw, h: th, px })
}

fn resample(img: &Rgb, w: u32, h: u32, f: Filter) -> Result<Rgb> {
    if (img.w, img.h) == (w, h) {
        return Ok(img.clone());
    }
    resize(img, w, h, f)
}

fn crop(src: &Rgb, x: u32, y: u32, w: u32, h: u32) -> Rgb {
    let (sr, row) = ((src.w * 3) as usize, (w * 3) as usize);
    let mut px = Vec::with_capacity(row * h as usize);
    for yy in y..y + h {
        let s = yy as usize * sr + (x * 3) as usize;
        px.extend_from_slice(&src.px[s..s + row]);
    }
    Rgb { w, h, px }
}

/// `(x / 255 - mean) / std` per channel, bf16-rounded when `p.bf16`.
fn normalize(img: &Rgb, p: &Preprocess) -> Img {
    let data = img
        .px
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let c = i % 3;
            let x = f32::from(v) / 255.0f32;
            let n = (x - p.mean[c]) / p.std[c];
            if p.bf16 { bf16_round(n) } else { n }
        })
        .collect();
    Img {
        w: img.w,
        h: img.h,
        data,
    }
}

/// `ggml_fp32_to_bf16` (round to nearest even; NaN stays a quiet NaN) and back.
fn bf16_round(v: f32) -> f32 {
    let u = v.to_bits();
    let b = if (u & 0x7fff_ffff) > 0x7f80_0000 {
        (u >> 16) | 64
    } else {
        (u + (0x7fff + ((u >> 16) & 1))) >> 16
    };
    f32::from_bits(b << 16)
}
