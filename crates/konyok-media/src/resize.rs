// SPDX-License-Identifier: Apache-2.0

//! V05: separable resampling, bit-exact to mtmd `img_tool::resize` per [`Filter`]. Bicubic ←
//! deepseek41 `vision/mod.rs` 225–333 at 4c1df10 (Pillow, a = -0.5, 22-bit fixed point).
//! The other filters are not in the 4c1df10 source and are refused rather than guessed.

use crate::{Filter, Rgb};
use konyok_core::{Error, Result};

const PB: i32 = 32 - 8 - 2;

/// `src` resampled to `w` × `h` (a stretch; padding is the caller's).
pub fn resize(src: &Rgb, w: u32, h: u32, f: Filter) -> Result<Rgb> {
    if f != Filter::Bicubic {
        return Err(Error::Unsupported(format!(
            "resize filter {f:?} (V05 covers bicubic)"
        )));
    }
    let (tw, th) = (w as usize, h as usize);
    if tw == 0 || th == 0 || tw > 65536 || th > 65536 {
        return Err(Error::InvalidInput(format!(
            "resize target {tw}x{th} is out of range"
        )));
    }
    if w == src.w && h == src.h {
        return Ok(src.clone());
    }
    let (sw, sh) = (src.w as usize, src.h as usize);
    let px = match (tw != sw, th != sh) {
        (true, true) => {
            let t = horiz(&src.px, sw, sh, tw);
            vert(&t, tw, sh, th)
        }
        (true, false) => horiz(&src.px, sw, sh, tw),
        (false, true) => vert(&src.px, sw, sh, th),
        (false, false) => src.px.clone(),
    };
    Ok(Rgb { w, h, px })
}

fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    let a = -0.5;
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// Per output index: the first input index and the tap count, and the `ksize` fixed-point
/// weights of each output index (zero-padded to `ksize`).
fn weights(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut pre = vec![0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut ww = 0.0;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) - xmin;
        let (xmin, xmax) = (xmin as usize, xmax.max(0) as usize);
        for x in 0..xmax {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            pre[xx * ksize + x] = w;
            ww += w;
        }
        for x in 0..xmax {
            if ww != 0.0 {
                pre[xx * ksize + x] /= ww;
            }
        }
        bounds.push((xmin, xmax));
    }
    let fxp = f64::from(1u32 << PB);
    let k = pre
        .iter()
        .map(|&w| (w * fxp + if w < 0.0 { -0.5 } else { 0.5 }) as i32)
        .collect();
    (ksize, bounds, k)
}

fn clip8(v: i32) -> u8 {
    (v >> PB).clamp(0, 255) as u8
}

fn horiz(src: &[u8], in_w: usize, in_h: usize, out_w: usize) -> Vec<u8> {
    let (ks, b, k) = weights(in_w, out_w);
    let mut out = vec![0u8; out_w * in_h * 3];
    for y in 0..in_h {
        let row = &src[y * in_w * 3..(y + 1) * in_w * 3];
        for xx in 0..out_w {
            let (xmin, xcnt) = b[xx];
            let kk = &k[xx * ks..];
            let mut s = [1i32 << (PB - 1); 3];
            for x in 0..xcnt {
                let p = &row[(xmin + x) * 3..];
                for c in 0..3 {
                    s[c] = s[c].wrapping_add(i32::from(p[c]).wrapping_mul(kk[x]));
                }
            }
            for c in 0..3 {
                out[(y * out_w + xx) * 3 + c] = clip8(s[c]);
            }
        }
    }
    out
}

fn vert(src: &[u8], in_w: usize, in_h: usize, out_h: usize) -> Vec<u8> {
    let (ks, b, k) = weights(in_h, out_h);
    let re = in_w * 3;
    let mut out = vec![0u8; re * out_h];
    let mut acc = vec![0i32; re];
    for yy in 0..out_h {
        let (ymin, ycnt) = b[yy];
        acc.fill(1 << (PB - 1));
        for y in 0..ycnt {
            let row = &src[(ymin + y) * re..(ymin + y + 1) * re];
            let w = k[yy * ks + y];
            for (a, &p) in acc.iter_mut().zip(row) {
                *a = a.wrapping_add(i32::from(p).wrapping_mul(w));
            }
        }
        for (o, &a) in out[yy * re..(yy + 1) * re].iter_mut().zip(&acc) {
            *o = clip8(a);
        }
    }
    out
}
