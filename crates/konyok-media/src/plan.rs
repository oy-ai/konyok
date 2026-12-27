// SPDX-License-Identifier: Apache-2.0

//! V02–V04: the grid an image of `w` × `h` pixels preprocesses to. `pad_grid` (V02) ← deepseek41
//! `vision/mod.rs` 177–223 at 4c1df10; `smart_resize` and `fixed` (V03) ← mtmd
//! `img_tool::calc_size_preserved_ratio`, `mtmd_image_preprocessor_fixed_size`; `tiles` (V04) ← mtmd
//! `mtmd_image_preprocessor_llava_uhd::get_slice_instructions` (no pinpoints).

use crate::{Grid, Plan, Preprocess};
use konyok_core::{Error, Result};

/// The grid of `p.plan` for a `w` × `h` image.
pub fn plan(p: &Preprocess, w: u32, h: u32) -> Result<Grid> {
    if w == 0 || h == 0 || p.patch == 0 || p.merge == 0 {
        return Err(Error::InvalidInput(
            "plan: empty image or zero patch/merge".into(),
        ));
    }
    let one = |s: [u32; 2]| Grid {
        entries: vec![s],
        tiles: [0, 0],
        overview: None,
    };
    match p.plan {
        Plan::PadGrid {
            min_pixels,
            max_tokens,
        } => {
            let [bw, bh] = pad_grid(
                i64::from(w),
                i64::from(h),
                i64::from(p.patch),
                i64::from(p.merge),
                i64::try_from(min_pixels).unwrap_or(i64::MAX),
                i64::from(max_tokens),
            );
            let size = |v: i64| {
                u32::try_from(v).map_err(|_| Error::InvalidInput("plan: grid size".into()))
            };
            Ok(one([size(bw)?, size(bh)?]))
        }
        Plan::SmartResize {
            min_pixels,
            max_pixels,
            round_half_even,
        } => Ok(one(smart_resize(
            p,
            (w, h),
            (min_pixels, max_pixels),
            round_half_even,
        ))),
        Plan::Fixed { size } => Ok(one([size, size])),
        Plan::Tiles { size, max } => {
            Ok(tiles(i64::from(p.patch * p.merge.max(1)), size, max, w, h))
        }
    }
}

/// deepseek41v `plan_grid` (mtmd `plan_image_grid`): the target `[w, h]` in pixels, multiples of
/// `p`. Min-pixel upscale, then, if the whole token block exceeds `max_tokens`, shrink to fit.
fn pad_grid(width: i64, height: i64, p: i64, r: i64, min_pixels: i64, max_tokens: i64) -> [i64; 2] {
    let n_tokens = |bh: i64, bw: i64| {
        let n_llm_h = (bh / p + r - 1) / r;
        let n_llm_w = (bw / p + r - 1) / r;
        n_llm_h * (n_llm_w + 1) + 2
    };
    let align = |x: i64| (x + p - 1) / p * p;
    let (mut width, mut height) = (width, height);
    if min_pixels > 0 && width.saturating_mul(height) < min_pixels {
        let ratio = (min_pixels as f64 / width.saturating_mul(height) as f64).sqrt();
        width = (width as f64 * ratio) as i64;
        height = (height as f64 * ratio) as i64;
    }
    let (mut bw, mut bh) = (align(width), align(height));
    if n_tokens(bh, bw) > max_tokens {
        let ratio = height as f64 / width as f64;
        let max_w_f = (((max_tokens - 2) as f64) / ratio + 0.25).sqrt() - 0.5;
        let max_h_f = max_w_f * ratio;
        let cell = p * r;
        if max_w_f < 1.0 {
            bh = (max_tokens - 2) / 2 * cell;
            bw = cell;
        } else if max_h_f < 1.0 {
            bh = cell;
            bw = (max_tokens - 3) * cell;
        } else {
            let beta = (max_w_f.floor() * cell as f64 / width as f64)
                .min(max_h_f.floor() * cell as f64 / height as f64);
            bh = (height as f64 * beta / p as f64).floor() as i64 * p;
            bw = (width as f64 * beta / p as f64).floor() as i64 * p;
        }
    }
    [bw, bh]
}

/// mtmd `calc_size_preserved_ratio`: both sides are multiples of `patch · merge`, rounded to the
/// nearest (`half_even`: ties to even, else away from zero), and the area is pulled into
/// `[min, max]` keeping the aspect ratio. Returns `[w, h]`.
fn smart_resize(
    p: &Preprocess,
    (w, h): (u32, u32),
    (min, max): (u64, u64),
    half_even: bool,
) -> [u32; 2] {
    let align = p.patch * p.merge;
    let a = align as f32;
    let round = |x: u32| {
        let (q, r) = (x / align, x % align);
        let up = match (2 * r).cmp(&align) {
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal => !half_even || q % 2 == 1,
        };
        (q + u32::from(up)) * align
    };
    let (mut hb, mut wb) = (round(h).max(align), round(w).max(align));
    let px = u64::from(w) * u64::from(h);
    if u64::from(hb) * u64::from(wb) > max {
        let beta = (px as f32 / max as f32).sqrt();
        hb = ((h as f32 / beta / a).floor() * a) as u32;
        wb = ((w as f32 / beta / a).floor() * a) as u32;
        hb = hb.max(align);
        wb = wb.max(align);
    } else if u64::from(hb) * u64::from(wb) < min {
        let beta = (min as f32 / px as f32).sqrt();
        hb = ((h as f32 * beta / a).ceil() * a) as u32;
        wb = ((w as f32 * beta / a).ceil() * a) as u32;
    }
    [wb, hb]
}

/// mtmd `align_round` (llava-uhd: `std::round`).
fn align_round(v: f64) -> i64 {
    v.round() as i64
}

/// mtmd `ensure_divide`: `length` rounded to a multiple of `a`, at least `a`.
fn ensure_divide(len: i64, a: i64) -> i64 {
    (align_round(len as f64 / a as f64) * a).max(a)
}

/// mtmd `get_best_resize` (float arithmetic as in mtmd).
fn best_resize(w: i64, h: i64, scale: i64, a: i64, up: bool) -> (i64, i64) {
    let (mut bw, mut bh) = (w, h);
    if w * h > scale * scale || up {
        let r = w as f32 / h as f32;
        bh = (scale as f32 / r.sqrt()) as i64;
        bw = (bh as f32 * r) as i64;
    }
    (ensure_divide(bw, a), ensure_divide(bh, a))
}

/// mtmd `get_best_grid`: the grid whose aspect is closest to `log_ratio`, among the splits of
/// `multiple - 1 ..= multiple + 1` that are at most `max`.
fn best_grid(max: i64, multiple: i64, log_ratio: f32) -> (i64, i64) {
    let mut best = (1, 1);
    let mut min_err = f32::INFINITY;
    for n in [multiple - 1, multiple, multiple + 1] {
        if n == 1 || n > max {
            continue;
        }
        for m in (1..=n).filter(|m| n % m == 0) {
            let err = (f64::from(log_ratio) - ((m as f64) / ((n / m) as f64)).ln()).abs() as f32;
            if err < min_err {
                min_err = err;
                best = (m, n / m);
            }
        }
    }
    best
}

/// mtmd `get_refine_size`: the grid cells resized to the best aspect, times the grid.
fn refine_size(w: i64, h: i64, grid: (i64, i64), size: i64, a: i64) -> (i64, i64) {
    let (rw, rh) = (ensure_divide(w, grid.0), ensure_divide(h, grid.1));
    let (bw, bh) = best_resize(rw / grid.0, rh / grid.1, size, a, true);
    (bw * grid.0, bh * grid.1)
}

/// llava-uhd slices without pinpoints (mtmd `get_slice_instructions` and `preprocess`): an overview
/// of `size` px and, for images larger than `size` in a side, `grid` slices of the refined image.
fn tiles(a: i64, size: u32, max: u32, w: u32, h: u32) -> Grid {
    let (size, max, w, h) = (i64::from(size), i64::from(max), i64::from(w), i64::from(h));
    if w <= size && h <= size {
        return Grid {
            entries: Vec::new(),
            tiles: [0, 0],
            overview: Some([size as u32, size as u32]),
        };
    }
    let (ow, oh) = best_resize(w, h, size, a, false);
    let ratio = (w as f32) * (h as f32) / ((size * size) as f32);
    let multiple = i64::from(ratio.ceil() as i32).min(max);
    let log_ratio = ((w as f32) / (h as f32)).ln();
    let grid = best_grid(max, multiple, log_ratio);
    let (rw, rh) = refine_size(w, h, grid, size, a);
    let (cw, ch) = (rw / grid.0, rh / grid.1);
    let entries = vec![[cw as u32, ch as u32]; (grid.0 * grid.1) as usize];
    Grid {
        entries,
        tiles: [grid.0 as u32, grid.1 as u32],
        overview: Some([ow as u32, oh as u32]),
    }
}
