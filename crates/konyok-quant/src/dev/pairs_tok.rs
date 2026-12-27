// SPDX-License-Identifier: Apache-2.0

//! Task M4-L27 (H), template T-L: launcher `q.pairs_tok` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `pairs_tok_into` (`crates/konyok-quant/src/cube/mod.rs`, M4-S5; `PairsPrescale` + `QgemvPairsTok` dispatches).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its `ltrace::scope("q.pairs_tok", ..)` line, element for element (M4-A rule).
//! Bufs: the `_into`'s `ins` then `outs`, in order.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::kernels::GEMV_MAX_TOKENS;

/// The grid of the wrapper's `grid` (`cube/mod.rs`, private there, copied): x cubes clamped to
/// 65 535, y the rest, z 1.
fn grid_of(n: u64) -> Option<[u32; 3]> {
    let n = u32::try_from(n).ok()?;
    let x = n.clamp(1, 65_535);
    Some([x, n.div_ceil(x).max(1), 1])
}

/// One tensor binding of a `#[cube]` launch as cubecl-core 0.11's `KernelLauncher` registers it
/// (`register_tensor`): its buffer length in elements, shape and strides.
struct Bind {
    len: u64,
    shape: Vec<u64>,
    strides: Vec<u64>,
}

impl Bind {
    /// A contiguous `[rows, cols]` tensor of `len` elements of the kernel's element type.
    fn mat(len: u64, rows: u64, cols: u64) -> Self {
        Self {
            len,
            shape: vec![rows, cols],
            strides: vec![cols, 1],
        }
    }

    /// A contiguous rank-1 tensor of `n` elements.
    fn vec(n: u64) -> Self {
        Self {
            len: n,
            shape: vec![n],
            strides: vec![1],
        }
    }
}

/// Packs u32 values two per u64 word (low half first), the last word zero-padded.
fn pack32(vals: &[u64], out: &mut Vec<u64>) {
    for pair in vals.chunks(2) {
        let hi = pair.get(1).copied().unwrap_or(0);
        out.push((pair[0] & 0xffff_ffff) | (hi << 32));
    }
}

/// The info words the wgpu launch tap records for a `#[cube]` launch with u32 addressing
/// (`ltrace::wgpu_dispatch` over `resources.info.data`, each u64 word saturated to u32): one
/// word per binding first (above u32::MAX in every Metal recording, so `u32::MAX`), then the u32
/// scalars packed two per word (cubecl-core `ScalarBuilder`), then the static metadata (buffer
/// lengths, shape offsets, stride offsets) and the dynamic one (shapes, strides), each packed two
/// u32 per word (cubecl-core `MetadataBuilder` / `InfoBuilder::finish`).
fn cube_info(scalars: &[u64], binds: &[Bind]) -> Vec<u32> {
    let mut words = vec![u64::MAX; binds.len()];
    pack32(scalars, &mut words);
    let mut lens = Vec::new();
    let mut offs = Vec::new();
    let mut shapes = Vec::new();
    let mut strides = Vec::new();
    for b in binds {
        lens.push(b.len);
        offs.push(shapes.len() as u64);
        shapes.extend_from_slice(&b.shape);
        strides.extend_from_slice(&b.strides);
    }
    let n_shapes = shapes.len() as u64;
    let mut stat = lens;
    stat.extend_from_slice(&offs);
    stat.extend(offs.iter().map(|o| n_shapes + o));
    pack32(&stat, &mut words);
    shapes.extend_from_slice(&strides);
    pack32(&shapes, &mut words);
    words
        .into_iter()
        .map(|v| u32::try_from(v).unwrap_or(u32::MAX))
        .collect()
}

/// `q.pairs_tok`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.pairs_tok"
    }
}

/// `a` = `[rows0, rows1, rows2, cubes0, cubes1, k, row_words, tokens, rpw, ksplit, planes]`.
const ARGS: usize = 11;
/// Bufs = `[w0, w1, w2, x, xs, sx, out0, out1, out2]` (the `_into`'s `ins` then `outs`).
const BUFS: usize = 9;

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = caps;
        let [
            rows0,
            rows1,
            rows2,
            cubes0,
            cubes1,
            k,
            row_words,
            tokens,
            rpw,
            ksplit,
            planes,
        ] = <[u32; ARGS]>::try_from(a).ok()?;
        let rows = [rows0, rows1, rows2].map(u64::from);
        let n = rows.iter().take_while(|&&r| r > 0).count();
        if n == 0 || rows[n..].iter().any(|&r| r > 0) {
            return None;
        }
        if !k.is_multiple_of(256) || !(2..=GEMV_MAX_TOKENS).contains(&(tokens as usize)) {
            return None;
        }
        if rpw == 0 || ksplit == 0 || planes < ksplit || !planes.is_multiple_of(ksplit) {
            return None;
        }
        let gpc = u64::from(planes / ksplit);
        let cubes = rows.map(|r| r.div_ceil(u64::from(rpw)).div_ceil(gpc));
        if cubes[0] != u64::from(cubes0)
            || cubes[1] != u64::from(cubes1)
            || u64::from(row_words) != u64::from(k / 256 * 17)
        {
            return None;
        }
        let (k, tokens, rw) = (u64::from(k), u64::from(tokens), u64::from(row_words));
        let units = tokens * k / 16;
        let x = Bind::mat(tokens * k / 4, tokens, k);
        let xs = Bind::mat(tokens * k, tokens, k);
        let sx = Bind::vec(units);
        let pre = Disp {
            name: "konyok_quant::cube::kernels::pairs_prescale::PairsPrescale".to_owned(),
            grid: grid_of(units.div_ceil(256))?,
            sizes: vec![tokens * k * 4, tokens * k * 4, units * 4],
            info: cube_info(&[u64::from(u32::try_from(units).ok()?)], &[x, xs, sx]),
        };
        let w_len: Vec<u64> = (0..3).map(|i| rows[i.min(n - 1)] * rw + 2).collect();
        let out = |r: u64| {
            if r > 0 {
                Bind::mat(tokens * r, tokens, r)
            } else {
                Bind::vec(1)
            }
        };
        let mut binds: Vec<Bind> = w_len.iter().map(|&l| Bind::vec(l)).collect();
        binds.push(Bind::mat(tokens * k / 4, tokens, k));
        binds.push(Bind::vec(units));
        binds.extend(rows.iter().map(|&r| out(r)));
        let mut sizes: Vec<u64> = w_len.iter().map(|l| l * 4).collect();
        sizes.extend([tokens * k * 4, units * 4]);
        sizes.extend(rows.iter().map(|&r| if r > 0 { tokens * r * 4 } else { 4 }));
        let scalars = [rows[0], rows[1], rows[2], cubes[0], cubes[1], k, rw];
        if scalars.iter().any(|&v| u32::try_from(v).is_err()) {
            return None;
        }
        let gemv = Disp {
            name: "konyok_quant::cube::kernels::qgemv_pairs_tok::QgemvPairsTok".to_owned(),
            grid: grid_of(cubes.iter().sum())?,
            sizes,
            info: cube_info(&scalars, &binds),
        };
        Some(vec![pre, gemv])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let Ok(
            [
                rows0,
                rows1,
                rows2,
                _c0,
                _c1,
                k,
                _rw,
                tokens,
                rpw,
                _ks,
                _planes,
            ],
        ) = <[u32; ARGS]>::try_from(a)
        else {
            return Err(Error::InvalidInput(format!(
                "q.pairs_tok: expected {ARGS} args, got {}",
                a.len()
            )));
        };
        let Ok(bufs) = <&[CubeTensor; BUFS]>::try_from(bufs) else {
            return Err(Error::InvalidInput(format!(
                "q.pairs_tok: expected {BUFS} bufs, got {}",
                bufs.len()
            )));
        };
        if self.describe(a, cx.caps).is_none() {
            return Err(Error::InvalidInput(format!(
                "q.pairs_tok: {a:?} is not a launch of pairs_tok_into"
            )));
        }
        let [w0, w1, w2, x, xs, sx, out0, out1, out2] = bufs;
        crate::cube::pairs_tok_into(
            [w0, w1, w2, x],
            [xs, sx, out0, out1, out2],
            [rows0 as usize, rows1 as usize, rows2 as usize],
            [k as usize, tokens as usize],
            rpw,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
