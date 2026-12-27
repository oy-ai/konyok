// SPDX-License-Identifier: Apache-2.0

//! Task M4-L25 (H), template T-L: launcher `q.pairs` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `pairs_into` (`crates/konyok-quant/src/cube/mod.rs`, M4-S5).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its `ltrace::scope("q.pairs", ..)` line, element for element (M4-A rule).
//! Bufs: the `_into`'s `ins` then `outs`, in order.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::kernels::{GEMV_MAX_TOKENS, PAIRS_GROUP};

/// The grid of the wrapper's `grid` (`cube/mod.rs` — private there, copied): x cubes clamped to
/// 65 535, y the rest, z 1.
fn grid_of(n: u64) -> Option<[u32; 3]> {
    let n = u32::try_from(n).ok()?;
    let x = n.clamp(1, 65_535);
    Some([x, n.div_ceil(x).max(1), 1])
}

/// The CubeCL info words of one `kernels::qgemv_pairs` launch as the wgpu tap records them
/// (`ltrace::wgpu_dispatch`: each u64 word saturated to `u32::MAX`). CubeCL 0.11
/// (`cubecl-core` `codegen/info.rs`, `scalars.rs`, `metadata.rs`) lays out, with 32-bit
/// addresses (two u32 values per u64 word, each group padded to a whole word):
/// - the scalars, grouped by type: first the `Index` group — each tensor's `TensorMeta`
///   `(len, rank)` (`frontend/container/tensor/launch.rs`) — then the `u32` group
///   `rows, k, row_words`;
/// - the static metadata: the buffer lengths (bytes / element size), each tensor's shape
///   offset, then its stride offset (`shapes.len() + shape offset`);
/// - the dynamic metadata: every shape, then every stride.
///
/// `w` is the rank-1 word upload (`upload_words`), `x` the contiguous `[tokens, k]` f32 input
/// bound as 4-lane vectors (16-byte elements), `out` the contiguous `[tokens, rows]` f32 output.
fn info_words(rows: u64, k: u64, row_words: u64, tokens: u64, w_words: u64) -> Vec<u32> {
    let x_len = tokens * k;
    let out_len = tokens * rows;
    let shapes: [&[u64]; 3] = [&[w_words], &[tokens, k], &[tokens, rows]];
    let strides: [&[u64]; 3] = [&[1], &[k, 1], &[rows, 1]];
    let n_shapes: u64 = shapes.iter().map(|s| s.len() as u64).sum();
    let mut groups: Vec<Vec<u64>> = Vec::new();
    groups.push(vec![w_words, 1, x_len / 4, 2, out_len, 2]);
    groups.push(vec![rows, k, row_words]);
    let mut offs = Vec::new();
    let mut o = 0u64;
    for s in shapes {
        offs.push(o);
        o += s.len() as u64;
    }
    let mut stat = vec![w_words, x_len / 4, out_len];
    stat.extend(offs.iter().copied());
    stat.extend(offs.iter().map(|o| n_shapes + o));
    groups.push(stat);
    let mut dynm: Vec<u64> = shapes.iter().flat_map(|s| s.iter().copied()).collect();
    dynm.extend(strides.iter().flat_map(|s| s.iter().copied()));
    groups.push(dynm);
    let mut words = Vec::new();
    for g in groups {
        for pair in g.chunks(2) {
            let lo = pair[0] as u32;
            let hi = pair.get(1).map_or(0, |&v| v as u32);
            words.push(if hi != 0 { u32::MAX } else { lo });
        }
    }
    words
}

/// `q.pairs`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.pairs"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let a = <[u32; 8]>::try_from(a).ok()?;
        let [rows, k, row_words, tokens, rpw, ksplit, planes, _depth] = a;
        if !caps.plane32() {
            return None;
        }
        let (rows, k, row_words, tokens) = (
            u64::from(rows),
            u64::from(k),
            u64::from(row_words),
            u64::from(tokens),
        );
        let pair = 2 * PAIRS_GROUP as u64;
        if rows == 0
            || k == 0
            || !k.is_multiple_of(pair)
            || row_words != k / pair * 17
            || tokens == 0
            || tokens > GEMV_MAX_TOKENS as u64
            || rpw == 0
            || ksplit == 0
            || planes < ksplit
            || !planes.is_multiple_of(ksplit)
        {
            return None;
        }
        let groups_per_cube = u64::from(planes / ksplit);
        let grid = grid_of(rows.div_ceil(u64::from(rpw)).div_ceil(groups_per_cube))?;
        let w_words = rows * row_words + 2;
        Some(vec![Disp {
            name: "konyok_quant::cube::kernels::qgemv_pairs::QgemvPairs".to_owned(),
            grid,
            sizes: vec![w_words * 4, tokens * k * 4, tokens * rows * 4],
            info: info_words(rows, k, row_words, tokens, w_words),
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let Ok(a) = <[u32; 8]>::try_from(a) else {
            return Err(Error::InvalidInput("q.pairs: expected 8 args".into()));
        };
        let [rows, k, row_words, tokens, rpw, _ksplit, _planes, _depth] = a;
        let Ok([w, x, out]) = <&[CubeTensor; 3]>::try_from(bufs) else {
            return Err(Error::InvalidInput(
                "q.pairs: expected 3 bufs [w, x, out]".into(),
            ));
        };
        crate::cube::pairs_into(
            [w, x],
            [out],
            [
                rows as usize,
                k as usize,
                tokens as usize,
                row_words as usize * 4,
            ],
            rpw,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
