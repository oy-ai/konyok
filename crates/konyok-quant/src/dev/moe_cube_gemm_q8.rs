// SPDX-License-Identifier: Apache-2.0

//! Task M4-L59 (H), template T-L: launcher `q.moe_cube_gemm_q8` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gemm_id_q8` / `gemm_id_q8_swiglu` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2661–2687) over `gemm_id_q8_on` (2693–2794), `q8s_shape` + `gemm_id_q8s` (2795–2901), `q8_tile` (2638–2660).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [swiglu, bank w (or gate) `[fmt, rows, cols, rb, stride]`, (bank up when swiglu), has_xrows, n, n_active, typical].
//! Bufs: [w (or gate), (up), xq, xs, (xrows), tab, out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//! Larger than one row: if the describe needs more than ~150 lines, split it into L59a (`gemm_id_q8_on`) and L59b (`gemm_id_q8s`) and report.
//!

use std::sync::OnceLock;

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::{BankRef, FMT_Q4K, FMT_Q5K, Q8Act, fmt_ok, gemm_id_q8_into, qk_of};
use crate::knobs::moe;

/// `q.moe_cube_gemm_q8`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_gemm_q8"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let (swiglu, gate, up, has_xrows, n, n_active, typical) = parse(a)?;
        let [fmt, rows, cols, rb, stride] = gate;
        let (rows, k, rb, stride) = (rows as usize, cols as usize, rb as usize, stride as usize);
        let pair = swiglu;
        let _ = caps;
        if pair {
            let [ufmt, urows, ucols, urb, ustride] = up?;
            let (_, tr, ks, tm) = q8_tile(typical, k);
            let pair_ok = fmt == ufmt
                && (fmt == FMT_Q4K || fmt == FMT_Q5K)
                && (rows, k, rb, stride)
                    == (
                        urows as usize,
                        ucols as usize,
                        urb as usize,
                        ustride as usize,
                    )
                && ks == 128
                && tr * 2 == 256
                && tm % 2 == 0
                && q8_vec_ok(rb, stride)
                && !konyok_config::section::<konyok_config::fixed::Fusion>()
                    .disable
                    .iter()
                    .any(|p| p == "moe_q8_pair");
            if !pair_ok {
                return None;
            }
        }
        let i32s = |e: usize| (4 * e) as u64;
        let tunits = n_active.next_power_of_two().clamp(32, 1024);
        if n_active > tunits {
            return None;
        }
        if let Some((tt, tm0)) = q8s_shape(fmt, rb, stride, k, typical) {
            let tm = if pair { 2 } else { tm0 };
            let bps = if k == 512 && !moe::get().q8s_bps {
                2
            } else {
                1
            };
            let rpc = if pair { 64 / bps } else { 64 / bps * tm };
            let tiles = n.div_ceil(tt) + n_active;
            let gx = tiles.min(65_535);
            let gz = tiles.div_ceil(gx);
            let nk = n as u64 * k as u64;
            return Some(vec![
                Disp {
                    name: "moe_tiles".into(),
                    grid: [1, 1, 1],
                    sizes: vec![i32s(3 * n_active), i32s(n_active + 1), i32s(tiles)],
                    info: Vec::new(),
                },
                Disp {
                    name: "moe_gemm_q8s".into(),
                    grid: [gx as u32, rows.div_ceil(rpc) as u32, gz as u32],
                    sizes: vec![
                        stride as u64,
                        stride as u64,
                        nk,
                        nk / 4,
                        i32s(if has_xrows { n } else { 3 * n_active }),
                        i32s(3 * n_active),
                        i32s(n_active + 1),
                        i32s(tiles),
                        (4 * n * rows) as u64,
                    ],
                    info: Vec::new(),
                },
            ]);
        }
        let (tt, tr, ks, tm) = q8_tile(typical, k);
        const UNITS: usize = 256;
        let qk = qk_of(fmt);
        let shape_ok = ks % 32 == 0
            && k % ks == 0
            && (ks <= qk && qk.is_multiple_of(ks) || ks.is_multiple_of(qk))
            && (1..=8).contains(&tm)
            && tr % tm == 0
            && UNITS.is_multiple_of(tr / tm)
            && tt % (UNITS / (tr / tm)) == 0;
        if !fmt_ok(fmt, k) || !shape_ok {
            return None;
        }
        let vec_ok = q8_vec_ok(rb, stride);
        if pair
            && !(vec_ok
                && ks == 128
                && tr * 2 == UNITS
                && tm % 2 == 0
                && (fmt == FMT_Q4K || fmt == FMT_Q5K))
        {
            return None;
        }
        let tiles = n.div_ceil(tt) + n_active;
        let gx = tiles.min(65_535);
        let gz = tiles.div_ceil(gx);
        let nk = n as u64 * k as u64;
        Some(vec![
            Disp {
                name: "moe_tiles".into(),
                grid: [1, 1, 1],
                sizes: vec![i32s(3 * n_active), i32s(n_active + 1), i32s(tiles)],
                info: Vec::new(),
            },
            Disp {
                name: "moe_gemm_q8".into(),
                grid: [
                    gx as u32,
                    rows.div_ceil(if pair { tr / 2 } else { tr }) as u32,
                    gz as u32,
                ],
                sizes: vec![
                    stride as u64,
                    stride as u64,
                    stride as u64,
                    nk,
                    nk / 4,
                    i32s(if has_xrows { n } else { 3 * n_active }),
                    i32s(3 * n_active),
                    i32s(n_active + 1),
                    i32s(tiles),
                    (4 * n * rows) as u64,
                ],
                info: Vec::new(),
            },
        ])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let (_swiglu, gate, up, has_xrows, n, n_active, typical) = parse(a).ok_or_else(|| {
            Error::InvalidInput(format!(
                "q.moe_cube_gemm_q8: {} args, want 10 or 15",
                a.len()
            ))
        })?;
        let want = 5 + usize::from(up.is_some()) + usize::from(has_xrows);
        if bufs.len() != want {
            return Err(Error::InvalidInput(format!(
                "q.moe_cube_gemm_q8: {} bufs, want {want}",
                bufs.len()
            )));
        }
        let at = usize::from(up.is_some());
        let w = BankRef {
            words: bufs[0].clone(),
            fmt: gate[0],
            rb: gate[3] as usize,
            stride: gate[4] as usize,
            rows: gate[1] as usize,
            cols: gate[2] as usize,
        };
        let up = up.map(|b| BankRef {
            words: bufs[1].clone(),
            fmt: b[0],
            rb: b[3] as usize,
            stride: b[4] as usize,
            rows: b[1] as usize,
            cols: b[2] as usize,
        });
        let x = Q8Act {
            xq: bufs[1 + at].clone(),
            xs: bufs[2 + at].clone(),
            n,
            k: w.cols,
        };
        let xrows = has_xrows.then(|| bufs[3 + at].clone());
        let tab = bufs[2 + at + usize::from(has_xrows)].clone();
        let out = bufs[3 + at + usize::from(has_xrows)].clone();
        gemm_id_q8_into(
            &w,
            up.as_ref(),
            &x,
            xrows.as_ref(),
            &tab,
            [n, n_active, typical],
            &out,
        )
    }
}

/// The parsed header: `(swiglu, gate, up, has_xrows, n, n_active, typical)`.
type Parsed = (bool, [u32; 5], Option<[u32; 5]>, bool, usize, usize, usize);

/// The header's arg list: `(swiglu, gate [fmt, rows, cols, rb, stride], up, has_xrows, n, n_active, typical)`.
fn parse(a: &[u32]) -> Option<Parsed> {
    let (&swiglu, rest) = a.split_first()?;
    let gate: [u32; 5] = rest.get(..5)?.try_into().ok()?;
    let (up, tail) = if swiglu != 0 {
        let up: [u32; 5] = rest.get(5..10)?.try_into().ok()?;
        (Some(up), rest.get(10..)?)
    } else {
        (None, rest.get(5..)?)
    };
    let &[has_xrows, n, n_active, typical] = tail else {
        return None;
    };
    Some((
        swiglu != 0,
        gate,
        up,
        has_xrows != 0,
        n as usize,
        n_active as usize,
        typical as usize,
    ))
}

/// A comma list of numbers (as `moe_cube::num_list`).
fn num_list(v: Option<&str>) -> Option<Vec<usize>> {
    let v: Vec<usize> = v?
        .split(',')
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    (!v.is_empty()).then_some(v)
}

/// [`moe_cube::q8_tile`]: tokens, rows, K stage, rows per unit (`KONYOK_MOE_QTILE=T,R,ks[,tm]`).
fn q8_tile(typical: usize, k: usize) -> (usize, usize, usize, usize) {
    static ENV: OnceLock<Option<(usize, usize, usize, usize)>> = OnceLock::new();
    if let Some(t) = *ENV.get_or_init(|| match num_list(moe::get().qtile.as_deref()).as_deref() {
        Some([t, r, ks, tm, ..]) => Some((*t, *r, *ks, *tm)),
        Some([t, r, ks]) => Some((*t, *r, *ks, 4)),
        _ => None,
    }) {
        return t;
    }
    let t = if typical <= 32 {
        16
    } else if typical <= 64 {
        32
    } else {
        64
    };
    let ks = [128usize, 64, 32]
        .into_iter()
        .find(|ks| k.is_multiple_of(*ks))
        .unwrap_or(32);
    (t, 128, ks, 4)
}

/// [`moe_cube::q8_vec_ok`]: 128-bit weight staging needs 16-byte aligned blocks.
fn q8_vec_ok(rb: usize, stride: usize) -> bool {
    moe::get().q8vec && rb.is_multiple_of(16) && stride.is_multiple_of(16)
}

/// [`moe_cube::q8s_shape`]: whether `moe_gemm_q8s` takes this GEMM-id, and its (tt, tm).
fn q8s_shape(
    fmt: u32,
    rb: usize,
    stride: usize,
    k: usize,
    typical: usize,
) -> Option<(usize, usize)> {
    type Forced = Option<(Option<(usize, usize)>, Option<(usize, usize)>)>;
    static ENV: OnceLock<Forced> = OnceLock::new();
    let ok_t = |t: &usize, tm: &usize| [16, 32].contains(t) && [1, 2, 4].contains(tm);
    let forced = *ENV.get_or_init(|| match moe::get().q8s.as_deref() {
        Some("0") => Some((None, None)),
        Some(v) => match num_list(Some(v)).as_deref() {
            Some([t, tm, t2, tm2, ..]) if ok_t(t, tm) && ok_t(t2, tm2) => {
                Some((Some((*t, *tm)), Some((*t2, *tm2))))
            }
            Some([t, tm, ..]) if ok_t(t, tm) => Some((Some((*t, *tm)), Some((*t, *tm)))),
            _ => None,
        },
        None => None,
    });
    let ok = (fmt == FMT_Q4K || fmt == FMT_Q5K) && q8_vec_ok(rb, stride) && k.is_multiple_of(256);
    if !ok {
        return None;
    }
    let short = k <= 512;
    match forced {
        Some((a, b)) => {
            if short {
                b
            } else {
                a
            }
        }
        None => Some((if typical <= 32 { 16 } else { 32 }, 1)),
    }
}

konyok_core::register!(LaunchRegistry, L);
