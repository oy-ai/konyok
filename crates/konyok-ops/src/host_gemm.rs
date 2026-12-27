// SPDX-License-Identifier: Apache-2.0

//! A BLIS-style f32 GEMM for x86-64 AVX2 + FMA: `C = X · W` with `X` `[m, k]` and `W` `[k, n]`
//! row-major — what a prefill-sized linear layer does on the CPU (`konyok_quant` dense weights).
//!
//! * `W` is packed into column panels of [`NR`] = 16 (`k` rows of 16 contiguous floats,
//!   zero-padded): once at load for a model's weights ([`pack`], [`matmul_packed`]), or per call
//!   ([`matmul_into`]; the copy is `k·n` against `m·k·n` FMAs, which matters for short inputs).
//! * The work is cut into tasks of [`MC`] rows × [`NC`] columns, taken in a cache-friendly order
//!   (groups of 8 x 4 tasks, see `Order`) by one worker per rayon thread; each task walks `k` in
//!   blocks of [`KC`] and, per panel, runs the [`MR`]×16 register tile: 6 rows × 2 vectors = 12
//!   `ymm` accumulators, per `k` step two panel loads, six broadcasts, twelve FMAs. A task owns its
//!   output block (a local buffer, copied into `C` at the end), so no output is shared.
//! * Every C element is the f32 FMA chain over `k` in order, block partial sums added in `k`
//!   order: the result does not depend on the thread count or the task split.
//!
//! Throughput (i9-10900KF, quiet): ~105 GFLOP/s on one core, ~380 on four — on a par with the `gemm`
//! crate single-threaded and 1.0-1.3x burn-flex's threaded matmul, whose internal split is what this
//! replaces. Other CPUs use `gemm` ([`super::host::matmul`]).
//!
//! Safety: the micro-kernel is a `#[target_feature(enable = "avx2,fma")]` function, called only
//! after runtime detection; its only `unsafe` operations are unaligned vector loads and stores
//! through pointers into `&[f32; 8]` / `&[f32; 16]` / `&mut [f32; 8]` (bounds shown per call).

use konyok_core::{Error, Result};
use rayon::prelude::*;
use std::arch::x86_64::{
    __m256, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps,
};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Rows of the register tile.
pub const MR: usize = 6;
/// Columns of the register tile (two AVX vectors).
pub const NR: usize = 16;
/// `k` block: a panel slice of `KC x 16` floats (16 KiB) stays in L1 across a task's row tiles.
pub const KC: usize = 256;
/// Rows per task (12 tiles; `MC x KC` of `X` = 72 KiB stays in L2).
pub const MC: usize = 72;
/// Columns per task (16 panels).
pub const NC: usize = 256;

/// Row tasks per group of [`Order`].
const GROUP_ROWS: usize = 8;
/// Column tasks per group of [`Order`].
const GROUP_COLS: usize = 4;

/// The order tasks are taken in: groups of [`GROUP_ROWS`] x [`GROUP_COLS`] tasks (576 rows x 1024
/// columns: ~2.4 MiB of `X` and, at `k` = 1024, 4 MiB of `W`, which stay in L3 together), the row
/// tasks of one column stripe consecutive inside a group (the threads running neighbouring tasks
/// read the same `W` stripe), groups row-major (one group row re-reads its `X` rows from cache).
/// Each `W` byte then comes from memory about `m / 576` times instead of once per 72-row task.
#[derive(Debug, Clone, Copy)]
struct Order {
    row_tasks: usize,
    col_tasks: usize,
}

impl Order {
    fn new(row_tasks: usize, col_tasks: usize) -> Order {
        Order {
            row_tasks,
            col_tasks,
        }
    }

    /// `(row task, column task)` of the `t`-th task taken.
    fn task(&self, t: usize) -> (usize, usize) {
        let band = GROUP_ROWS * self.col_tasks;
        let (g_row, rest) = (t / band, t % band);
        let r0 = g_row * GROUP_ROWS;
        let rows = GROUP_ROWS.min(self.row_tasks - r0);
        let per_group = rows * GROUP_COLS;
        let (g_col, inner) = (rest / per_group, rest % per_group);
        (r0 + inner % rows, g_col * GROUP_COLS + inner / rows)
    }
}

/// One panel row: 16 floats as two 8-float halves (one vector each), cache-line aligned so no
/// vector load splits a line.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(64))]
struct PanelRow([[f32; 8]; 2]);

const ZERO_ROW: PanelRow = PanelRow([[0.0; 8]; 2]);

/// Whether this CPU runs the AVX2 kernel.
pub fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[inline(always)]
fn load(v: &[f32; 8]) -> __m256 {
    // SAFETY: `v` is a reference to exactly 8 initialised f32, the 32 bytes an unaligned 256-bit
    unsafe { _mm256_loadu_ps(v.as_ptr()) }
}

/// Half `h` (0 or 1) of a 16-float panel row.
#[inline(always)]
fn load_half(v: &[f32; NR], h: usize) -> __m256 {
    let at = v.as_ptr().wrapping_add(8 * (h & 1));
    // SAFETY: `at` points at element 0 or 8 of a reference to 16 initialised f32, so the 8 floats
    unsafe { _mm256_loadu_ps(at) }
}

#[inline(always)]
fn store(dst: &mut [f32; 8], v: __m256) {
    // SAFETY: `dst` is a unique reference to exactly 8 f32, the 32 bytes an unaligned 256-bit
    unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) }
}

/// `k` step of a packed row tile: the 6 rows' values at one `k`, contiguous.
type ARow = [f32; MR];

/// `c[r] += Σ_kk a[kk][r] · panel[kk]` for the 6 rows of one register tile (`a`: the rows packed
/// `k`-major): 12 accumulators, per `k` step 2 panel loads, 6 broadcasts from one cache line and
/// 12 FMAs (written out: LLVM keeps every accumulator in a register).
#[target_feature(enable = "avx2,fma")]
fn tile6(a: &[ARow], panel: &[[f32; NR]], c: &mut [PanelRow; MR]) {
    let [c0, c1, c2, c3, c4, c5] = c;
    let (mut c00, mut c01) = (load(&c0.0[0]), load(&c0.0[1]));
    let (mut c10, mut c11) = (load(&c1.0[0]), load(&c1.0[1]));
    let (mut c20, mut c21) = (load(&c2.0[0]), load(&c2.0[1]));
    let (mut c30, mut c31) = (load(&c3.0[0]), load(&c3.0[1]));
    let (mut c40, mut c41) = (load(&c4.0[0]), load(&c4.0[1]));
    let (mut c50, mut c51) = (load(&c5.0[0]), load(&c5.0[1]));
    for (av, p) in a.iter().zip(panel) {
        let (b0, b1) = (load_half(p, 0), load_half(p, 1));
        let v = _mm256_set1_ps(av[0]);
        c00 = _mm256_fmadd_ps(v, b0, c00);
        c01 = _mm256_fmadd_ps(v, b1, c01);
        let v = _mm256_set1_ps(av[1]);
        c10 = _mm256_fmadd_ps(v, b0, c10);
        c11 = _mm256_fmadd_ps(v, b1, c11);
        let v = _mm256_set1_ps(av[2]);
        c20 = _mm256_fmadd_ps(v, b0, c20);
        c21 = _mm256_fmadd_ps(v, b1, c21);
        let v = _mm256_set1_ps(av[3]);
        c30 = _mm256_fmadd_ps(v, b0, c30);
        c31 = _mm256_fmadd_ps(v, b1, c31);
        let v = _mm256_set1_ps(av[4]);
        c40 = _mm256_fmadd_ps(v, b0, c40);
        c41 = _mm256_fmadd_ps(v, b1, c41);
        let v = _mm256_set1_ps(av[5]);
        c50 = _mm256_fmadd_ps(v, b0, c50);
        c51 = _mm256_fmadd_ps(v, b1, c51);
    }
    let [h00, h01] = &mut c0.0;
    store(h00, c00);
    store(h01, c01);
    let [h10, h11] = &mut c1.0;
    store(h10, c10);
    store(h11, c11);
    let [h20, h21] = &mut c2.0;
    store(h20, c20);
    store(h21, c21);
    let [h30, h31] = &mut c3.0;
    store(h30, c30);
    store(h31, c31);
    let [h40, h41] = &mut c4.0;
    store(h40, c40);
    store(h41, c41);
    let [h50, h51] = &mut c5.0;
    store(h50, c50);
    store(h51, c51);
}

/// One task: rows `i0..i0 + mr`, panels `p0..p0 + np`; returns the `[np, mr]` block of panel rows
/// (a tile's rows contiguous). Per `k` block the task's rows are packed into 6-row tiles (rows past
/// `mr` zero; their results land in a scratch tile and are dropped).
#[target_feature(enable = "avx2,fma")]
fn task(
    x: &[f32],
    k: usize,
    packed: &[[f32; NR]],
    i0: usize,
    mr: usize,
    p0: usize,
    np: usize,
) -> Vec<PanelRow> {
    let mut c = vec![ZERO_ROW; np * mr];
    let tiles = mr.div_ceil(MR);
    let mut apack = vec![[0.0f32; MR]; tiles * KC.min(k)];
    let mut k0 = 0;
    while k0 < k {
        let kc = KC.min(k - k0);
        let ap = &mut apack[..tiles * kc];
        for (t, tile_rows) in ap.chunks_exact_mut(kc).enumerate() {
            for r in 0..MR {
                let row = t * MR + r;
                if row < mr {
                    let s = (i0 + row) * k + k0;
                    for (dst, &v) in tile_rows.iter_mut().zip(&x[s..s + kc]) {
                        dst[r] = v;
                    }
                } else {
                    tile_rows.iter_mut().for_each(|dst| dst[r] = 0.0);
                }
            }
        }
        let ap = &apack[..tiles * kc];
        for p in 0..np {
            let base = (p0 + p) * k + k0;
            let pan = &packed[base..base + kc];
            let cp = &mut c[p * mr..(p + 1) * mr];
            for (t, a) in ap.chunks_exact(kc).enumerate() {
                let r = t * MR;
                let rows = MR.min(mr - r);
                if let Some(ct) = cp[r..].first_chunk_mut::<MR>() {
                    tile6(a, pan, ct);
                } else {
                    let mut scratch = [ZERO_ROW; MR];
                    scratch[..rows].copy_from_slice(&cp[r..r + rows]);
                    tile6(a, pan, &mut scratch);
                    cp[r..r + rows].copy_from_slice(&scratch[..rows]);
                }
            }
        }
        k0 += kc;
    }
    c
}

/// Floats of `w` `[k, n]` packed by [`pack`]: `ceil(n / 16)` panels of `k x 16`.
pub fn packed_len(k: usize, n: usize) -> usize {
    n.div_ceil(NR) * k * NR
}

/// Pack row-major `w` `[k, n]` into column panels: panel `p` = columns `16p..16p + 16`, `k` rows of
/// 16 contiguous floats (zero past `n`). Done once per weight at load (`qmatmul_dense` on Flex).
pub fn pack(w: &[f32], k: usize, n: usize) -> Result<Vec<f32>> {
    if w.len() != k * n {
        return Err(Error::InvalidInput(format!(
            "pack: {} values for [{k}, {n}]",
            w.len()
        )));
    }
    let mut packed = vec![0.0f32; packed_len(k, n)];
    if k == 0 || n == 0 {
        return Ok(packed);
    }
    packed
        .par_chunks_mut(k * NR)
        .enumerate()
        .for_each(|(p, pan)| {
            let j0 = p * NR;
            let width = NR.min(n - j0);
            for (kk, row) in pan.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                row[..width].copy_from_slice(&w[kk * n + j0..kk * n + j0 + width]);
            }
        });
    Ok(packed)
}

/// The inverse of [`pack`]: row-major `[k, n]`.
pub fn unpack(packed: &[f32], k: usize, n: usize) -> Result<Vec<f32>> {
    if packed.len() != packed_len(k, n) {
        return Err(Error::InvalidInput(format!(
            "unpack: {} values for packed [{k}, {n}]",
            packed.len()
        )));
    }
    let mut w = vec![0.0f32; k * n];
    for (kk, row) in w.chunks_exact_mut(n.max(1)).enumerate().take(k) {
        for (j, v) in row.iter_mut().enumerate() {
            *v = packed[((j / NR) * k + kk) * NR + j % NR];
        }
    }
    Ok(w)
}

/// `x · w` (`[m, k]` · `[k, n]`, row-major) into `out` `[m, n]`: [`pack`] then [`matmul_packed`].
pub fn matmul_into(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
    n: usize,
    out: &mut [f32],
) -> Result<()> {
    let packed = pack(w, k, n)?;
    matmul_packed(x, m, k, &packed, n, out)
}

/// `x · w` into `out` `[m, n]` with `w` already [`pack`]ed. Errors on wrong sizes or a CPU
/// without avx2 + fma ([`available`]).
pub fn matmul_packed(
    x: &[f32],
    m: usize,
    k: usize,
    packed: &[f32],
    n: usize,
    out: &mut [f32],
) -> Result<()> {
    if x.len() != m * k || packed.len() != packed_len(k, n) || out.len() != m * n {
        return Err(Error::InvalidInput(format!(
            "matmul: x {} / packed w {} / out {} values for [{m}, {k}] x [{k}, {n}]",
            x.len(),
            packed.len(),
            out.len()
        )));
    }
    if !available() {
        return Err(Error::Unsupported(
            "matmul: the AVX2 kernel needs avx2 + fma".into(),
        ));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let panels = n.div_ceil(NR);
    let (packed, _) = packed.as_chunks::<NR>();
    let panels_per_task = NC / NR;
    let col_tasks = panels.div_ceil(panels_per_task);
    let row_tasks = m.div_ceil(MC);
    let order = Order::new(row_tasks, col_tasks);
    let run = |t: usize| {
        let (rt, ct) = order.task(t);
        let (i0, p0) = (rt * MC, ct * panels_per_task);
        let mr = MC.min(m - i0);
        let np = panels_per_task.min(panels - p0);
        // SAFETY: `task` requires avx2 + fma, checked by `available()` above.
        (rt * col_tasks + ct, unsafe {
            task(x, k, packed, i0, mr, p0, np)
        })
    };
    let n_tasks = row_tasks * col_tasks;
    let next = AtomicUsize::new(0);
    let workers = rayon::current_num_threads().clamp(1, n_tasks);
    let done: Vec<(usize, Vec<PanelRow>)> = (0..workers)
        .into_par_iter()
        .flat_map_iter(|_| {
            let mut mine = Vec::new();
            loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= n_tasks {
                    break;
                }
                mine.push(run(t));
            }
            mine
        })
        .collect();
    let mut blocks: Vec<Vec<PanelRow>> = vec![Vec::new(); n_tasks];
    for (slot, blk) in done {
        blocks[slot] = blk;
    }
    out.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
        let (rt, r) = (i / MC, i % MC);
        let mr = MC.min(m - rt * MC);
        for ct in 0..col_tasks {
            let p0 = ct * panels_per_task;
            let np = panels_per_task.min(panels - p0);
            let blk = &blocks[rt * col_tasks + ct];
            for p in 0..np {
                let j0 = (p0 + p) * NR;
                let width = NR.min(n - j0);
                let src = &blk[p * mr + r];
                for j in 0..width {
                    row[j0 + j] = src.0[j / 8][j % 8];
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 22) as f32 - 2.0
            })
            .collect()
    }

    /// The task order visits every (row task, column task) exactly once, for full and short groups.
    #[test]
    fn order_is_a_permutation() {
        for (rows, cols) in [(1, 1), (8, 4), (36, 11), (3, 2), (17, 9), (9, 1), (1, 13)] {
            let o = Order::new(rows, cols);
            let mut seen = vec![false; rows * cols];
            for t in 0..rows * cols {
                let (r, c) = o.task(t);
                assert!(r < rows && c < cols, "{rows}x{cols} task {t}: ({r}, {c})");
                assert!(!seen[r * cols + c], "{rows}x{cols}: ({r}, {c}) twice");
                seen[r * cols + c] = true;
            }
        }
    }

    /// Every tail: rows not a multiple of 6 or of a task, columns not a multiple of 16 or of a
    /// task, `k` across several blocks and not a multiple of 8; and the same result on 1 and 3
    /// threads (the order of the sums does not depend on the split).
    #[test]
    fn matches_f64_on_every_tail_and_any_thread_count() {
        if !available() {
            eprintln!("skipped: no avx2 + fma");
            return;
        }
        for (m, k, n) in [
            (1, 1, 1),
            (5, 7, 15),
            (6, 8, 16),
            (73, 257, 17),
            (150, 600, 290),
            (7, 1030, 33),
        ] {
            let x = data(m * k, 1);
            let w = data(k * n, 2);
            let mut out = vec![f32::NAN; m * n];
            matmul_into(&x, m, k, &w, n, &mut out).unwrap();
            for i in 0..m {
                for j in 0..n {
                    let want: f64 = (0..k)
                        .map(|t| f64::from(x[i * k + t]) * f64::from(w[t * n + j]))
                        .sum();
                    let g = f64::from(out[i * n + j]);
                    assert!(
                        (g - want).abs() <= 1e-5 * (k as f64).sqrt() * want.abs().max(4.0),
                        "{m}x{k}x{n} [{i},{j}]: {g} vs {want}"
                    );
                }
            }
            for threads in [1, 3] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut again = vec![0.0; m * n];
                pool.install(|| matmul_into(&x, m, k, &w, n, &mut again).unwrap());
                assert_eq!(again, out, "{m}x{k}x{n} on {threads} threads");
            }
        }
        let mut out = vec![0.0; 4];
        assert!(matmul_into(&[0.0; 3], 2, 2, &[0.0; 4], 2, &mut out).is_err());
        assert!(matmul_packed(&[0.0; 4], 2, 2, &[0.0; 4], 2, &mut out).is_err());
        let (k, n) = (37, 41);
        let w = data(k * n, 5);
        let p = pack(&w, k, n).unwrap();
        assert_eq!(p.len(), packed_len(k, n));
        assert_eq!(unpack(&p, k, n).unwrap(), w);
        let x = data(9 * k, 6);
        let (mut a, mut b) = (vec![0.0; 9 * n], vec![0.0; 9 * n]);
        matmul_into(&x, 9, k, &w, n, &mut a).unwrap();
        matmul_packed(&x, 9, k, &p, n, &mut b).unwrap();
        assert_eq!(a, b);
    }
}
