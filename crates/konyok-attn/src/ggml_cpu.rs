// SPDX-License-Identifier: Apache-2.0

//! `attn_ggml_cpu`: llama.cpp-hh's CPU flash attention (`ggml_compute_forward_flash_attn_ext_f16`,
//! `ggml/src/ggml-cpu/ops.cpp`) with F16 K/V — the `GgmlCpu` numerics profile's attention.
//!
//! K and V are rounded to F16 (the KV cache stores F16, `-ctk f16 -ctv f16`); masked keys are the
//! `−inf` entries of ggml's F16 mask. ggml picks one of three paths per op call, emulated here per
//! query row (every path is row-independent):
//!
//! * **tiled** (`seq_q ≥ GGML_FA_TILE_Q = 64` and `head_dim % 8 == 0`): Q stays F32; per KV tile of
//!   64 keys, `KQ = simd_gemm(Q, Kᵀ)` (one FMA chain over `head_dim` per score, from 0), `·scale`,
//!   `+mask`; `Mnew = max(M, tile max)`, rescale `VKQ`/`S` by `expf(M − Mnew)` when it grew,
//!   `S += ggml_vec_soft_max_f32(64, KQ, Mnew)` (8-lane `ggml_v_expf`, f64 sum), then
//!   `VKQ += simd_gemm(KQ, V)` (one FMA chain over the tile's keys per output element); fully masked
//!   tiles are skipped; finally `VKQ · (1/S)`.
//! * **one_chunk** (the other cases): Q converted to F16 (`q_to_vec_dot`), per visible key
//!   `s = ggml_vec_dot_f16(K, Q)·scale`, online softmax with libm `expf`, the accumulator `VKQ16` kept
//!   in F16 (`ggml_vec_scale_f16` / `ggml_vec_mad_f16` round after every key), `S = S·ms + vs`.
//! * **split-KV decode** (`seq_q == 1`, `seq_k ≥ 512`): the keys are cut into `n_threads` chunks of
//!   `ceil(seq_k / n_threads)`, each runs one_chunk to a partial `(M, S, VKQ)`, then
//!   `ggml_flash_attn_ext_reduce_partials` merges them. With one thread this equals one_chunk.
//!
//! `n_threads` is the oracle's `-t` (environment `KONYOK_GGML_THREADS`, default 1); it only matters for
//! split-KV decode. Scalar `a·b + c` expressions in ggml's C may be contracted to FMA by the compiler
//! (`-ffp-contract=fast`); this module fuses `S·ms + vs` and, in the split-KV reduce,
//! `VKQ·scale_old + VKQ_chunk·scale_new` / `S·scale_old + S_chunk·scale_new` (first product fused) —
//! the choices of the pinned L2 golden build (gcc 13, `-mtune=generic`): with them bonsai's greedy
//! decode past 256 cached tokens is bit-identical to the fork's (task bonsai, 11-05: the unfused
//! reduce flipped json-data's step 31). Batches (`batch > 1`) run as independent sequences (ggml `ne3 == 1` per op).

use crate::host_slices::{SliceAttention, SliceCall};
use crate::{AttnShape, MaskSpec};
use half::f16;
use konyok_core::{Plugin, Result};
use konyok_ops::ggml::{fp16, vec_dot_f16, vec_mad_f16, vec_scale_f16, vec_soft_max};
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_REFERENCE};
use konyok_ops::numerics::NumericsProfile;
use rayon::prelude::*;

/// `GGML_FA_TILE_Q`.
pub const TILE_Q: usize = 64;
/// `GGML_FA_TILE_KV`.
pub const TILE_KV: usize = 64;
/// `nek1` from which single-query decode takes the split-KV path.
pub const SPLIT_KV_MIN: usize = 512;

/// The oracle's thread count for split-KV decode (`KONYOK_GGML_THREADS`, default 1).
pub fn ggml_threads() -> usize {
    crate::knobs::bench::get().ggml_threads
}

/// Which ggml path a call of this shape takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaPath {
    Tiled,
    OneChunk,
    SplitKv { chunks: usize },
}

/// ggml's path choice (`ggml_compute_forward_flash_attn_ext_f16`), for F32 Q and F16 K/V.
pub fn fa_path(seq_q: usize, seq_k: usize, head_dim: usize, n_threads: usize) -> FaPath {
    if seq_q == 1 && seq_k >= SPLIT_KV_MIN {
        FaPath::SplitKv {
            chunks: n_threads.max(1),
        }
    } else if seq_q >= TILE_Q && head_dim.is_multiple_of(konyok_ops::ggml::LANES) {
        FaPath::Tiled
    } else {
        FaPath::OneChunk
    }
}

/// Partial result of one query row over a key range (ggml's `partials`: `M`, `S`, `VKQ`).
struct Partial {
    m: f32,
    s: f32,
    vkq: Vec<f32>,
}

/// One sequence's K/V rows of one KV head (`[n_keys, d]`), with the softmax scale.
struct SeqKv<'a, T> {
    k: &'a [T],
    v: &'a [T],
    d: usize,
    scale: f32,
}

/// one_chunk over the keys `keys` of one row (`visible(j)` = the mask).
fn one_chunk(
    q16: &[f16],
    kv: &SeqKv<'_, f16>,
    keys: std::ops::Range<usize>,
    visible: impl Fn(usize) -> bool,
) -> Partial {
    let (k16, v16, d, scale) = (kv.k, kv.v, kv.d, kv.scale);
    let mut s_sum = 0.0f32;
    let mut m = f32::NEG_INFINITY;
    let mut acc = vec![fp16(0.0); d];
    for ic in keys {
        if !visible(ic) {
            continue;
        }
        let s = vec_dot_f16(&k16[ic * d..(ic + 1) * d], q16) * scale;
        let m_old = m;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if s > m {
            m = s;
            ms = (m_old - m).exp();
            vec_scale_f16(&mut acc, ms);
        } else {
            vs = (s - m).exp();
        }
        vec_mad_f16(&mut acc, &v16[ic * d..(ic + 1) * d], vs);
        s_sum = s_sum.mul_add(ms, vs);
    }
    Partial {
        m,
        s: s_sum,
        vkq: acc.iter().map(|h| h.to_f32()).collect(),
    }
}

/// The tiled path for one row; `k32`/`v32` are the F16-rounded keys/values as f32. A tile whose
/// every entry is masked is skipped.
fn tiled_row(q: &[f32], kv: &SeqKv<'_, f32>, n_keys: usize, (lo, hi): (usize, usize)) -> Vec<f32> {
    let (k32, v32, d, scale) = (kv.k, kv.v, kv.d, kv.scale);
    let mut s_sum = 0.0f32;
    let mut m = f32::NEG_INFINITY;
    let mut vkq = vec![0.0f32; d];
    let mut kq = [0.0f32; TILE_KV];
    let mut ic = 0;
    while ic < n_keys {
        let kv_tile = TILE_KV.min(n_keys - ic);
        if hi <= ic || lo >= ic + kv_tile || lo >= hi {
            ic += TILE_KV;
            continue;
        }
        for (tk, slot) in kq.iter_mut().enumerate() {
            let j = ic + tk;
            *slot = if tk < kv_tile && j >= lo && j < hi {
                let kr = &k32[j * d..(j + 1) * d];
                let mut acc = 0.0f32;
                for (&kk, &qq) in kr.iter().zip(q) {
                    acc = kk.mul_add(qq, acc);
                }
                acc * scale
            } else {
                f32::NEG_INFINITY
            };
        }
        let tile_max = kq.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let m_new = m.max(tile_max);
        if m_new > m {
            let ms = (m - m_new).exp();
            for x in vkq.iter_mut() {
                *x *= ms;
            }
            s_sum *= ms;
        }
        m = m_new;
        let row = kq;
        s_sum = (f64::from(s_sum) + vec_soft_max(&mut kq, &row, m_new)) as f32;
        for tk in 0..kv_tile {
            let w = kq[tk];
            let vr = &v32[(ic + tk) * d..(ic + tk + 1) * d];
            for (acc, &vv) in vkq.iter_mut().zip(vr) {
                *acc = vv.mul_add(w, *acc);
            }
        }
        ic += TILE_KV;
    }
    let inv = if s_sum == 0.0 { 0.0 } else { 1.0 / s_sum };
    vkq.iter().map(|x| x * inv).collect()
}

/// ggml's CPU flash attention on host slices (`q` f32, `k`/`v` f32 values rounded to F16 here).
pub fn flash_attn_ext_host(
    shape: &AttnShape,
    scale: f32,
    mask: &MaskSpec,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_threads: usize,
) -> Result<Vec<f32>> {
    crate::check_host_lens(shape, q, k, v)?;
    let AttnShape {
        batch,
        n_head,
        n_head_kv,
        seq_q,
        seq_k,
        head_dim: d,
        q_offset,
    } = *shape;
    let group = n_head / n_head_kv;
    let k16: Vec<f16> = k.iter().map(|&x| fp16(x)).collect();
    let v16: Vec<f16> = v.iter().map(|&x| fp16(x)).collect();
    let path = fa_path(seq_q, seq_k, d, n_threads);
    let (k32, v32): (Vec<f32>, Vec<f32>) = if path == FaPath::Tiled {
        (
            k16.iter().map(|h| h.to_f32()).collect(),
            v16.iter().map(|h| h.to_f32()).collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut out = vec![0.0f32; batch * n_head * seq_q * d];
    out.par_chunks_mut(d).enumerate().for_each(|(row, o)| {
        let i = row % seq_q;
        let h = (row / seq_q) % n_head;
        let b = row / (seq_q * n_head);
        let kv0 = (b * n_head_kv + h / group) * seq_k * d;
        let qr = &q[row * d..(row + 1) * d];
        let (lo, hi) = mask.key_range(b, q_offset + i, seq_k);
        let visible = |j: usize| j >= lo && j < hi;
        let kv16 = SeqKv {
            k: &k16[kv0..kv0 + seq_k * d],
            v: &v16[kv0..kv0 + seq_k * d],
            d,
            scale,
        };
        match path {
            FaPath::Tiled => {
                let kv = SeqKv {
                    k: &k32[kv0..kv0 + seq_k * d],
                    v: &v32[kv0..kv0 + seq_k * d],
                    d,
                    scale,
                };
                let r = tiled_row(qr, &kv, seq_k, (lo, hi));
                o.copy_from_slice(&r);
            }
            FaPath::OneChunk => {
                let q16: Vec<f16> = qr.iter().map(|&x| fp16(x)).collect();
                let p = one_chunk(&q16, &kv16, 0..seq_k, visible);
                let inv = if p.s == 0.0 { 0.0 } else { 1.0 / p.s };
                for (oo, x) in o.iter_mut().zip(&p.vkq) {
                    *oo = x * inv;
                }
            }
            FaPath::SplitKv { chunks } => {
                let q16: Vec<f16> = qr.iter().map(|&x| fp16(x)).collect();
                let chunk = seq_k.div_ceil(chunks);
                let mut m_f = f32::NEG_INFINITY;
                let mut s_f = 0.0f32;
                let mut acc = vec![0.0f32; d];
                for c in 0..chunks {
                    let c0 = c * chunk;
                    if c0 >= seq_k {
                        continue;
                    }
                    let p = one_chunk(&q16, &kv16, c0..(c0 + chunk).min(seq_k), visible);
                    if p.s == 0.0 {
                        continue;
                    }
                    let m_new = m_f.max(p.m);
                    let so = (m_f - m_new).exp();
                    let sn = (p.m - m_new).exp();
                    for (a, &x) in acc.iter_mut().zip(&p.vkq) {
                        *a = a.mul_add(so, x * sn);
                    }
                    s_f = s_f.mul_add(so, p.s * sn);
                    m_f = m_new;
                }
                let inv = if s_f != 0.0 { 1.0 / s_f } else { 1.0 };
                for (oo, a) in o.iter_mut().zip(&acc) {
                    *oo = a * inv;
                }
            }
        }
    });
    Ok(out)
}

/// The `GgmlCpu` attention kernel plugin (see the module docs).
#[derive(Debug, Clone, Copy)]
pub struct GgmlCpuAttention;

impl Plugin for GgmlCpuAttention {
    fn id(&self) -> &'static str {
        "attn_ggml_cpu"
    }
    fn description(&self) -> &'static str {
        "llama.cpp-hh CPU flash attention emulation (F16 K/V, tiled / one-chunk / split-KV paths)"
    }
}

impl KernelPlugin for GgmlCpuAttention {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE + 1)
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile == NumericsProfile::GgmlCpu
    }
}

impl SliceAttention for GgmlCpuAttention {
    fn attend(&self, call: &SliceCall<'_>) -> Result<Vec<f32>> {
        flash_attn_ext_host(
            call.shape,
            call.scale,
            call.mask,
            call.query,
            call.key,
            call.value,
            ggml_threads(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::attention_host;
    use crate::testutil::data;

    fn shape(sq: usize, sk: usize, off: usize) -> AttnShape {
        AttnShape {
            batch: 1,
            n_head: 4,
            n_head_kv: 2,
            seq_q: sq,
            seq_k: sk,
            head_dim: 64,
            q_offset: off,
        }
    }

    /// `(ggml path, reference)`; the reference sees the F16-rounded K/V the ggml kernel stores.
    fn run(s: &AttnShape, mask: &MaskSpec, threads: usize) -> (Vec<f32>, Vec<f32>) {
        let q = data(s.n_head * s.seq_q * 64, 1);
        let k = data(s.n_head_kv * s.seq_k * 64, 2);
        let v = data(s.n_head_kv * s.seq_k * 64, 3);
        let r16 = |x: &[f32]| x.iter().map(|&a| fp16(a).to_f32()).collect::<Vec<_>>();
        let want = attention_host(s, 0.125, mask, &q, &r16(&k), &r16(&v)).unwrap();
        (
            flash_attn_ext_host(s, 0.125, mask, &q, &k, &v, threads).unwrap(),
            want,
        )
    }

    #[test]
    fn paths_are_chosen_like_ggml() {
        assert_eq!(fa_path(64, 64, 256, 1), FaPath::Tiled);
        assert_eq!(fa_path(63, 64, 256, 1), FaPath::OneChunk);
        assert_eq!(fa_path(1, 511, 256, 4), FaPath::OneChunk);
        assert_eq!(fa_path(1, 512, 256, 4), FaPath::SplitKv { chunks: 4 });
        assert_eq!(fa_path(64, 64, 12, 1), FaPath::OneChunk);
    }

    /// one_chunk rounds Q and the accumulator to F16, so it stays within ~1e-3 of the
    /// exactly-rounded result; the tiled path is closer.
    #[test]
    fn every_path_is_close_to_the_reference() {
        for (s, tol) in [
            (shape(5, 40, 35), 3e-3),
            (shape(70, 150, 80), 1e-5),
            (shape(1, 600, 599), 3e-3),
        ] {
            for threads in [1, 3] {
                let (got, want) = run(&s, &MaskSpec::causal(), threads);
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(worst < tol, "{s:?} threads {threads}: {worst}");
            }
        }
    }

    /// `one_chunk` is called directly on the row the one-thread split computes.
    #[test]
    fn single_thread_split_equals_one_chunk() {
        let s = shape(1, 520, 519);
        let (split, _) = run(&s, &MaskSpec::causal(), 1);
        let q = data(4 * 64, 1);
        let k = data(2 * 520 * 64, 2);
        let v = data(2 * 520 * 64, 3);
        let k16: Vec<f16> = k.iter().map(|&x| fp16(x)).collect();
        let v16: Vec<f16> = v.iter().map(|&x| fp16(x)).collect();
        let q16: Vec<f16> = q[..64].iter().map(|&x| fp16(x)).collect();
        let kv = SeqKv {
            k: &k16[..520 * 64],
            v: &v16[..520 * 64],
            d: 64,
            scale: 0.125,
        };
        let p = one_chunk(&q16, &kv, 0..520, |_| true);
        let direct: Vec<f32> = p.vkq.iter().map(|x| x * (1.0 / p.s)).collect();
        assert_eq!(&split[..64], &direct[..]);
    }

    #[test]
    fn padded_rows_are_zero() {
        let s = AttnShape {
            q_offset: 0,
            ..shape(3, 8, 0)
        };
        let m = MaskSpec::bidirectional().with_key_lengths(vec![0]);
        let (got, _) = run(&s, &m, 1);
        assert!(got.iter().all(|&x| x == 0.0));
    }
}
