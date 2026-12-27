// SPDX-License-Identifier: Apache-2.0

//! Host twins of the CubeCL kernels' float order (see `kernels` module docs). Q8-mode GEMV is
//! `crate::cuda_emu::mmvq_row` itself; these cover F32-mode GEMV and both GEMM modes. Used by the
//! tests to check the kernels exactly on cube-cpu, and as the documentation of what they compute.

use super::CubeCodec;
use super::kernels::KIND_AFFINE2;
use crate::act::Q8Block;
use crate::cuda_emu::mmvq_nwarps;
use half::f16;

fn f16_le(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

/// `(d_w, codes)` of 32-value chunk `c` of a weight row (codes as signed integers: `code − 1` for
/// 2-bit, the i8 for Q8_0).
pub fn chunk(codec: CubeCodec, w: &[u8], c: usize) -> (f32, [i32; 32]) {
    let mut out = [0i32; 32];
    if codec.kind == KIND_AFFINE2 {
        let group = codec.group as usize;
        let (sub, bb) = (group / 32, 2 + group / 4);
        let blk = (c / sub) * bb;
        let off = blk + 2 + 8 * (c % sub);
        for (j, o) in out.iter_mut().enumerate() {
            *o = i32::from((w[off + j / 4] >> (2 * (j % 4))) & 3) - 1;
        }
        (f16_le(w, blk), out)
    } else {
        let blk = c * 34;
        for (j, o) in out.iter_mut().enumerate() {
            *o = i32::from(w[blk + 2 + j] as i8);
        }
        (f16_le(w, blk), out)
    }
}

/// F32-mode GEMV of one row and one token, in the kernel's MMVQ thread order.
pub fn gemv_f32_row(codec: CubeCodec, w: &[u8], x: &[f32], batch_tokens: usize) -> f32 {
    let nthreads = 32 * mmvq_nwarps(batch_tokens);
    let unit = if codec.kind == KIND_AFFINE2 { 32 } else { 8 };
    let units = x.len() / unit;
    let mut tmp = vec![0.0f32; nthreads];
    for (tid, t) in tmp.iter_mut().enumerate() {
        let mut u = tid;
        while u < units {
            let e0 = u * unit;
            let (dw, codes) = chunk(codec, w, e0 / 32);
            for e in e0..e0 + unit {
                *t = (codes[e % 32] as f32 * dw).mul_add(x[e], *t);
            }
            u += nthreads;
        }
    }
    let lanes: [f32; 32] = std::array::from_fn(|l| {
        let mut v = tmp[l];
        for wp in 1..nthreads / 32 {
            v += tmp[32 * wp + l];
        }
        v
    });
    crate::act::xor_butterfly_sum(&lanes)
}

/// Q8-mode GEMM of one row and one token: chunks in order, `acc = fma(d_w·d_a, isum, acc)`.
pub fn gemm_q8_row(codec: CubeCodec, w: &[u8], a: &[Q8Block]) -> f32 {
    let mut acc = 0.0f32;
    for (c, y) in a.iter().enumerate() {
        let (dw, codes) = chunk(codec, w, c);
        let isum: i32 = codes
            .iter()
            .zip(&y.qs)
            .map(|(&w, &q)| w * i32::from(q))
            .sum();
        acc = (dw * y.d).mul_add(isum as f32, acc);
    }
    acc
}

/// F32-mode GEMM of one row and one token: `acc = fma(w, x, acc)` along K.
pub fn gemm_f32_row(codec: CubeCodec, w: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (c, xc) in x.as_chunks::<32>().0.iter().enumerate() {
        let (dw, codes) = chunk(codec, w, c);
        for (q, &xv) in codes.iter().zip(xc) {
            acc = (*q as f32 * dw).mul_add(xv, acc);
        }
    }
    acc
}
