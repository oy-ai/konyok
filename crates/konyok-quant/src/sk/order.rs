// SPDX-License-Identifier: Apache-2.0

//! Task M4-K06 (H): the host twins of the exact orders (sk/mod.rs docs) ← `q:order.rs:41–92`
//! (at `4c1df10`), over rows decoded with `QuantFormat::decode_block`. Accept `cargo test
//! --features konyok-backend/cube-cpu -p konyok-quant --test sk_exact -- twins`.
//!

use crate::cuda_emu::mmvq_nwarps;

/// One output of the exact GEMV: row `w` (k decoded values) against activations `x` (k values),
/// in the MMVQ order for a call of `tokens` rows (`nwarps` as `q:kernels.rs` picks it).
pub fn gemv_row(w: &[f32], x: &[f32], tokens: usize) -> f32 {
    let nthreads = 32 * mmvq_nwarps(tokens);
    let units = x.len() / 16;
    let mut tmp = vec![0.0f32; nthreads];
    for (tid, t) in tmp.iter_mut().enumerate() {
        let mut u = tid;
        while u < units {
            let e0 = u * 16;
            for e in e0..e0 + 16 {
                *t = w[e].mul_add(x[e], *t);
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

/// One output of the exact GEMM: one FMA per element along K in order.
pub fn gemm_row(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        acc = w[i].mul_add(xv, acc);
    }
    acc
}
