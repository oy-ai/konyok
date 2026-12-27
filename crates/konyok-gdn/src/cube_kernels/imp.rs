// SPDX-License-Identifier: Apache-2.0

//! The kernels, the burn backend extension and the plugins (see the parent module docs).

use crate::{
    CHUNK, DecodeGates, GdnDecodeInputs, GdnDecodeOut, GdnGates, GdnInputs, GdnKernel, GdnRegistry,
    GdnShape, ShortConvKernel, ShortConvRegistry, validate_conv, validate_gdn,
};
use burn::backend::Backend;
use burn::backend::tensor::FloatTensor;
use burn::backend::{Dispatch, DispatchDevice};
use burn::tensor::{DType, Shape, Tensor as BTensor};
use konyok_backend::burn_cubecl::CubeBackend;
use konyok_backend::burn_cubecl::kernel::into_contiguous;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::cubecl;
use konyok_backend::kernel_output;
use konyok_core::{Error, Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_CUBE};
use konyok_ops::unit_threads::logical_threads;

use cubecl::calculate_cube_count_elemwise;
use cubecl::prelude::*;

/// `beta = sigmoid(beta_raw)`, `g = a * softplus(alpha + dt_bias)` (the fork's raw gates).
#[cube]
fn raw_gates<E: Float>(alpha: E, beta: E, dt_bias: E, a: E) -> (E, E) {
    let one = E::new(1.0_f32);
    let b = one / (one + E::exp(-beta));
    let x = alpha + dt_bias;
    let mut sp = x;
    if x <= E::new(20.0_f32) {
        sp = E::ln(one + E::exp(x));
    }
    (a * sp, b)
}

/// `dot(m, x[off..off + d])` in ggml's AVX2 order: 4 accumulators × 8 lanes (`acc[8*j + l]`),
/// `(acc0 + acc2) + (acc1 + acc3)` per lane, low + high halves, then two pairwise adds; leftovers
/// (`d % 32`) by FMA.
#[cube]
fn dot_ggml<E: Float>(m: &Array<E>, x: &Tensor<E>, off: usize, #[comptime] d: usize) -> E {
    let mut acc = Array::<E>::new(32usize);
    #[unroll]
    for l in 0..32 {
        acc[l] = E::new(0.0_f32);
    }
    let blocks = d / 32;
    for bl in 0..blocks {
        for l in 0..32 {
            let i = bl * 32 + l;
            acc[l] = fma(m[i], x[off + i], acc[l]);
        }
    }
    let mut v = Array::<E>::new(8usize);
    #[unroll]
    for l in 0..8 {
        v[l] = (acc[l] + acc[16 + l]) + (acc[8 + l] + acc[24 + l]);
    }
    let t0 = v[0] + v[4];
    let t1 = v[1] + v[5];
    let t2 = v[2] + v[6];
    let t3 = v[3] + v[7];
    let mut sum = (t0 + t1) + (t2 + t3);
    for i in blocks * 32..d {
        sum = fma(m[i], x[off + i], sum);
    }
    sum
}

/// Token-by-token GDN. Cube `(head * row_blocks + row_block, sequence)`, `rows` units, unit = state
/// row `j`. No cube barriers: every unit reads the token's `q`, `k` itself (the same addresses for
/// the whole cube: one cache line broadcast on GPUs; no spinning barrier on the CPU runtime, which
/// runs one OS worker per unit). All tensors contiguous in the crate's layouts.
#[cube(launch)]
fn gdn_step_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    v: &Tensor<E>,
    g: &Tensor<E>,
    beta: &Tensor<E>,
    dt_bias: &Tensor<E>,
    a: &Tensor<E>,
    state: &Tensor<E>,
    out: &mut Tensor<E>,
    new_state: &mut Tensor<E>,
    seq: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    raw: u32,
    scale: f32,
    #[comptime] d: usize,
    #[comptime] rows: usize,
    #[define(E)] _dtype: ElemType,
) {
    let row_blocks = d / rows;
    let h = CUBE_POS_X as usize / row_blocks;
    let rb = CUBE_POS_X as usize % row_blocks;
    let b = CUBE_POS_Y as usize;
    let j = rb * rows + UNIT_POS_X as usize;
    let seq = seq as usize;
    let hk = n_k_heads as usize;
    let hv = n_v_heads as usize;
    let hq = h % hk;
    let scale_e = E::cast_from(scale);

    let row_off = ((b * hv + h) * d + j) * d;
    let mut m = Array::<E>::new(d);
    for i in 0..d {
        m[i] = state[row_off + i];
    }
    let mut db = E::new(0.0_f32);
    let mut aa = E::new(0.0_f32);
    if raw == 1 {
        db = dt_bias[h];
        aa = a[h];
    }

    for t in 0..seq {
        let qk_off = ((b * seq + t) * hk + hq) * d;
        let gi = (b * seq + t) * hv + h;
        let mut gv = g[gi];
        let mut bv = beta[gi];
        if raw == 1 {
            let (g2, b2) = raw_gates::<E>(gv, bv, db, aa);
            gv = g2;
            bv = b2;
        }
        let decay = E::exp(gv);
        for i in 0..d {
            m[i] *= decay;
        }
        let v_off = ((b * seq + t) * hv + h) * d;
        let s = dot_ggml::<E>(&m, k, qk_off, d);
        let delta = (v[v_off + j] - s) * bv;
        for i in 0..d {
            m[i] = fma(k[qk_off + i], delta, m[i]);
        }
        let o = dot_ggml::<E>(&m, q, qk_off, d);
        out[v_off + j] = o * scale_e;
    }
    for i in 0..d {
        new_state[row_off + i] = m[i];
    }
}

/// The sum of one value per lane of a 32-lane plane in [`dot_ggml`]'s order, on every lane. Lane
/// `l` holds accumulator `acc[l]`; xor 16 then 8 give `v[l % 8]`, i.e. `(acc[l] + acc[16 + l]) +
/// (acc[8 + l] + acc[24 + l])`; xor 4 gives `t[l % 4] = v[l] + v[l + 4]`; xor 1 then 2 give
/// `(t0 + t1) + (t2 + t3)`. IEEE addition is commutative, so partner lanes compute the same bits
/// and every lane ends with the identical sum (host test `ggml::tests::lane_sum_matches_dot_ggml`).
#[cube]
fn lane_sum_ggml<E: Float>(acc: E) -> E {
    let s = acc + plane_shuffle_xor(acc, 16u32);
    let s = s + plane_shuffle_xor(s, 8u32);
    let s = s + plane_shuffle_xor(s, 4u32);
    let s = s + plane_shuffle_xor(s, 1u32);
    s + plane_shuffle_xor(s, 2u32)
}

/// [`lane_sum_ggml`] of four rows at once: lane `l` holds row `r`'s accumulator in `a_r`, and
/// ends with row `l / 8`'s sum (the lanes `8r .. 8r + 8`). The xor-16 level sends the two rows a
/// half does not keep (lanes 0..16 keep rows 0, 1, lanes 16..32 rows 2, 3), the xor-8 level the
/// row a quarter does not keep, then xor 4, 1, 2 within the 8 lanes: every addition is the one
/// `lane_sum_ggml` makes for that row on that lane (own value + partner's, which IEEE
/// commutativity makes the partner's sum too), so each row's sum has the same bits, with 7
/// shuffles for the four rows instead of 20.
#[cube]
fn lane_sum4_ggml<E: Float>(a0: E, a1: E, a2: E, a3: E, lane: u32) -> E {
    let hi = (lane & 16u32) != 0u32;
    let mut sx = a2;
    let mut sy = a3;
    let mut kx = a0;
    let mut ky = a1;
    if hi {
        sx = a0;
        sy = a1;
        kx = a2;
        ky = a3;
    }
    let x = kx + plane_shuffle_xor(sx, 16u32);
    let y = ky + plane_shuffle_xor(sy, 16u32);
    let q = (lane & 8u32) != 0u32;
    let mut send = y;
    let mut keep = x;
    if q {
        send = x;
        keep = y;
    }
    let s = keep + plane_shuffle_xor(send, 8u32);
    let s = s + plane_shuffle_xor(s, 4u32);
    let s = s + plane_shuffle_xor(s, 1u32);
    s + plane_shuffle_xor(s, 2u32)
}

/// [`lane_sum4_ggml`] for eight rows (`a[r]`): the xor-16, -8 and -4 levels each send the half
/// of the remaining rows a lane does not keep; lane `l` ends with row `l / 4`'s sum, the same
/// bits as [`lane_sum_ggml`] of that row (9 shuffles for the eight rows instead of 40).
#[cube]
fn lane_sum8_ggml<E: Float>(a: &Array<E>, lane: u32) -> E {
    let hi = (lane & 16u32) != 0u32;
    let mut k4 = Array::<E>::new(4usize);
    #[unroll]
    for i in 0..4usize {
        let mut snd = a[4 + i];
        let mut kp = a[i];
        if hi {
            snd = a[i];
            kp = a[4 + i];
        }
        k4[i] = kp + plane_shuffle_xor(snd, 16u32);
    }
    let h8 = (lane & 8u32) != 0u32;
    let mut k2 = Array::<E>::new(2usize);
    #[unroll]
    for i in 0..2usize {
        let mut snd = k4[2 + i];
        let mut kp = k4[i];
        if h8 {
            snd = k4[i];
            kp = k4[2 + i];
        }
        k2[i] = kp + plane_shuffle_xor(snd, 8u32);
    }
    let h4 = (lane & 4u32) != 0u32;
    let mut snd = k2[1];
    let mut kp = k2[0];
    if h4 {
        snd = k2[0];
        kp = k2[1];
    }
    let s = kp + plane_shuffle_xor(snd, 4u32);
    let s = s + plane_shuffle_xor(s, 1u32);
    s + plane_shuffle_xor(s, 2u32)
}

/// [`lane_sum_ggml`] where a unit holds four consecutive virtual lanes `4p + i` of a row (`a[i]`,
/// unit `p < 8` of the row's 8 lanes), as a reduce-scatter: after the xor-16 level (`p ^ 4`) unit
/// `p` keeps the sums of virtual lanes `i = 2·p₂ + {0, 1}` and its partner the other two, after
/// xor 8 (`p ^ 2`) only `i = 2·p₂ + p₁`, after xor 4 (`p ^ 1`) that lane's sum over every `p`; the
/// in-lane levels xor 1 and xor 2 are then the shuffles `p ^ 2` and `p ^ 4`. Every add pairs the
/// two values [`lane_sum_ggml`] pairs on that virtual lane (IEEE addition is commutative), so every
/// unit of the row ends with the same bits, with 6 shuffles per 4 rows instead of 20.
#[cube]
fn lane_sum_quad<E: Float>(a: &Array<E>, p: u32) -> E {
    let high = (p & 4u32) != 0u32;
    let mut send_even = a[2];
    let mut send_odd = a[3];
    let mut keep_even = a[0];
    let mut keep_odd = a[1];
    if high {
        send_even = a[0];
        send_odd = a[1];
        keep_even = a[2];
        keep_odd = a[3];
    }
    let even = keep_even + plane_shuffle_xor(send_even, 4u32);
    let odd = keep_odd + plane_shuffle_xor(send_odd, 4u32);
    let mut send = odd;
    let mut keep = even;
    if (p & 2u32) != 0u32 {
        send = even;
        keep = odd;
    }
    let c = keep + plane_shuffle_xor(send, 2u32);
    let s = c + plane_shuffle_xor(c, 1u32);
    let s = s + plane_shuffle_xor(s, 2u32);
    s + plane_shuffle_xor(s, 4u32)
}

/// The sum over a row's 32 virtual lanes in [`dot_ggml`]'s order when unit `unit` of the row holds
/// `lanes_per_unit` of them (`partial_sums[i]`, virtual lane `lanes_per_unit · unit + i`):
/// [`lane_sum_ggml`] for one lane per unit, [`lane_sum_quad`] for four.
#[cube]
fn lane_sum_virtual<E: Float>(
    partial_sums: &Array<E>,
    unit: u32,
    #[comptime] lanes_per_unit: usize,
) -> E {
    if comptime![lanes_per_unit == 4] {
        lane_sum_quad::<E>(partial_sums, unit)
    } else {
        lane_sum_ggml::<E>(partial_sums[0])
    }
}

/// Register `c · lanes + i` of `target` = `source[offset + 32 c + i]` (`c < chunks`, `i < lanes`):
/// a unit's `lanes` consecutive virtual lanes of every 32-wide chunk of a row.
#[cube]
fn load_lanes<E: Float>(
    source: &Tensor<E>,
    offset: usize,
    target: &mut Array<E>,
    #[comptime] chunks: usize,
    #[comptime] lanes: usize,
) {
    #[unroll]
    for c in 0..chunks {
        #[unroll]
        for i in 0..lanes {
            target[c * lanes + i] = source[offset + c * 32 + i];
        }
    }
}

/// The decay `exp(g)` and beta of a token from its gate inputs (`raw == 1`: through
/// [`raw_gates`]).
#[cube]
fn decay_beta<E: Float>(gate: E, beta: E, raw: u32, bias: E, a: E) -> (E, E) {
    let mut log_decay = gate;
    let mut beta_out = beta;
    if raw == 1 {
        let (gate_act, beta_act) = raw_gates::<E>(gate, beta, bias, a);
        log_decay = gate_act;
        beta_out = beta_act;
    }
    (E::exp(log_decay), beta_out)
}

/// One half of a token's step on a unit's registers: `update` false: `m *= factor` (the decay);
/// true: `m += keys · factor` (FMA, the delta). Then `partial[i]` = the FMA sum of `m · other` over
/// virtual lane `i`'s registers in register order (`other` = `keys` for the decay half, `queries`
/// for the update half).
#[cube]
fn step_dot<E: Float>(
    m: &mut Array<E>,
    keys: &Array<E>,
    other: &Array<E>,
    factor: E,
    partial: &mut Array<E>,
    #[comptime] update: bool,
    #[comptime] regs: usize,
    #[comptime] lanes: usize,
) {
    #[unroll]
    for i in 0..lanes {
        partial[i] = E::new(0.0_f32);
    }
    #[unroll]
    for r in 0..regs {
        if comptime![update] {
            m[r] = fma(keys[r], factor, m[r]);
        } else {
            m[r] *= factor;
        }
        partial[r % lanes] = fma(m[r], other[r], partial[r % lanes]);
    }
}

/// [`gdn_step_kernel`] with one 32-lane plane per `lanes` state rows (runtimes whose plane is
/// exactly 32 lanes, `d % 32 == 0`): cube `(head * row_blocks + row_block, sequence)` of `32 x
/// planes` units, `rows = lanes · planes` rows per cube. A row's virtual lane `l` keeps `M[j][32 c +
/// l]` for `c < d / 32` in registers (`chunks` = `d / 32`, unrolled); unit `p` of the row's
/// `32 / lanes` units holds the `lanes` consecutive virtual lanes from `lanes · p`, so `lanes = 1`
/// is one unit per virtual lane and `lanes = 4` reduces with [`lane_sum_quad`] (fewer shuffles,
/// gate evaluations and index math per row). Same float operations in the same order as
/// [`gdn_step_kernel`] (decay multiply, FMA lane accumulators in `c` order, `dot_ggml`'s tree, FMA
/// update), so the bits are the same for every schedule. `gates > 0`: the cube evaluates the decay
/// `exp(g)` and beta of `gates` tokens at a time into shared memory (once per token, not once per
/// row); `0`: every unit evaluates its own. Token `t + 1`'s q, k, v (and own gates) are loaded
/// while token `t` computes: the loads do not depend on the state, so their latency hides behind
/// the step.
#[cube(launch)]
fn gdn_step_warp_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    v: &Tensor<E>,
    g: &Tensor<E>,
    beta: &Tensor<E>,
    dt_bias: &Tensor<E>,
    a: &Tensor<E>,
    state: &Tensor<E>,
    out: &mut Tensor<E>,
    new_state: &mut Tensor<E>,
    seq: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    raw: u32,
    scale: f32,
    #[comptime] d: usize,
    #[comptime] rows: usize,
    #[comptime] chunks: usize,
    #[comptime] lanes: usize,
    #[comptime] gates: usize,
    #[define(E)] _dtype: ElemType,
) {
    let per_row = comptime![32 / lanes];
    let units = comptime![32 * rows / lanes];
    let regs = comptime![chunks * lanes];
    let row_blocks = d / rows;
    let h = CUBE_POS_X as usize / row_blocks;
    let rb = CUBE_POS_X as usize % row_blocks;
    let b = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let p = lane % per_row;
    let tid = UNIT_POS_Y as usize * 32 + lane;
    let j = rb * rows + UNIT_POS_Y as usize * lanes + lane / per_row;
    let seq = seq as usize;
    let hk = n_k_heads as usize;
    let hv = n_v_heads as usize;
    let hq = h % hk;
    let scale_e = E::cast_from(scale);

    let row_off = ((b * hv + h) * d + j) * d + lanes * p;
    let mut m = Array::<E>::new(regs);
    load_lanes::<E>(state, row_off, &mut m, chunks, lanes);
    let mut keys = Array::<E>::new(regs);
    let mut db = E::new(0.0_f32);
    let mut aa = E::new(0.0_f32);
    if raw == 1 {
        db = dt_bias[h];
        aa = a[h];
    }
    let mut staged = Shared::<[E]>::new_slice(comptime![2 * gates.max(1)]);
    let mut queries = Array::<E>::new(regs);
    let mut next_keys = Array::<E>::new(regs);
    let mut next_queries = Array::<E>::new(regs);
    let first = (b * seq * hk + hq) * d + lanes * p;
    load_lanes::<E>(k, first, &mut next_keys, chunks, lanes);
    load_lanes::<E>(q, first, &mut next_queries, chunks, lanes);
    let gi0 = b * seq * hv + h;
    let mut next_gate = E::new(0.0_f32);
    let mut next_beta = E::new(0.0_f32);
    if comptime![gates == 0] {
        next_gate = g[gi0];
        next_beta = beta[gi0];
    }
    let mut next_value = v[gi0 * d + j];
    let mut block = seq;
    if comptime![gates > 0] {
        block = gates;
    }
    let mut partial = Array::<E>::new(lanes);
    let mut start = 0usize;
    while start < seq {
        let mut tokens = seq - start;
        if tokens > block {
            tokens = block;
        }
        if comptime![gates > 0] {
            if start > 0 {
                sync_cube();
            }
            let mut u = tid;
            while u < tokens {
                let gi = (b * seq + start + u) * hv + h;
                let (decay, beta_value) = decay_beta::<E>(g[gi], beta[gi], raw, db, aa);
                staged[2 * u] = decay;
                staged[2 * u + 1] = beta_value;
                u += units;
            }
            sync_cube();
        }
        for u in 0..tokens {
            let t = start + u;
            #[unroll]
            for r in 0..regs {
                keys[r] = next_keys[r];
                queries[r] = next_queries[r];
            }
            let gate_value = next_gate;
            let mut beta_value = next_beta;
            let value = next_value;
            let out_off = ((b * seq + t) * hv + h) * d;
            if t + 1 < seq {
                let next_off = ((b * seq + t + 1) * hk + hq) * d + lanes * p;
                load_lanes::<E>(k, next_off, &mut next_keys, chunks, lanes);
                load_lanes::<E>(q, next_off, &mut next_queries, chunks, lanes);
                let next_index = (b * seq + t + 1) * hv + h;
                if comptime![gates == 0] {
                    next_gate = g[next_index];
                    next_beta = beta[next_index];
                }
                next_value = v[next_index * d + j];
            }
            let decay = if comptime![gates > 0] {
                beta_value = staged[2 * u + 1];
                staged[2 * u]
            } else {
                let (token_decay, token_beta) =
                    decay_beta::<E>(gate_value, beta_value, raw, db, aa);
                beta_value = token_beta;
                token_decay
            };
            step_dot::<E>(
                &mut m,
                &keys,
                &keys,
                decay,
                &mut partial,
                false,
                regs,
                lanes,
            );
            let s = lane_sum_virtual::<E>(&partial, p as u32, lanes);
            let delta = (value - s) * beta_value;
            step_dot::<E>(
                &mut m,
                &keys,
                &queries,
                delta,
                &mut partial,
                true,
                regs,
                lanes,
            );
            let total = lane_sum_virtual::<E>(&partial, p as u32, lanes);
            if p == 0 {
                out[out_off + j] = total * scale_e;
            }
        }
        start += block;
    }
    #[unroll]
    for c in 0..chunks {
        #[unroll]
        for i in 0..lanes {
            new_state[row_off + c * 32 + i] = m[c * lanes + i];
        }
    }
}

/// [`gdn_step_warp_kernel`] for prefill, tiled (`KONYOK_GDN_TILE=0` keeps the warp kernel): cube
/// `(head * row_blocks + row_block, sequence)` of `32 x warps` units, each 32-lane plane owns
/// `rpw` state rows (lane `l` keeps `M[j][32 c + l]` of each), and the cube walks the tokens in
/// tiles of `tile`: q and k of the tile (one head's `d` floats per token, shared by every row),
/// the rows' v and the token's decay `exp(g)` and beta (the raw gates once per token, not once per
/// row) are staged in shared memory by coalesced loads, then every plane steps its rows through
/// the tile from there. Per row the same float operations in the same order as
/// [`gdn_step_warp_kernel`] (decay multiply, FMA lane accumulators, [`lane_sum_ggml`], FMA
/// update), so the bits are the same; what changes is the work around them: the warp kernel
/// recomputed the gates (two `exp`, a `log`) and re-read q and k from global memory for every
/// row, which made it issue-bound (~120 instructions per row and token).
#[allow(clippy::manual_is_multiple_of)]
#[cube(launch)]
fn gdn_step_tile_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    v: &Tensor<E>,
    g: &Tensor<E>,
    beta: &Tensor<E>,
    dt_bias: &Tensor<E>,
    a: &Tensor<E>,
    state: &Tensor<E>,
    out: &mut Tensor<E>,
    new_state: &mut Tensor<E>,
    seq: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    raw: u32,
    scale: f32,
    #[comptime] d: usize,
    #[comptime] warps: usize,
    #[comptime] rpw: usize,
    #[comptime] tile: usize,
    #[comptime] chunks: usize,
    #[define(E)] _dtype: ElemType,
) {
    let rows = comptime![warps * rpw];
    let nthr = comptime![32 * warps];
    let row_blocks = d / rows;
    let h = CUBE_POS_X as usize / row_blocks;
    let rb = CUBE_POS_X as usize % row_blocks;
    let b = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let wp = UNIT_POS_Y as usize;
    let tid = wp * 32 + lane;
    let j0 = rb * rows + wp * rpw;
    let seq = seq as usize;
    let hk = n_k_heads as usize;
    let hv = n_v_heads as usize;
    let hq = h % hk;
    let scale_e = E::cast_from(scale);
    let seg = (UNIT_POS_PLANE / 32u32) * 32u32;

    let mut qs = Shared::<[E]>::new_slice(comptime![tile * d]);
    let mut ks = Shared::<[E]>::new_slice(comptime![tile * d]);
    let mut vs = Shared::<[E]>::new_slice(comptime![tile * rows]);
    let mut decs = Shared::<[E]>::new_slice(tile);
    let mut bets = Shared::<[E]>::new_slice(tile);

    let mut m = Array::<E>::new(comptime![rpw * chunks]);
    #[unroll]
    for r in 0..rpw {
        let row_off = ((b * hv + h) * d + j0 + r) * d + lane;
        #[unroll]
        for c in 0..chunks {
            m[r * chunks + c] = state[row_off + c * 32];
        }
    }
    let mut db = E::new(0.0_f32);
    let mut aa = E::new(0.0_f32);
    if raw == 1 {
        db = dt_bias[h];
        aa = a[h];
    }
    let mut kk = Array::<E>::new(chunks);
    let mut qq = Array::<E>::new(chunks);

    let pq = comptime![tile * d / nthr];
    let pv = comptime![(tile * rows).div_ceil(nthr)];
    let mut qr = Array::<E>::new(pq);
    let mut kr = Array::<E>::new(pq);
    let mut vr = Array::<E>::new(pv);
    let mut gr = E::new(0.0_f32);
    let mut br = E::new(0.0_f32);
    load_tile::<E>(
        q, k, v, g, beta, &mut qr, &mut kr, &mut vr, &mut gr, &mut br, 0, b, seq, hk, hq, hv, h,
        rb, tid, d, rows, nthr, tile, pq, pv,
    );
    let mut t0 = 0usize;
    while t0 < seq {
        let mut n = seq - t0;
        if n > tile {
            n = tile;
        }
        #[unroll]
        for i in 0..pq {
            let e = tid + i * nthr;
            qs[e] = qr[i];
            ks[e] = kr[i];
        }
        #[unroll]
        for i in 0..pv {
            let e = tid + i * nthr;
            if e < comptime![tile * rows] {
                vs[e] = vr[i];
            }
        }
        if tid < n {
            let mut gv = gr;
            let mut bv = br;
            if raw == 1 {
                let (g2, b2) = raw_gates::<E>(gv, bv, db, aa);
                gv = g2;
                bv = b2;
            }
            decs[tid] = E::exp(gv);
            bets[tid] = bv;
        }
        sync_cube();
        if t0 + tile < seq {
            load_tile::<E>(
                q,
                k,
                v,
                g,
                beta,
                &mut qr,
                &mut kr,
                &mut vr,
                &mut gr,
                &mut br,
                t0 + tile,
                b,
                seq,
                hk,
                hq,
                hv,
                h,
                rb,
                tid,
                d,
                rows,
                nthr,
                tile,
                pq,
                pv,
            );
        }
        sync_cube();
        for tt in 0..n {
            #[unroll]
            for c in 0..chunks {
                kk[c] = ks[tt * d + c * 32 + lane];
                qq[c] = qs[tt * d + c * 32 + lane];
            }
            let decay = decs[tt];
            let bv = bets[tt];
            let v_off = ((b * seq + t0 + tt) * hv + h) * d;
            if comptime![rpw == 8] {
                let mut acc = Array::<E>::new(8usize);
                #[unroll]
                for r in 0..8usize {
                    let mut a = E::new(0.0_f32);
                    #[unroll]
                    for c in 0..chunks {
                        m[r * chunks + c] *= decay;
                        a = fma(m[r * chunks + c], kk[c], a);
                    }
                    acc[r] = a;
                }
                let z = lane_sum8_ggml::<E>(&acc, lane as u32);
                let mut acc_q = Array::<E>::new(8usize);
                #[unroll]
                for r in 0..8usize {
                    let s = plane_shuffle(z, seg + comptime![4 * r] as u32);
                    let delta = (vs[tt * rows + wp * rpw + r] - s) * bv;
                    let mut a = E::new(0.0_f32);
                    #[unroll]
                    for c in 0..chunks {
                        m[r * chunks + c] = fma(kk[c], delta, m[r * chunks + c]);
                        a = fma(m[r * chunks + c], qq[c], a);
                    }
                    acc_q[r] = a;
                }
                let o = lane_sum8_ggml::<E>(&acc_q, lane as u32);
                if lane % 4 == 0 {
                    out[v_off + j0 + lane / 4] = o * scale_e;
                }
            } else if comptime![rpw == 4] {
                let mut acc = Array::<E>::new(4usize);
                #[unroll]
                for r in 0..4usize {
                    let mut a = E::new(0.0_f32);
                    #[unroll]
                    for c in 0..chunks {
                        m[r * chunks + c] *= decay;
                        a = fma(m[r * chunks + c], kk[c], a);
                    }
                    acc[r] = a;
                }
                let z = lane_sum4_ggml::<E>(acc[0], acc[1], acc[2], acc[3], lane as u32);
                let mut acc_q = Array::<E>::new(4usize);
                #[unroll]
                for r in 0..4usize {
                    let s = plane_shuffle(z, seg + comptime![8 * r] as u32);
                    let delta = (vs[tt * rows + wp * rpw + r] - s) * bv;
                    let mut a = E::new(0.0_f32);
                    #[unroll]
                    for c in 0..chunks {
                        m[r * chunks + c] = fma(kk[c], delta, m[r * chunks + c]);
                        a = fma(m[r * chunks + c], qq[c], a);
                    }
                    acc_q[r] = a;
                }
                let o = lane_sum4_ggml::<E>(acc_q[0], acc_q[1], acc_q[2], acc_q[3], lane as u32);
                if lane % 8 == 0 {
                    out[v_off + j0 + lane / 8] = o * scale_e;
                }
            } else {
                #[unroll]
                for r in 0..rpw {
                    let mut acc = E::new(0.0_f32);
                    #[unroll]
                    for c in 0..chunks {
                        m[r * chunks + c] *= decay;
                        acc = fma(m[r * chunks + c], kk[c], acc);
                    }
                    let s = lane_sum_ggml::<E>(acc);
                    let delta = (vs[tt * rows + wp * rpw + r] - s) * bv;
                    let mut acc_q = E::new(0.0_f32);
                    #[unroll]
                    for c in 0..chunks {
                        m[r * chunks + c] = fma(kk[c], delta, m[r * chunks + c]);
                        acc_q = fma(m[r * chunks + c], qq[c], acc_q);
                    }
                    let o = lane_sum_ggml::<E>(acc_q);
                    if lane == 0 {
                        out[v_off + j0 + r] = o * scale_e;
                    }
                }
            }
        }
        sync_cube();
        t0 += tile;
    }
    #[unroll]
    for r in 0..rpw {
        let row_off = ((b * hv + h) * d + j0 + r) * d + lane;
        #[unroll]
        for c in 0..chunks {
            new_state[row_off + c * 32] = m[r * chunks + c];
        }
    }
}

/// Global -> registers of [`gdn_step_tile_kernel`]'s tile at `t0`: element `tid + i·nthr` of the
/// tile's q and k (`[tile, d]`, zeros past the sequence) and of the rows' v (`[tile, rows]`), and
/// thread `tid < tile`'s token gates.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_tile<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    v: &Tensor<E>,
    g: &Tensor<E>,
    beta: &Tensor<E>,
    qr: &mut Array<E>,
    kr: &mut Array<E>,
    vr: &mut Array<E>,
    gr: &mut E,
    br: &mut E,
    t0: usize,
    b: usize,
    seq: usize,
    hk: usize,
    hq: usize,
    hv: usize,
    h: usize,
    rb: usize,
    tid: usize,
    #[comptime] d: usize,
    #[comptime] rows: usize,
    #[comptime] nthr: usize,
    #[comptime] tile: usize,
    #[comptime] pq: usize,
    #[comptime] pv: usize,
) {
    #[unroll]
    for i in 0..pq {
        let e = tid + i * nthr;
        let t = t0 + e / d;
        let mut qv = E::new(0.0_f32);
        let mut kv = E::new(0.0_f32);
        if t < seq {
            let qk = ((b * seq + t) * hk + hq) * d + e % d;
            qv = q[qk];
            kv = k[qk];
        }
        qr[i] = qv;
        kr[i] = kv;
    }
    #[unroll]
    for i in 0..pv {
        let e = tid + i * nthr;
        let t = t0 + e / rows;
        let mut x = E::new(0.0_f32);
        if t < seq && e < comptime![tile * rows] {
            x = v[((b * seq + t) * hv + h) * d + rb * rows + e % rows];
        }
        vr[i] = x;
    }
    if tid < tile && t0 + tid < seq {
        let gi = (b * seq + t0 + tid) * hv + h;
        *gr = g[gi];
        *br = beta[gi];
    }
}

/// ggml CUDA's SiLU, `x / (1 + expf(-x))` (the same expression as `konyok_ops::cube`'s `silu_f`).
#[cube]
fn silu_g(x: f32) -> f32 {
    x / (f32::new(1.0_f32) + (-x).exp())
}

/// Element `i` of a plain F32 / BF16 weight stored as words (`konyok_quant` `plain_at`; `elem` 0 =
/// F32, 2 = BF16), widened exactly.
#[cube]
#[allow(unused_assignments)]
fn gate_w_at(w: &Tensor<i32>, i: usize, #[comptime] elem: u32) -> f32 {
    let mut v = 0.0f32;
    if comptime![elem == 0] {
        v = f32::reinterpret(u32::reinterpret(w[i]));
    } else {
        let word = u32::reinterpret(w[i / 2]);
        let hb = (word >> ((i % 2) * 16) as u32) & 0xFFFF;
        v = f32::reinterpret(hb << 16);
    }
    v
}

/// Column pairs per thread of the fused decode kernel's alpha/beta GEMV when its loads are issued
/// up front (`gits`, r4-gemv: `KONYOK_GDN_GATE_PRELOAD=0` keeps the loop with a load per pair); 0 =
/// the loop. The FMA order is the same either way.
fn gate_gemv_iters(gemv: bool, k: usize, nthreads: usize) -> usize {
    let on = crate::knobs::kernels::get().gate_preload;
    let it = k.div_ceil(2).div_ceil(nthreads.max(1));
    if gemv && on && it <= 32 { it } else { 0 }
}

/// The whole GDN mixer of ONE decode token for one sequence, between the projections and
/// `ssm_out`, in one launch: short conv (+ new window), SiLU, the q/k L2 norms, the delta-rule
/// step and the gated RMSNorm. Cube = value head `h`, `32 x planes` units (one 32-lane plane per
/// state row at a time, [`gdn_step_warp_kernel`]'s arithmetic). Every value is computed with the
/// same float operations in the same order as the unfused chain (`short_conv_kernel`,
/// `konyok_ops` `gdn_qkv_kernel` with `d` threads, `gdn_step_warp_kernel`, `konyok_ops`
/// `rms_norm_gated_kernel`), so the result is the same up to the MSL compiler's contraction
/// choices. The q/k conv channels of head `h % n_k` are recomputed by each of the `n_v / n_k`
/// heads that read them (4 taps each: cheaper than a launch); the window rows of those channels
/// are written by the cube `h < n_k` only.
#[allow(clippy::collapsible_if, clippy::manual_div_ceil)]
#[cube(launch)]
#[allow(unused_assignments)]
fn gdn_decode_fused_kernel(
    x: &Tensor<f32>,
    window: &Tensor<f32>,
    weight: &Tensor<f32>,
    z: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    wa: &Tensor<i32>,
    wb: &Tensor<i32>,
    xg: &Tensor<f32>,
    dt_bias: &Tensor<f32>,
    a: &Tensor<f32>,
    state: &Tensor<f32>,
    norm_w: &Tensor<f32>,
    hsigns: &Tensor<f32>,
    y: &mut Tensor<f32>,
    new_window: &mut Tensor<f32>,
    new_state: &mut Tensor<f32>,
    xt: &mut Tensor<f32>,
    counters: &mut [Atomic<u32>],
    xq: &mut Tensor<i32>,
    xd: &mut Tensor<f32>,
    xs: &mut Tensor<i32>,
    n_k_heads: u32,
    channels: u32,
    taps: u32,
    kg: u32,
    h_nk: u32,
    h_rep: u32,
    h_signs: u32,
    h_scale: f32,
    ctr_off: u32,
    l2_eps: f32,
    norm_eps: f32,
    inv_d: f32,
    scale: f32,
    #[comptime] d: usize,
    #[comptime] planes: usize,
    #[comptime] chunks: usize,
    #[comptime] gemv: bool,
    #[comptime] nthreads: usize,
    #[comptime] elem: u32,
    #[comptime] had: bool,
    #[comptime] hblock: usize,
    #[comptime] gits: usize,
    #[comptime] q8: bool,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let plane = UNIT_POS_Y as usize;
    let u = UNIT_POS as usize;
    let units = 32 * planes;
    let hk = n_k_heads as usize;
    let hq = h % hk;
    let channels = channels as usize;
    let taps = taps as usize;
    let w = taps - 1;

    let mut sq = Shared::new_slice(d);
    let mut sk = Shared::new_slice(d);
    let mut sv = Shared::new_slice(d);
    let mut so = Shared::new_slice(d);
    let mut pq = Shared::new_slice(d);
    let mut pk = Shared::new_slice(d);
    let mut po = Shared::new_slice(d);
    let mut inv = Shared::new_slice(2usize);
    let mut sab = Shared::new_slice(2usize);
    let mut wsum = Shared::new_slice(64usize);
    let mut hy = Shared::new_slice(d);
    let mut hb = Shared::new_slice(d);
    let mut fb = Shared::<[f32]>::new_slice(hblock);
    let mut arrived = Shared::<[u32]>::new_slice(1usize);

    if gemv {
        if u < 2 * nthreads {
            let which = u / nthreads;
            let vt = u % nthreads;
            let kk = kg as usize;
            let ncols2 = (kk + 1) / 2;
            let row0 = h * kk;
            let mut acc = f32::new(0.0_f32);
            if comptime![gits > 0] {
                let mut ww0 = Array::<f32>::new(gits);
                let mut ww1 = Array::<f32>::new(gits);
                let mut xx0 = Array::<f32>::new(gits);
                let mut xx1 = Array::<f32>::new(gits);
                #[unroll]
                for i in 0..gits {
                    let c2 = vt + i * nthreads;
                    if c2 < ncols2 {
                        let c = 2 * c2;
                        if which == 0 {
                            ww0[i] = gate_w_at(wa, row0 + c, elem);
                            ww1[i] = gate_w_at(wa, row0 + c + 1, elem);
                        } else {
                            ww0[i] = gate_w_at(wb, row0 + c, elem);
                            ww1[i] = gate_w_at(wb, row0 + c + 1, elem);
                        }
                        xx0[i] = xg[c];
                        xx1[i] = xg[c + 1];
                    }
                }
                #[unroll]
                for i in 0..gits {
                    if vt + i * nthreads < ncols2 {
                        let a0 = fma(ww0[i], xx0[i], acc);
                        acc = fma(ww1[i], xx1[i], a0);
                    }
                }
            } else {
                let mut c2 = vt;
                while c2 < ncols2 {
                    let c = 2 * c2;
                    let mut w0 = 0.0f32;
                    let mut w1 = 0.0f32;
                    if which == 0 {
                        w0 = gate_w_at(wa, row0 + c, elem);
                        w1 = gate_w_at(wa, row0 + c + 1, elem);
                    } else {
                        w0 = gate_w_at(wb, row0 + c, elem);
                        w1 = gate_w_at(wb, row0 + c + 1, elem);
                    }
                    let a0 = fma(w0, xg[c], acc);
                    acc = fma(w1, xg[c + 1], a0);
                    c2 += nthreads;
                }
            }
            let s = acc + plane_shuffle_xor(acc, 16u32);
            let s = s + plane_shuffle_xor(s, 8u32);
            let s = s + plane_shuffle_xor(s, 4u32);
            let s = s + plane_shuffle_xor(s, 2u32);
            let s = s + plane_shuffle_xor(s, 1u32);
            if lane == 0 {
                wsum[which * 32 + vt / 32] = s;
            }
        }
    }

    let mut idx = u;
    while idx < 3 * d {
        let part = idx / d;
        let i = idx % d;
        let mut c = 2 * hk * d + h * d + i;
        if part == 0 {
            c = hq * d + i;
        } else if part == 1 {
            c = hk * d + hq * d + i;
        }
        let mut sum = f32::new(0.0_f32);
        for i0 in 0..taps {
            let s = if i0 < w {
                window[i0 * channels + c]
            } else {
                x[c]
            };
            sum += s * weight[c * taps + i0];
        }
        let yv = silu_g(sum);
        let mut acc = f32::new(0.0_f32);
        acc += yv * yv;
        if part == 0 {
            sq[i] = yv;
            pq[i] = acc;
        } else if part == 1 {
            sk[i] = yv;
            pk[i] = acc;
        } else {
            sv[i] = yv;
        }
        if part == 2 || h < hk {
            for r in 0..w {
                let mut nv = x[c];
                if r + 1 < w {
                    nv = window[(r + 1) * channels + c];
                }
                new_window[r * channels + c] = nv;
            }
        }
        idx += units;
    }
    sync_cube();
    if gemv {
        if plane < 2 {
            let mut v = f32::new(0.0_f32);
            if lane < nthreads / 32 {
                v = wsum[plane * 32 + lane];
            }
            let s = v + plane_shuffle_xor(v, 16u32);
            let s = s + plane_shuffle_xor(s, 8u32);
            let s = s + plane_shuffle_xor(s, 4u32);
            let s = s + plane_shuffle_xor(s, 2u32);
            let s = s + plane_shuffle_xor(s, 1u32);
            if lane == 0 {
                sab[plane] = s;
            }
        }
    }
    if u < 2 {
        let mut total = f32::new(0.0_f32);
        if u == 0 {
            for j in 0..d {
                total += pq[j];
            }
        } else {
            for j in 0..d {
                total += pk[j];
            }
        }
        let mut norm = total.sqrt();
        if norm < l2_eps {
            norm = l2_eps;
        }
        inv[u] = f32::new(1.0_f32) / norm;
    }
    sync_cube();
    let mut idx = u;
    while idx < 2 * d {
        if idx < d {
            sq[idx] *= inv[0];
        } else {
            sk[idx - d] *= inv[1];
        }
        idx += units;
    }
    sync_cube();
    let mut ar = f32::new(0.0_f32);
    let mut br = f32::new(0.0_f32);
    if gemv {
        ar = sab[0];
        br = sab[1];
    } else {
        ar = alpha[h];
        br = beta[h];
    }
    let (gv, bv) = raw_gates::<f32>(ar, br, dt_bias[h], a[h]);
    let decay = gv.exp();
    let mut kk = Array::<f32>::new(chunks);
    let mut qq = Array::<f32>::new(chunks);
    #[unroll]
    for c in 0..chunks {
        kk[c] = sk[lane + c * 32];
        qq[c] = sq[lane + c * 32];
    }
    let mut m = Array::<f32>::new(chunks);
    let mut j = plane;
    while j < d {
        let row_off = (h * d + j) * d + lane;
        let mut acc = f32::new(0.0_f32);
        #[unroll]
        for c in 0..chunks {
            m[c] = state[row_off + c * 32];
            m[c] *= decay;
            acc = fma(m[c], kk[c], acc);
        }
        let s = lane_sum_ggml::<f32>(acc);
        let delta = (sv[j] - s) * bv;
        let mut acc_q = f32::new(0.0_f32);
        #[unroll]
        for c in 0..chunks {
            m[c] = fma(kk[c], delta, m[c]);
            acc_q = fma(m[c], qq[c], acc_q);
            new_state[row_off + c * 32] = m[c];
        }
        let o = lane_sum_ggml::<f32>(acc_q);
        if lane == 0 {
            let ov = o * scale;
            so[j] = ov;
            let mut sqo = f32::new(0.0_f32);
            sqo += ov * ov;
            po[j] = sqo;
        }
        j += planes;
    }
    sync_cube();
    if u == 0 {
        let mut total = f32::new(0.0_f32);
        for jj in 0..d {
            total += po[jj];
        }
        let mean = total * inv_d;
        inv[0] = f32::new(1.0_f32) / (mean + norm_eps).sqrt();
    }
    sync_cube();
    let sc = inv[0];
    let mut i = u;
    while i < d {
        let normed = so[i] * sc * norm_w[i];
        let yv = silu_g(z[h * d + i]) * normed;
        y[h * d + i] = yv;
        if had {
            hy[i] = yv;
        }
        i += units;
    }
    if had {
        sync_cube();
        let hrep = h_rep as usize;
        let hnk = h_nk as usize;
        let mut c = h;
        if hrep > 1 {
            c = h / hnk + hrep * (h % hnk);
        }
        let p0 = c * d;
        let mut i = u;
        while i < d {
            let mut v = hy[i];
            if h_signs == 1 {
                v *= hsigns[p0 + i];
            }
            hb[i] = v * h_scale;
            i += units;
        }
        sync_cube();
        let mut len = 1usize;
        while len < d {
            let mut p = u;
            while p < d / 2 {
                let uu = (p / len) * 2 * len + p % len;
                let av = hb[uu];
                let bv2 = hb[uu + len];
                hb[uu] = av + bv2;
                hb[uu + len] = av - bv2;
                p += units;
            }
            sync_cube();
            len *= 2;
        }
        let mut i = u;
        while i < d {
            Atomic::store(&counters[SHARED_WORDS + p0 + i], u32::reinterpret(hb[i]));
            i += units;
        }
        let blk = p0 / hblock;
        sync_storage();
        if u == 0 {
            let ci = ctr_off as usize + blk;
            arrived[0] = Atomic::fetch_add(&counters[ci], 1u32);
        }
        sync_storage();
        if arrived[0] == comptime![(hblock / d - 1) as u32] {
            let b0 = blk * hblock;
            let mut i = u;
            while i < hblock {
                fb[i] = f32::reinterpret(Atomic::load(&counters[SHARED_WORDS + b0 + i]));
                i += units;
            }
            sync_cube();
            while len < hblock {
                let mut p = u;
                while p < hblock / 2 {
                    let uu = (p / len) * 2 * len + p % len;
                    let av = fb[uu];
                    let bv2 = fb[uu + len];
                    fb[uu] = av + bv2;
                    fb[uu + len] = av - bv2;
                    p += units;
                }
                sync_cube();
                len *= 2;
            }
            let mut i = u;
            while i < hblock {
                xt[b0 + i] = fb[i];
                i += units;
            }
            if q8 {
                sync_cube();
                konyok_ops::q8::q8_epilogue(xt, b0, xq, xd, xs, hblock, comptime![32 * planes]);
            }
            if u == 0 {
                let ci = ctr_off as usize + blk;
                Atomic::store(&counters[ci], 0u32);
            }
        }
    }
}

/// Prep 1, one unit per triple: gates and the cumulative log-decay (`gcum`, `bet`: `[.., C]`).
#[cube(launch)]
fn gdn_prep_gates_kernel<E: Float>(
    g: &Tensor<E>,
    beta: &Tensor<E>,
    dt_bias: &Tensor<E>,
    a: &Tensor<E>,
    gcum: &mut Tensor<E>,
    bet: &mut Tensor<E>,
    seq: u32,
    t0: u32,
    t1: u32,
    n_chunks: u32,
    n_v_heads: u32,
    raw: u32,
    n_units: u32,
    #[comptime] c: usize,
    #[define(E)] _dtype: ElemType,
) {
    let p = ABSOLUTE_POS;
    if p >= n_units as usize {
        terminate!();
    }
    let nc = n_chunks as usize;
    let hv = n_v_heads as usize;
    let seq = seq as usize;
    let ch = p % nc;
    let h = (p / nc) % hv;
    let b = p / (nc * hv);
    let start = t0 as usize + ch * c;
    let mut acc = E::new(0.0_f32);
    for s in 0..c {
        let mut gv = E::new(0.0_f32);
        let mut bv = E::new(0.0_f32);
        if start + s < t1 as usize {
            let gi = (b * seq + start + s) * hv + h;
            gv = g[gi];
            bv = beta[gi];
            if raw == 1 {
                let (g2, b2) = raw_gates::<E>(gv, bv, dt_bias[h], a[h]);
                gv = g2;
                bv = b2;
            }
        }
        acc += gv;
        gcum[p * c + s] = acc;
        bet[p * c + s] = bv;
    }
}

/// Prep 2, one unit per (triple, row s): `A[s][r] = beta_s exp(G_s - G_r) k_s.k_r` (r < s) and the
/// decayed `qk[s][r] = exp(G_s - G_r) q_s.k_r` (r <= s), zero elsewhere and past the chunk's end.
#[cube(launch)]
fn gdn_prep_rows_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    gcum: &Tensor<E>,
    bet: &Tensor<E>,
    am: &mut Tensor<E>,
    qk: &mut Tensor<E>,
    seq: u32,
    t0: u32,
    t1: u32,
    n_chunks: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    n_units: u32,
    #[comptime] d: usize,
    #[comptime] c: usize,
    #[define(E)] _dtype: ElemType,
) {
    let pos = ABSOLUTE_POS;
    if pos >= n_units as usize {
        terminate!();
    }
    let s = pos % c;
    let p = pos / c;
    let nc = n_chunks as usize;
    let hv = n_v_heads as usize;
    let hk = n_k_heads as usize;
    let seq = seq as usize;
    let ch = p % nc;
    let h = (p / nc) % hv;
    let b = p / (nc * hv);
    let hq = h % hk;
    let start = t0 as usize + ch * c;
    let mut len = 0;
    if start < t1 as usize {
        len = t1 as usize - start;
    }
    if len > c {
        len = c;
    }
    let row = (p * c + s) * c;
    for r in 0..c {
        let mut av = E::new(0.0_f32);
        let mut qv = E::new(0.0_f32);
        if s < len && r <= s {
            let ks_off = ((b * seq + start + s) * hk + hq) * d;
            let kr_off = ((b * seq + start + r) * hk + hq) * d;
            let mut kk = E::new(0.0_f32);
            let mut qq = E::new(0.0_f32);
            for i in 0..d {
                let kri = k[kr_off + i];
                kk = fma(k[ks_off + i], kri, kk);
                qq = fma(q[ks_off + i], kri, qq);
            }
            let dec = E::exp(gcum[p * c + s] - gcum[p * c + r]);
            qv = dec * qq;
            if r < s {
                av = bet[p * c + s] * dec * kk;
            }
        }
        am[row + r] = av;
        qk[row + r] = qv;
    }
}

/// Prep 3, one unit per (triple, column r): `T = (I + A)^-1` column `r` by forward substitution
/// (`T[s][r] = -sum_{m=r}^{s-1} A[s][m] T[m][r]`, unit diagonal); a column only reads itself.
#[cube(launch)]
fn gdn_prep_inverse_kernel<E: Float>(
    am: &Tensor<E>,
    tm: &mut Tensor<E>,
    n_units: u32,
    #[comptime] c: usize,
    #[define(E)] _dtype: ElemType,
) {
    let pos = ABSOLUTE_POS;
    if pos >= n_units as usize {
        terminate!();
    }
    let r = pos % c;
    let p = pos / c;
    let base = p * c * c;
    for s in 0..c {
        let mut val = E::new(0.0_f32);
        if s == r {
            val = E::new(1.0_f32);
        } else if s > r {
            let mut acc = E::new(0.0_f32);
            for mm in r..s {
                acc = fma(am[base + s * c + mm], tm[base + mm * c + r], acc);
            }
            val = -acc;
        }
        tm[base + s * c + r] = val;
    }
}

/// Prep 4, one unit per (triple, dimension x): `U[s][x] = sum_r T[s][r] beta_r v_r[x]`,
/// `W[s][x] = sum_r T[s][r] beta_r exp(G_r) k_r[x]`.
#[cube(launch)]
fn gdn_prep_uw_kernel<E: Float>(
    k: &Tensor<E>,
    v: &Tensor<E>,
    gcum: &Tensor<E>,
    bet: &Tensor<E>,
    tm: &Tensor<E>,
    uu: &mut Tensor<E>,
    ww: &mut Tensor<E>,
    seq: u32,
    t0: u32,
    t1: u32,
    n_chunks: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    n_units: u32,
    #[comptime] d: usize,
    #[comptime] c: usize,
    #[define(E)] _dtype: ElemType,
) {
    let pos = ABSOLUTE_POS;
    if pos >= n_units as usize {
        terminate!();
    }
    let x = pos % d;
    let p = pos / d;
    let nc = n_chunks as usize;
    let hv = n_v_heads as usize;
    let hk = n_k_heads as usize;
    let seq = seq as usize;
    let ch = p % nc;
    let h = (p / nc) % hv;
    let b = p / (nc * hv);
    let hq = h % hk;
    let start = t0 as usize + ch * c;
    let mut len = 0;
    if start < t1 as usize {
        len = t1 as usize - start;
    }
    if len > c {
        len = c;
    }
    for s in 0..c {
        let mut su = E::new(0.0_f32);
        let mut sw = E::new(0.0_f32);
        if s < len {
            for r in 0..s + 1 {
                let cu = tm[(p * c + s) * c + r] * bet[p * c + r];
                let cw = cu * E::exp(gcum[p * c + r]);
                let vr = v[((b * seq + start + r) * hv + h) * d + x];
                let kr = k[((b * seq + start + r) * hk + hq) * d + x];
                su = fma(cu, vr, su);
                sw = fma(cw, kr, sw);
            }
        }
        uu[(p * c + s) * d + x] = su;
        ww[(p * c + s) * d + x] = sw;
    }
}

/// Chunk scan. Cube `(head * row_blocks + row_block, sequence)`, `rows` units, unit = state row
/// `j`; walks the `n_chunks` chunks of the group in order. `state_in` / `state_out` may be the
/// same buffer only across launches (never within one).
#[cube(launch)]
fn gdn_chunk_scan_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    gcum: &Tensor<E>,
    qk: &Tensor<E>,
    uu: &Tensor<E>,
    ww: &Tensor<E>,
    state_in: &Tensor<E>,
    out: &mut Tensor<E>,
    state_out: &mut Tensor<E>,
    seq: u32,
    t0: u32,
    t1: u32,
    n_chunks: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    scale: f32,
    #[comptime] d: usize,
    #[comptime] c: usize,
    #[comptime] rows: usize,
    #[define(E)] _dtype: ElemType,
) {
    let row_blocks = d / rows;
    let h = CUBE_POS_X as usize / row_blocks;
    let rb = CUBE_POS_X as usize % row_blocks;
    let b = CUBE_POS_Y as usize;
    let j = rb * rows + UNIT_POS_X as usize;
    let seq = seq as usize;
    let hk = n_k_heads as usize;
    let hv = n_v_heads as usize;
    let hq = h % hk;
    let n_chunks = n_chunks as usize;
    let scale_e = E::cast_from(scale);

    let row_off = ((b * hv + h) * d + j) * d;
    let mut m = Array::<E>::new(d);
    for i in 0..d {
        m[i] = state_in[row_off + i];
    }
    let mut dv = Array::<E>::new(c);

    for ch in 0..n_chunks {
        let start = t0 as usize + ch * c;
        let mut len = 0;
        if start < t1 as usize {
            len = t1 as usize - start;
        }
        if len > c {
            len = c;
        }
        let scr = (b * hv + h) * n_chunks + ch;
        for s in 0..len {
            let w_off = (scr * c + s) * d;
            let mut acc = E::new(0.0_f32);
            for i in 0..d {
                acc = fma(ww[w_off + i], m[i], acc);
            }
            dv[s] = uu[w_off + j] - acc;
        }
        for s in 0..len {
            let q_off = ((b * seq + start + s) * hk + hq) * d;
            let mut inter = E::new(0.0_f32);
            for i in 0..d {
                inter = fma(q[q_off + i], m[i], inter);
            }
            let mut acc = E::exp(gcum[scr * c + s]) * inter;
            for r in 0..s + 1 {
                acc = fma(qk[(scr * c + s) * c + r], dv[r], acc);
            }
            out[((b * seq + start + s) * hv + h) * d + j] = acc * scale_e;
        }
        if len > 0 {
            let glast = gcum[scr * c + len - 1];
            let el = E::exp(glast);
            for i in 0..d {
                m[i] *= el;
            }
            for r in 0..len {
                let cr = E::exp(glast - gcum[scr * c + r]) * dv[r];
                let k_off = ((b * seq + start + r) * hk + hq) * d;
                for i in 0..d {
                    m[i] = fma(cr, k[k_off + i], m[i]);
                }
            }
        }
    }
    for i in 0..d {
        state_out[row_off + i] = m[i];
    }
}

/// Short conv: one unit per output element `(b, t, ch)`; input position `t + i0` of `[window ‖ x]`;
/// separate multiply and add like the oracle build (a runtime may still contract them).
#[cube(launch)]
fn short_conv_kernel<E: Float>(
    x: &Tensor<E>,
    window: &Tensor<E>,
    weight: &Tensor<E>,
    out: &mut Tensor<E>,
    new_window: &mut Tensor<E>,
    seq: u32,
    channels: u32,
    taps: u32,
    win_units: u32,
    #[define(E)] _dtype: ElemType,
) {
    let pos = ABSOLUTE_POS;
    let seq = seq as usize;
    let channels = channels as usize;
    let taps = taps as usize;
    let w = taps - 1;
    let ch = pos % channels;
    if pos < out.len() {
        let t = (pos / channels) % seq;
        let b = pos / (channels * seq);
        let mut sum = E::new(0.0_f32);
        for i0 in 0..taps {
            let p = t + i0;
            let s = if p < w {
                window[(b * w + p) * channels + ch]
            } else {
                x[(b * seq + p - w) * channels + ch]
            };
            sum += s * weight[ch * taps + i0];
        }
        out[pos] = sum;
    }
    if pos < win_units as usize {
        let j = (pos / channels) % w;
        let b = pos / (channels * w);
        let p = seq + j;
        let s = if p < w {
            window[(b * w + p) * channels + ch]
        } else {
            x[(b * seq + p - w) * channels + ch]
        };
        new_window[pos] = s;
    }
}

/// [`short_conv_kernel`] (one sequence) feeding `konyok_ops`' `gdn_qkv_kernel` in one launch: cube
/// `(token, slot)` over the slot's `d` channels (slot `< 2·n_k`: a q or k head, else a v head),
/// launched with `units` units per cube (`konyok_ops::cube::launch_units`): each unit runs the
/// `threads` logical threads `thread, thread + units, ..` in turn
/// (`konyok_ops::unit_threads::logical_threads`; one unit's own thread where `units == threads`,
/// every GPU), each computing its channels' conv sums with `short_conv_kernel`'s expression and
/// order, then the cube runs `gdn_qkv_kernel`'s code on them (SiLU, the strided sum of squares,
/// the partials summed in order, `1 / max(√total, eps)`; the output loops step by `units`). Cubes
/// of tokens `< taps − 1` also write their slot's row of the next window. Same bits as the two
/// kernels (`tests/kernels.rs`), without the `[seq, channels]` conv output round trip.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn conv_qkv_kernel(
    x: &Tensor<f32>,
    window: &Tensor<f32>,
    weight: &Tensor<f32>,
    q: &mut Tensor<f32>,
    k: &mut Tensor<f32>,
    v: &mut Tensor<f32>,
    new_window: &mut Tensor<f32>,
    seq: u32,
    taps: u32,
    n_k: u32,
    n_v: u32,
    eps: f32,
    #[comptime] d: usize,
    #[comptime] threads: usize,
    #[comptime] units: usize,
) {
    let nk = n_k as usize;
    let nv = n_v as usize;
    let slots = 2 * nk + nv;
    let channels = slots * d;
    let seq = seq as usize;
    if CUBE_POS >= seq * slots {
        terminate!();
    }
    let taps = taps as usize;
    let w = taps - 1;
    let tok = CUBE_POS / slots;
    let s = CUBE_POS % slots;
    let t = UNIT_POS as usize;
    let mut vals = Shared::new_slice(d);
    let mut partial = Shared::new_slice(threads);
    for thread in logical_threads(t, threads, units) {
        let mut square_sum = f32::new(0.0_f32);
        let mut i = thread;
        while i < d {
            let ch = s * d + i;
            let mut sum = f32::new(0.0_f32);
            for tap in 0..taps {
                let p = tok + tap;
                let xv = if p < w {
                    window[p * channels + ch]
                } else {
                    x[(p - w) * channels + ch]
                };
                sum += xv * weight[ch * taps + tap];
            }
            let y = konyok_ops::cube::silu_f(sum);
            vals[i] = y;
            square_sum += y * y;
            if tok < w {
                let pw = seq + tok;
                let window_value = if pw < w {
                    window[pw * channels + ch]
                } else {
                    x[(pw - w) * channels + ch]
                };
                new_window[tok * channels + ch] = window_value;
            }
            i += threads;
        }
        partial[thread] = square_sum;
    }
    sync_cube();
    if s < 2 * nk {
        let mut total = f32::new(0.0_f32);
        for j in 0..threads {
            total += partial[j];
        }
        let mut norm = total.sqrt();
        if norm < eps {
            norm = eps;
        }
        let inv = f32::new(1.0_f32) / norm;
        let mut i = t;
        if s < nk {
            let dst = (tok * nk + s) * d;
            while i < d {
                q[dst + i] = vals[i] * inv;
                i += units;
            }
        } else {
            let dst = (tok * nk + s - nk) * d;
            while i < d {
                k[dst + i] = vals[i] * inv;
                i += units;
            }
        }
    } else {
        let dst = (tok * nv + s - 2 * nk) * d;
        let mut i = t;
        while i < d {
            v[dst + i] = vals[i];
            i += units;
        }
    }
}

/// The GDN ops as a burn backend extension (CubeCL backends only).
#[burn::backend::backend_extension(Cube)]
pub trait GdnCubeOps: Backend {
    /// Token-by-token GDN: where the runtime has 32-lane planes (see [`warp_rows`]) and not
    /// `serial`, the tuner's pick among `gdn_step_warp_kernel`'s [`WarpTile`]s and (prefill) the
    /// tile kernel, else `gdn_step_kernel` (the same bits). `g` is alpha when `raw`.
    #[allow(clippy::too_many_arguments)]
    fn gdn_cube_step(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        g: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a: FloatTensor<Self>,
        state: FloatTensor<Self>,
        raw: bool,
        serial: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// Chunked GDN (see `gdn_chunk_prep_kernel` / `gdn_chunk_scan_kernel`).
    #[allow(clippy::too_many_arguments)]
    fn gdn_cube_chunked(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        g: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a: FloatTensor<Self>,
        state: FloatTensor<Self>,
        raw: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// One decode token of one sequence through conv, SiLU, q/k L2 norm, the delta-rule step
    /// and the gated RMSNorm (`gdn_decode_fused_kernel`; the runtime must have 32-lane planes,
    /// see [`decode_planes`]). `x`: the token's `[channels]` qkv projection, `window`
    /// `[d_conv - 1, channels]`, `weight` `[channels, d_conv]`, `z` `[n_v * d]`, `alpha` / `beta`
    /// `[n_v]` (raw), `state` `[n_v, d, d]`, `norm_w` `[d]`. Returns `(y [n_v * d], new_window,
    /// new_state)`.
    #[allow(clippy::too_many_arguments)]
    fn gdn_cube_decode_fused(
        x: FloatTensor<Self>,
        window: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        z: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a: FloatTensor<Self>,
        state: FloatTensor<Self>,
        norm_w: FloatTensor<Self>,
        n_k_heads: usize,
        l2_eps: f32,
        norm_eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    /// [`conv_qkv_kernel`]: `x` `[seq, channels]` (seq ≥ taps − 1), `window` `[taps − 1,
    /// channels]`, `weight` `[channels, taps]`; returns `(q [seq·n_k·d], k, v [seq·n_v·d],
    /// new_window [taps − 1, channels])`.
    #[allow(clippy::type_complexity)]
    fn conv_qkv_cube(
        x: FloatTensor<Self>,
        window: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        heads: [usize; 3],
        eps: f32,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    /// Short conv outputs and the next window (the last `taps − 1` rows of `window ++ x`), one
    /// kernel.
    fn short_conv_cube(
        x: FloatTensor<Self>,
        window: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

/// Rows of the state per cube: a divisor of `d`, at most 64 (more cubes for small batches).
pub(crate) fn rows_per_cube(d: usize) -> usize {
    [64, 32, 16, 8, 4, 2, 1]
        .into_iter()
        .find(|r| d.is_multiple_of(*r) && *r <= d)
        .unwrap_or(1)
}

/// Whether the 32-lane-plane kernels run: planes of exactly 32 lanes, or (Vulkan on RDNA, planes
/// of 32..64 lanes picked by the driver) any plane of at least 32 lanes with plane ops — the
/// kernels' "planes" are `UNIT_POS_Y` rows of 32 units and they only use xor shuffles of offsets
/// below 32, which stay inside an aligned 32-lane segment of a wider plane, and indexed shuffles
/// relative to that segment's first lane (`gdn_step_tile_kernel`'s `seg`). `KONYOK_GDN_WIDE=0`
/// keeps them on exactly-32 planes only.
pub(crate) fn planes_32(client: &cubecl::client::Client) -> bool {
    let p = client.properties();
    let hw = &p.hardware;
    if hw.plane_size_min == 32 && hw.plane_size_max == 32 {
        return true;
    }
    let wide = crate::knobs::kernels::get().wide;
    wide && hw.plane_size_min >= 32 && p.features.plane.contains(cubecl::features::Plane::Ops)
}

/// Rows per cube of `gdn_step_warp_kernel` (one 32-lane plane per row, 4 planes per cube), or
/// `None` where it cannot run: the plane must be exactly 32 lanes (CUDA warps; not the CPU
/// runtime's 1-lane planes, not 64-lane wavefronts) and `d` a multiple of 32 (`dot_ggml`'s
/// leftover lanes are not mirrored).
pub(crate) fn warp_rows(client: &cubecl::client::Client, d: usize) -> Option<usize> {
    const ROWS: usize = 4;
    let hw = &client.properties().hardware;
    let fits = planes_32(client)
        && hw.max_units_per_cube as usize >= 32 * ROWS
        && d.is_multiple_of(32)
        && d.is_multiple_of(ROWS);
    fits.then_some(ROWS)
}

/// A schedule of `gdn_step_warp_kernel` (its comptime knob values): `lanes` virtual lanes per
/// unit, `planes` 32-unit planes per cube (`lanes · planes` state rows), `gates` tokens whose gates
/// a cube stages in shared memory at a time (`0`: every unit evaluates its own).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WarpTile {
    pub lanes: usize,
    pub planes: usize,
    pub gates: usize,
}

impl std::fmt::Display for WarpTile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "v{}p{}g{}", self.lanes, self.planes, self.gates)
    }
}

/// The tuner's shape class of a `[b, t, hk, hv, d]` step: `b` and `t` rounded up to powers of two.
pub(crate) fn step_shape_key(dims: [usize; 5]) -> String {
    let [b, t, key_heads, value_heads, d] = dims;
    format!(
        "d{d} hk{key_heads} hv{value_heads} b{} t{}",
        b.next_power_of_two(),
        t.next_power_of_two().min(1024)
    )
}

/// The [`WarpTile`]s that run for `d` on 32-lane planes (`planes_ok`, see [`planes_32`]) in cubes of
/// at most `max_units` units, the default first: 4 virtual lanes per unit, 4 planes, the gates of
/// 256 tokens staged (bonsai-27B pp512 on the M5 Ultra, 12-02: 273 us per layer against 581 for
/// one lane per row), then its 2- and 8-plane variants, then one lane per row in 4 planes. The
/// 4-lane tiles need `d` up to 256 (registers) and a multiple of their rows.
pub(crate) fn warp_tiles(planes_ok: bool, max_units: usize, d: usize) -> Vec<WarpTile> {
    if !planes_ok || !d.is_multiple_of(32) {
        return Vec::new();
    }
    let mut tiles: Vec<WarpTile> = [4, 2, 8]
        .into_iter()
        .map(|planes| WarpTile {
            lanes: 4,
            planes,
            gates: 256,
        })
        .filter(|w| d <= 256 && d.is_multiple_of(w.lanes * w.planes))
        .collect();
    tiles.push(WarpTile {
        lanes: 1,
        planes: 4,
        gates: 0,
    });
    tiles.retain(|w| 32 * w.planes <= max_units);
    tiles
}

/// A schedule of [`GdnCubeOps::gdn_cube_step`]'s plane path: a [`WarpTile`] or the tile kernel's
/// `(planes, rows per plane, tokens per tile)` of [`step_tile`].
#[derive(Debug, Clone, Copy)]
enum StepSchedule {
    Warp(WarpTile),
    Tile((usize, usize, usize)),
}

impl std::fmt::Display for StepSchedule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StepSchedule::Warp(w) => write!(f, "{w}"),
            StepSchedule::Tile((w, r, t)) => write!(f, "tile{w},{r},{t}"),
        }
    }
}

static STEP_FORCE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Forces the plane step's schedule named `name` (a [`WarpTile`] as `v4p4g256`, the tile kernel as
/// `tile4,8,16`) wherever it is a candidate, or the tuner's pick again (`None`), for every later
/// call in the process (tests, A/B benches).
pub fn set_step_schedule(name: Option<&str>) {
    *STEP_FORCE.lock().unwrap_or_else(|e| e.into_inner()) = name.map(str::to_owned);
}

/// The step schedules' tuner: every candidate has the same bits, so the pick is speed only.
static STEP_TUNER: konyok_kernel::tune::ColdTuner = konyok_kernel::tune::ColdTuner::new("gdn.step");

/// FNV-1a of this source file (the step schedules' on-disk tuning version).
const SRC_FNV1A: u64 = konyok_kernel::tune::fnv1a(include_bytes!("imp.rs"));

/// The plane path's schedule for a `[b, t, hk, hv, d]` call: the tuner's pick among the
/// [`warp_tiles`] and the tile kernel (prefill), per device and shape class (`b` and `t` rounded
/// up to powers of two), timed on this call's buffers; `None` where no plane schedule runs.
fn step_schedule(
    ins: [&CubeTensor; 7],
    state: &CubeTensor,
    outs: [&CubeTensor; 2],
    dims: [usize; 5],
    raw: bool,
) -> Option<StepSchedule> {
    let [_, t, _, _, d] = dims;
    let client = &state.client;
    warp_rows(client, d)?;
    let units = client.properties().hardware.max_units_per_cube as usize;
    let mut cands: Vec<StepSchedule> = warp_tiles(planes_32(client), units, d)
        .into_iter()
        .map(StepSchedule::Warp)
        .collect();
    cands.extend(step_tile(client, d, t).map(StepSchedule::Tile));
    let forced = STEP_FORCE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(c) = forced.and_then(|f| cands.iter().find(|c| c.to_string() == f)) {
        return Some(*c);
    }
    if cands.len() < 2 {
        return cands.first().copied();
    }
    static VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let version = VERSION.get_or_init(|| {
        konyok_kernel::tune::src_version_hashed(env!("CARGO_PKG_VERSION"), SRC_FNV1A)
    });
    let key = step_shape_key(dims);
    let probe = kernel_output(
        client.clone(),
        state.device.clone(),
        Shape::from(vec![1]),
        DType::I32,
    );
    let run = |c: &StepSchedule, _: &CubeTensor| -> Result<()> {
        launch_schedule(*c, ins, state, outs, dims, raw);
        Ok(())
    };
    let i = STEP_TUNER
        .pick(&probe, 4, version, &key, &cands, &run)
        .unwrap_or(0);
    Some(cands[i])
}

/// Launches `sched` (bindings as [`scan_into`]).
fn launch_schedule(
    sched: StepSchedule,
    ins: [&CubeTensor; 7],
    state: &CubeTensor,
    outs: [&CubeTensor; 2],
    dims: [usize; 5],
    raw: bool,
) {
    match sched {
        StepSchedule::Warp(w) => scan_into(ins, state, outs, dims, raw, w),
        StepSchedule::Tile(tile) => step_tile_into(ins, state, outs, dims, raw, tile),
    }
}

/// Launch shape `(planes per cube, rows per plane, tokens per tile)` of `gdn_step_tile_kernel` for
/// a `t`-token call, or `None` (the warp kernel): where [`warp_rows`] runs, for prefill (`t > 1`;
/// a decode step keeps the warp kernel), `d` a multiple of the cube's rows. Default (4, 8, 16):
/// bonsai's 48 heads × d 128 make 192 cubes of 128 units and 17 KiB of shared memory, all
/// resident at once on an RTX 3090 (rpw 4 and 8 share butterfly levels between the rows:
/// [`lane_sum4_ggml`], [`lane_sum8_ggml`]). `KONYOK_GDN_TILE=warps,rpw,tile` overrides (benches),
/// `0` off.
pub(crate) fn step_tile(
    client: &cubecl::client::Client,
    d: usize,
    t: usize,
) -> Option<(usize, usize, usize)> {
    static CFG: std::sync::OnceLock<Option<(usize, usize, usize)>> = std::sync::OnceLock::new();
    let cfg =
        *CFG.get_or_init(
            || match crate::knobs::kernels::get().tile.as_deref().map(str::trim) {
                Some("0" | "off") => None,
                Some(v) => {
                    let n: Vec<usize> =
                        v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
                    match n[..] {
                        [w, r, tl] if w >= 1 && r >= 1 && tl >= 1 && 32 * w <= 1024 => {
                            Some((w, r, tl))
                        }
                        _ => Some((4, 8, 16)),
                    }
                }
                None => Some((4, 8, 16)),
            },
        );
    let (w, r, tl) = cfg?;
    let fits = t > 1
        && warp_rows(client, d).is_some()
        && d.is_multiple_of(w * r)
        && (tl * d).is_multiple_of(32 * w)
        && tl <= 32 * w
        && client.properties().hardware.max_units_per_cube as usize >= 32 * w
        && (2 * tl * d + tl * w * r + 2 * tl) * 4 <= 48 * 1024;
    fits.then_some((w, r, tl))
}

/// Planes per cube of `gdn_decode_fused_kernel` (`KONYOK_GDN_DECODE_PLANES`; default the most of 32,
/// 16, 8, 4 the cube allows: on the M5 Ultra 32 planes ran the kernel in 14.0 us, 16 in 14.7, 8 in
/// 24.2, 4 in 38.5 — one plane walks `d / planes` state rows in sequence), or `None` where it cannot
/// run: 32-lane planes, `d` a multiple of 32 and at most 256 (shared memory).
pub(crate) fn decode_planes(client: &cubecl::client::Client, d: usize) -> Option<usize> {
    let hw = &client.properties().hardware;
    let max_planes = hw.max_units_per_cube as usize / 32;
    let forced = crate::knobs::kernels::get()
        .decode_planes
        .filter(|p| [1, 2, 4, 8, 16, 32].contains(p) && *p <= max_planes);
    let planes = forced.or_else(|| [32, 16, 8, 4].into_iter().find(|p| *p <= max_planes))?;
    let fits = planes_32(client) && d.is_multiple_of(32) && d <= 256;
    fits.then_some(planes)
}

fn empty(like: &CubeTensor, dims: &[usize]) -> CubeTensor {
    kernel_output(
        like.client.clone(),
        like.device.clone(),
        Shape::from(dims.to_vec()),
        DType::F32,
    )
}

fn dims4(t: &CubeTensor) -> [usize; 4] {
    let s = t.meta.shape();
    [s[0], s[1], s[2], s[3]]
}

/// Chunks per group: bound the scratch (`(2C + 3*C*C + 2*C*d)` f32 per (sequence, head, chunk)) to
/// about 64 MiB.
pub(crate) fn chunks_per_group(batch: usize, hv: usize, d: usize) -> usize {
    let per = (2 * CHUNK + 3 * CHUNK * CHUNK + 2 * CHUNK * d) * 4;
    let budget = 64usize << 20;
    (budget / (per * batch.max(1) * hv.max(1))).max(1)
}

impl GdnCubeOps for CubeBackend {
    fn gdn_cube_step(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        g: CubeTensor,
        beta: CubeTensor,
        dt_bias: CubeTensor,
        a: CubeTensor,
        state: CubeTensor,
        raw: bool,
        serial: bool,
    ) -> (CubeTensor, CubeTensor) {
        let [b, t, hk, d] = dims4(&q);
        let hv = dims4(&v)[2];
        let state = into_contiguous(state);
        if t == 0 {
            let out = empty(&q, &[b, 0, hv, d]);
            return (out, state);
        }
        let out = empty(&q, &[b, t, hv, d]);
        let new_state = empty(&q, &[b, hv, d, d]);
        let ins = [&q, &k, &v, &g, &beta, &dt_bias, &a];
        let dims = [b, t, hk, hv, d];
        if !serial && let Some(sched) = step_schedule(ins, &state, [&out, &new_state], dims, raw) {
            launch_schedule(sched, ins, &state, [&out, &new_state], dims, raw);
            return (out, new_state);
        }
        step_into(ins, &state, [&out, &new_state], dims, raw, serial);
        (out, new_state)
    }

    fn gdn_cube_chunked(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        g: CubeTensor,
        beta: CubeTensor,
        dt_bias: CubeTensor,
        a: CubeTensor,
        state: CubeTensor,
        raw: bool,
    ) -> (CubeTensor, CubeTensor) {
        let [b, t, hk, d] = dims4(&q);
        let hv = dims4(&v)[2];
        let state = into_contiguous(state);
        if t == 0 {
            let out = empty(&q, &[b, 0, hv, d]);
            return (out, state);
        }
        let out = empty(&q, &[b, t, hv, d]);
        let new_state = empty(&q, &[b, hv, d, d]);
        chunk_into(
            [&q, &k, &v, &g, &beta, &dt_bias, &a],
            &state,
            [&out, &new_state],
            [b, t, hk, hv, d],
            raw,
        );
        (out, new_state)
    }

    fn gdn_cube_decode_fused(
        x: CubeTensor,
        window: CubeTensor,
        weight: CubeTensor,
        z: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
        dt_bias: CubeTensor,
        a: CubeTensor,
        state: CubeTensor,
        norm_w: CubeTensor,
        n_k_heads: usize,
        l2_eps: f32,
        norm_eps: f32,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let (y, w, st, _) = launch_decode_fused(
            x,
            window,
            weight,
            z,
            DecodeGateArgs::Raw { alpha, beta },
            dt_bias,
            a,
            state,
            norm_w,
            None,
            n_k_heads,
            l2_eps,
            norm_eps,
            false,
        );
        (y, w, st)
    }

    fn conv_qkv_cube(
        x: CubeTensor,
        window: CubeTensor,
        weight: CubeTensor,
        heads: [usize; 3],
        eps: f32,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let [nk, nv, d] = heads;
        let s = x.meta.shape();
        let (t, ch) = (s[0], s[1]);
        let taps = weight.meta.shape()[1];
        let w = taps - 1;
        let q = empty(&x, &[t * nk * d]);
        let k = empty(&x, &[t * nk * d]);
        let v = empty(&x, &[t * nv * d]);
        let new_window = empty(&x, &[w, ch]);
        conv_qkv_into(&x, &window, &weight, [&q, &k, &v, &new_window], heads, eps);
        (q, k, v, new_window)
    }

    fn short_conv_cube(
        x: CubeTensor,
        window: CubeTensor,
        weight: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let s = x.meta.shape();
        let (b, t, ch) = (s[0], s[1], s[2]);
        let taps = weight.meta.shape()[1];
        let w = taps.saturating_sub(1);
        let out = empty(&x, &[b, t, ch]);
        let new_window = empty(&x, &[b, w, ch]);
        short_conv_into(&x, &window, &weight, [&out, &new_window]);
        (out, new_window)
    }
}

/// The launches of [`GdnCubeOps::gdn_cube_chunked`] for `t > 0` (launcher `gdn.chunk`, args `[b, t,
/// hk, hv, d, raw]`): `ins` = `[q, k, v, g, beta, dt_bias, a]`, `state` contiguous; `outs` =
/// `[out [b, t, hv, d], new_state [b, hv, d, d]]` written (the last chunk group writes
/// `new_state`; the per-group scratch and the states between groups are allocated here).
pub(crate) fn chunk_into(
    ins: [&CubeTensor; 7],
    state: &CubeTensor,
    outs: [&CubeTensor; 2],
    dims: [usize; 5],
    raw: bool,
) {
    let [b, t, hk, hv, d] = dims;
    let _t = konyok_backend::ltrace::scope(
        "gdn.chunk",
        &[
            b as u32,
            t as u32,
            hk as u32,
            hv as u32,
            d as u32,
            u32::from(raw),
        ],
    );
    let [q, k, v, g, beta, dt_bias, a] = ins.map(|x| into_contiguous(x.clone()));
    let [out, new_state] = outs;
    let mut state = state.clone();
    let rows = rows_per_cube(d);
    let client = q.client.clone();
    let scale = 1.0f32 / (d as f32).sqrt();
    let total_chunks = t.div_ceil(CHUNK);
    let group = chunks_per_group(b, hv, d).min(total_chunks);
    let elem = f32::elem_type_native();
    let mut c0 = 0;
    while c0 < total_chunks {
        let n = group.min(total_chunks - c0);
        let (t0, t1) = (c0 * CHUNK, ((c0 + n) * CHUNK).min(t));
        let gcum = empty(&q, &[b, hv, n, CHUNK]);
        let bet = empty(&q, &[b, hv, n, CHUNK]);
        let am = empty(&q, &[b, hv, n, CHUNK, CHUNK]);
        let tm = empty(&q, &[b, hv, n, CHUNK, CHUNK]);
        let qk = empty(&q, &[b, hv, n, CHUNK, CHUNK]);
        let uu = empty(&q, &[b, hv, n, CHUNK, d]);
        let ww = empty(&q, &[b, hv, n, CHUNK, d]);
        let triples = b * hv * n;
        let (gt0, gt1, gn) = (t0 as u32, t1 as u32, n as u32);
        let launch_dims = |units: usize| {
            let dim = CubeDim::new(&client, units);
            (calculate_cube_count_elemwise(&client, units, dim), dim)
        };
        let (cc, cd) = launch_dims(triples);
        gdn_prep_gates_kernel::launch(
            &client,
            cc,
            cd,
            g.clone().into_tensor_arg(),
            beta.clone().into_tensor_arg(),
            dt_bias.clone().into_tensor_arg(),
            a.clone().into_tensor_arg(),
            gcum.clone().into_tensor_arg(),
            bet.clone().into_tensor_arg(),
            t as u32,
            gt0,
            gt1,
            gn,
            hv as u32,
            u32::from(raw),
            triples as u32,
            CHUNK,
            elem,
        );
        let (cc, cd) = launch_dims(triples * CHUNK);
        gdn_prep_rows_kernel::launch(
            &client,
            cc,
            cd,
            q.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            gcum.clone().into_tensor_arg(),
            bet.clone().into_tensor_arg(),
            am.clone().into_tensor_arg(),
            qk.clone().into_tensor_arg(),
            t as u32,
            gt0,
            gt1,
            gn,
            hk as u32,
            hv as u32,
            (triples * CHUNK) as u32,
            d,
            CHUNK,
            elem,
        );
        let (cc, cd) = launch_dims(triples * CHUNK);
        gdn_prep_inverse_kernel::launch(
            &client,
            cc,
            cd,
            am.into_tensor_arg(),
            tm.clone().into_tensor_arg(),
            (triples * CHUNK) as u32,
            CHUNK,
            elem,
        );
        let (cc, cd) = launch_dims(triples * d);
        gdn_prep_uw_kernel::launch(
            &client,
            cc,
            cd,
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            gcum.clone().into_tensor_arg(),
            bet.into_tensor_arg(),
            tm.into_tensor_arg(),
            uu.clone().into_tensor_arg(),
            ww.clone().into_tensor_arg(),
            t as u32,
            gt0,
            gt1,
            gn,
            hk as u32,
            hv as u32,
            (triples * d) as u32,
            d,
            CHUNK,
            elem,
        );
        let next = if c0 + n == total_chunks {
            new_state.clone()
        } else {
            empty(&q, &[b, hv, d, d])
        };
        gdn_chunk_scan_kernel::launch(
            &client,
            CubeCount::Static((hv * (d / rows)) as u32, b as u32, 1),
            CubeDim::new_1d(rows as u32),
            q.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            gcum.into_tensor_arg(),
            qk.into_tensor_arg(),
            uu.into_tensor_arg(),
            ww.into_tensor_arg(),
            state.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            next.clone().into_tensor_arg(),
            t as u32,
            t0 as u32,
            t1 as u32,
            n as u32,
            hk as u32,
            hv as u32,
            scale,
            d,
            CHUNK,
            rows,
            elem,
        );
        state = next;
        c0 += n;
    }
}

/// The scope args of the step launchers: `[b, t, hk, hv, d, raw]`.
fn step_args(dims: [usize; 5], raw: bool) -> [u32; 6] {
    let [b, t, hk, hv, d] = dims;
    [
        b as u32,
        t as u32,
        hk as u32,
        hv as u32,
        d as u32,
        u32::from(raw),
    ]
}

/// A [`WarpTile`] of [`GdnCubeOps::gdn_cube_step`]'s plane path (launcher `gdn.scan`, args `[b, t,
/// hk, hv, d, raw, scale bits, lanes, planes, gates]`): `ins` = `[q, k, v, g, beta, dt_bias, a]`,
/// `state` contiguous; `outs` = `[out [b, t, hv, d], new_state [b, hv, d, d]]` written.
pub(crate) fn scan_into(
    ins: [&CubeTensor; 7],
    state: &CubeTensor,
    outs: [&CubeTensor; 2],
    dims: [usize; 5],
    raw: bool,
    tile: WarpTile,
) {
    let [b, t, hk, hv, d] = dims;
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut args = step_args(dims, raw).to_vec();
    args.push(scale.to_bits());
    args.extend([tile.lanes, tile.planes, tile.gates].map(|x| x as u32));
    let _t = konyok_backend::ltrace::scope("gdn.scan", &args);
    let client = ins[0].client.clone();
    let [q, k, v, g, beta, bias, a] = ins.map(|x| into_contiguous(x.clone()).into_tensor_arg());
    let [state, out, new_state] = [state, outs[0], outs[1]].map(|x| x.clone().into_tensor_arg());
    let rows = tile.lanes * tile.planes;
    gdn_step_warp_kernel::launch(
        &client,
        CubeCount::Static((hv * (d / rows)) as u32, b as u32, 1),
        CubeDim::new_2d(32, tile.planes as u32),
        q,
        k,
        v,
        g,
        beta,
        bias,
        a,
        state,
        out,
        new_state,
        t as u32,
        hk as u32,
        hv as u32,
        u32::from(raw),
        scale,
        d,
        rows,
        d / 32,
        tile.lanes,
        tile.gates,
        f32::elem_type_native(),
    );
}

/// The prefill branch of [`GdnCubeOps::gdn_cube_step`] where [`step_tile`] gives `tile` = (planes
/// per cube, rows per plane, tokens per tile) (launcher `gdn.step_tile`, args `[b, t, hk, hv, d,
/// raw]`): bindings as [`scan_into`].
pub(crate) fn step_tile_into(
    ins: [&CubeTensor; 7],
    state: &CubeTensor,
    outs: [&CubeTensor; 2],
    dims: [usize; 5],
    raw: bool,
    tile: (usize, usize, usize),
) {
    let _t = konyok_backend::ltrace::scope("gdn.step_tile", &step_args(dims, raw));
    let [b, t, hk, hv, d] = dims;
    let (warps, rpw, tile) = tile;
    let [q, k, v, g, beta, dt_bias, a] = ins.map(|x| into_contiguous(x.clone()));
    let [out, new_state] = outs;
    let scale = 1.0f32 / (d as f32).sqrt();
    gdn_step_tile_kernel::launch(
        &q.client.clone(),
        CubeCount::Static((hv * (d / (warps * rpw))) as u32, b as u32, 1),
        CubeDim::new_2d(32, warps as u32),
        q.into_tensor_arg(),
        k.into_tensor_arg(),
        v.into_tensor_arg(),
        g.into_tensor_arg(),
        beta.into_tensor_arg(),
        dt_bias.into_tensor_arg(),
        a.into_tensor_arg(),
        state.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        new_state.clone().into_tensor_arg(),
        t as u32,
        hk as u32,
        hv as u32,
        u32::from(raw),
        scale,
        d,
        warps,
        rpw,
        tile,
        d / 32,
        f32::elem_type_native(),
    );
}

/// The token-by-token branch of [`GdnCubeOps::gdn_cube_step`] (launcher `gdn.step`, args `[b, t,
/// hk, hv, d, raw, serial]`): `gdn_step_kernel`, where `serial` or no plane schedule runs.
/// Bindings as [`scan_into`].
pub(crate) fn step_into(
    ins: [&CubeTensor; 7],
    state: &CubeTensor,
    outs: [&CubeTensor; 2],
    dims: [usize; 5],
    raw: bool,
    serial: bool,
) {
    let [b0, t0, hk0, hv0, d0, raw0] = step_args(dims, raw);
    let _t =
        konyok_backend::ltrace::scope("gdn.step", &[b0, t0, hk0, hv0, d0, raw0, u32::from(serial)]);
    let [b, t, hk, hv, d] = dims;
    let [q, k, v, g, beta, dt_bias, a] = ins.map(|x| into_contiguous(x.clone()));
    let [out, new_state] = outs;
    let client = q.client.clone();
    let scale = 1.0f32 / (d as f32).sqrt();
    let rows = rows_per_cube(d);
    gdn_step_kernel::launch(
        &client,
        CubeCount::Static((hv * (d / rows)) as u32, b as u32, 1),
        CubeDim::new_1d(rows as u32),
        q.into_tensor_arg(),
        k.into_tensor_arg(),
        v.into_tensor_arg(),
        g.into_tensor_arg(),
        beta.into_tensor_arg(),
        dt_bias.into_tensor_arg(),
        a.into_tensor_arg(),
        state.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        new_state.clone().into_tensor_arg(),
        t as u32,
        hk as u32,
        hv as u32,
        u32::from(raw),
        scale,
        d,
        rows,
        f32::elem_type_native(),
    );
}

/// The launch of [`GdnCubeOps::conv_qkv_cube`] (launcher `gdn.conv_qkv`, args `[t, channels, taps,
/// nk, nv, d, eps bits]`): `outs` = `[q [t·nk·d], k, v [t·nv·d], new_window [taps − 1, channels]]` written.
pub(crate) fn conv_qkv_into(
    x: &CubeTensor,
    window: &CubeTensor,
    weight: &CubeTensor,
    outs: [&CubeTensor; 4],
    heads: [usize; 3],
    eps: f32,
) {
    let [nk, nv, d] = heads;
    let s = x.meta.shape();
    let (t, ch) = (s[0], s[1]);
    let taps = weight.meta.shape()[1];
    let _t = konyok_backend::ltrace::scope(
        "gdn.conv_qkv",
        &[
            t as u32,
            ch as u32,
            taps as u32,
            nk as u32,
            nv as u32,
            d as u32,
            eps.to_bits(),
        ],
    );
    let [q, k, v, new_window] = outs;
    let threads = d.next_power_of_two().clamp(32, 256);
    let units = konyok_ops::cube::launch_units(&x.client, threads);
    conv_qkv_kernel::launch(
        &x.client.clone(),
        konyok_backend::cube_count(t * (2 * nk + nv)),
        CubeDim::new_1d(units as u32),
        into_contiguous(x.clone()).into_tensor_arg(),
        into_contiguous(window.clone()).into_tensor_arg(),
        into_contiguous(weight.clone()).into_tensor_arg(),
        q.clone().into_tensor_arg(),
        k.clone().into_tensor_arg(),
        v.clone().into_tensor_arg(),
        new_window.clone().into_tensor_arg(),
        t as u32,
        taps as u32,
        nk as u32,
        nv as u32,
        eps,
        d,
        threads,
        units,
    );
}

/// The launch of [`GdnCubeOps::short_conv_cube`] (launcher `gdn.short_conv`, args `[b, t, ch,
/// taps]`): `outs` = `[out [b, t, ch], new_window [b, taps − 1, ch]]` written; no launch when
/// there is no unit or no tap.
pub(crate) fn short_conv_into(
    x: &CubeTensor,
    window: &CubeTensor,
    weight: &CubeTensor,
    outs: [&CubeTensor; 2],
) {
    let s = x.meta.shape();
    let (b, t, ch) = (s[0], s[1], s[2]);
    let taps = weight.meta.shape()[1];
    let _t = konyok_backend::ltrace::scope(
        "gdn.short_conv",
        &[b as u32, t as u32, ch as u32, taps as u32],
    );
    let [out, new_window] = outs;
    let w = taps.saturating_sub(1);
    let win_units = b * w * ch;
    let n = (b * t * ch).max(win_units);
    if n == 0 || taps == 0 {
        return;
    }
    let client = x.client.clone();
    let cube_dim = CubeDim::new(&client, n);
    let cube_count = calculate_cube_count_elemwise(&client, n, cube_dim);
    short_conv_kernel::launch(
        &client,
        cube_count,
        cube_dim,
        into_contiguous(x.clone()).into_tensor_arg(),
        into_contiguous(window.clone()).into_tensor_arg(),
        into_contiguous(weight.clone()).into_tensor_arg(),
        out.clone().into_tensor_arg(),
        new_window.clone().into_tensor_arg(),
        t as u32,
        ch as u32,
        taps as u32,
        win_units as u32,
        f32::elem_type_native(),
    );
}

/// Kernel launch limits the plugins check before dispatching (shared memory and unrolled rows).
fn check_cube_shape(shape: &GdnShape) -> Result<()> {
    if shape.d_state > 256 {
        return Err(Error::Unsupported(format!(
            "gdn cube kernels: d_state {} > 256",
            shape.d_state
        )));
    }
    Ok(())
}

fn gates_parts(
    shape: &GdnShape,
    gates: GdnGates,
    device: &burn::tensor::Device,
) -> (BTensor<3>, BTensor<3>, BTensor<1>, BTensor<1>, bool) {
    match gates {
        GdnGates::Activated { g, beta } => (
            g,
            beta,
            BTensor::zeros([shape.n_v_heads], device),
            BTensor::zeros([shape.n_v_heads], device),
            false,
        ),
        GdnGates::Raw {
            alpha,
            beta,
            dt_bias,
            a,
        } => (alpha, beta, dt_bias, a, true),
    }
}

/// Which extension op [`run_gdn`] calls.
#[derive(Debug, Clone, Copy)]
enum Op {
    /// `gdn_cube_step`: the plane-per-row kernel where it runs, else the serial one
    Step,
    /// `gdn_cube_step` forced onto the unit-per-row kernel (`gdn_step_kernel`)
    StepSerial,
    Chunked,
}

fn run_gdn(shape: &GdnShape, inputs: GdnInputs, op: Op) -> Result<(BTensor<4>, BTensor<4>)> {
    validate_gdn(shape, &inputs)?;
    check_cube_shape(shape)?;
    let device = inputs.q.device();
    let (g, beta, dt_bias, a, raw) = gates_parts(shape, inputs.gates, &device);
    konyok_core::guard::catch("gdn cube kernel", || {
        let (q, k, v) = (
            inputs.q.into_dispatch(),
            inputs.k.into_dispatch(),
            inputs.v.into_dispatch(),
        );
        let (g, beta) = (g.into_dispatch(), beta.into_dispatch());
        let (dt_bias, a) = (dt_bias.into_dispatch(), a.into_dispatch());
        let state = inputs.state.into_dispatch();
        let (o, s) = match op {
            Op::Step | Op::StepSerial => <Dispatch as GdnCubeOps>::gdn_cube_step(
                q,
                k,
                v,
                g,
                beta,
                dt_bias,
                a,
                state,
                raw,
                matches!(op, Op::StepSerial),
            ),
            Op::Chunked => {
                <Dispatch as GdnCubeOps>::gdn_cube_chunked(q, k, v, g, beta, dt_bias, a, state, raw)
            }
        };
        Ok((BTensor::from_dispatch(o), BTensor::from_dispatch(s)))
    })
}

/// [`GdnKernel::decode_fused`] for the cube step kernels: `None` where the fused kernel cannot
/// run (no 32-lane planes, an unusual shape) or `konyok_ops` fusion `gdn_decode` is off.
fn run_decode_fused(
    shape: &GdnShape,
    inp: &GdnDecodeInputs,
    ctx: &KernelCtx,
) -> Result<Option<GdnDecodeOut>> {
    shape.check()?;
    check_cube_shape(shape)?;
    let device = inp.state.device();
    let fused = |f| konyok_ops::tensor::use_fused(&device, f);
    use konyok_ops::tensor::Fusion;
    if !(fused(Fusion::GdnDecode) && fused(Fusion::GdnQkv) && fused(Fusion::NormGated)) {
        return Ok(None);
    }
    let (d, nk, nv, taps) = (
        shape.d_state,
        shape.n_k_heads,
        shape.n_v_heads,
        shape.d_conv,
    );
    let ch = shape.conv_channels();
    let fits = match device.as_dispatch() {
        DispatchDevice::Cube(dev) => decode_planes(&dev.client(), d).is_some(),
        _ => false,
    };
    let shapes_ok = taps >= 2
        && inp.qkv.dims() == [1, ch]
        && inp.window.dims() == [taps - 1, ch]
        && inp.conv_w.dims() == [ch, taps]
        && inp.z.dims() == [1, nv * d]
        && inp.dt_bias.dims() == [nv]
        && inp.a.dims() == [nv]
        && inp.state.dims() == [nv, d, d]
        && inp.norm_w.dims() == [d];
    if !fits && shapes_ok && d <= 256 && konyok_ops::graph::persistent() {
        return run_decode_serial(shape, inp, ctx);
    }
    if !fits || !shapes_ok {
        return Ok(None);
    }
    let (alpha, beta) = match &inp.gates {
        DecodeGates::Raw { alpha, beta }
            if inp.out_hadamard.is_none() && !konyok_ops::graph::persistent() =>
        {
            (alpha, beta)
        }
        _ => return run_decode_fused_direct(shape, inp, ctx),
    };
    if alpha.dims() != [1, nv] || beta.dims() != [1, nv] {
        return Ok(None);
    }
    konyok_core::guard::catch("gdn cube decode kernel", || {
        let (y, w, st) = <Dispatch as GdnCubeOps>::gdn_cube_decode_fused(
            inp.qkv.clone().into_dispatch(),
            inp.window.clone().into_dispatch(),
            inp.conv_w.clone().into_dispatch(),
            inp.z.clone().into_dispatch(),
            alpha.clone().into_dispatch(),
            beta.clone().into_dispatch(),
            inp.dt_bias.clone().into_dispatch(),
            inp.a.clone().into_dispatch(),
            inp.state.clone().into_dispatch(),
            inp.norm_w.clone().into_dispatch(),
            nk,
            inp.l2_eps,
            inp.norm_eps,
        );
        Ok(Some((
            BTensor::<1>::from_dispatch(y).reshape([1, nv * d]),
            BTensor::<1>::from_dispatch(w).reshape([taps - 1, ch]),
            BTensor::<1>::from_dispatch(st).reshape([nv, d, d]),
            None,
        )))
    })
}

/// Task R03-g32b (S): [`run_decode_fused`]'s path for a persistent decode step
/// (`konyok_ops::graph::persistent()`) where [`decode_planes`] is `None` (`d` not a multiple of 32, a
/// runtime without 32-lane planes such as the CubeCL CPU) and `d <= 256`; the caller above already
/// checked `shapes_ok` and the three fusions. Today such a step falls back to the composed GDN path
/// in konyok-exec, whose new state tensors change the graph runner's buffer keys every step, so a tiny
/// qwen35 (`ssm.state_size` 16) never records on CUDA (`replay/step.rs` says so since part (a)).
///
/// Recipe (this function only; the composition's own launches, so the same bits — verified
/// 12-11 on cube-cpu: the accept goes green with this body):
/// 1. Bind `(d, nk, nv, taps)` and `ch = shape.conv_channels()`. Decline (`Ok(None)`) unless
///    `inp.gates` is `DecodeGates::Raw { alpha, beta }` with `[1, nv]` dims and
///    `inp.out_hadamard` is `None`; [`cube_of`] of `alpha`, `beta`, `inp.dt_bias`, `inp.a`,
///    `inp.state` (any `None` → `Ok(None)`). `let conv = crate::ShortConvRegistry::require(
///    "short_conv_cube")?;`
/// 2. Inside `konyok_core::guard::catch("gdn cube decode kernel (serial)", || { .. })`:
///    - conv + SiLU and the new window: `let (co, nw) = conv.forward(inp.qkv.clone().reshape([1,
///      1, ch]), inp.window.clone().reshape([1, taps - 1, ch]), inp.conv_w.clone(), ctx)?;`
///      (NOT `conv_qkv_into`: for one token it writes only the window's first row);
///    - q/k L2 norm: `konyok_ops::tensor::gdn_qkv(&co.reshape([1, ch]), nk, nv, d,
///      f64::from(inp.l2_eps))?` (`None` → `Ok(None)`), then [`cube_of`] of `q`, `k`, `v`;
///    - the step IN PLACE: `let state = into_contiguous(state); let out = empty(&q, &[nv * d]);`
///      `step_into([&q, &k, &v, &alpha, &beta, &dt_bias, &a], &state, [&out, &state],
///      [1, 1, nk, nv, d], true, true)` (`serial = true`: `gdn_step_kernel`, one unit per row,
///      which reads its whole row before writing it, so binding the state twice is safe — as the
///      plane kernel's `in_place` in `launch_decode_fused`);
///    - `y = konyok_ops::tensor::rms_norm_gated(BTensor::<1>::from_primitive::<CubeBackend>(out)
///      .reshape([nv, d]), inp.norm_w.clone(), inp.z.clone().reshape([nv, d]),
///      f64::from(inp.norm_eps))?.reshape([1, nv * d])`;
///    - the window back into the buffer it was read from: `konyok_ops::graph::copy_into(&nw.reshape(
///      [taps - 1, ch]), &inp.window)`, `false` → `Err(Error::Internal("gdn decode: in-place
///      window copy declined".into()))`;
///    - `Ok(Some((y, inp.window.clone(), inp.state.clone(), None)))`.
/// 3. Delete the stub line. Nothing else changes (not the call site above, not tests, `mk/`,
///    `plan/*`, `metal/*`).
///
/// Must stay green: `cargo test -p konyok-gdn --features konyok-backend/cube-cpu --test kernels`.
fn run_decode_serial(
    shape: &GdnShape,
    inp: &GdnDecodeInputs,
    ctx: &KernelCtx,
) -> Result<Option<GdnDecodeOut>> {
    let (d, nk, nv, taps) = (
        shape.d_state,
        shape.n_k_heads,
        shape.n_v_heads,
        shape.d_conv,
    );
    let ch = shape.conv_channels();
    let (alpha, beta) = match &inp.gates {
        DecodeGates::Raw { alpha, beta } if alpha.dims() == [1, nv] && beta.dims() == [1, nv] => {
            (alpha, beta)
        }
        _ => return Ok(None),
    };
    if inp.out_hadamard.is_some() {
        return Ok(None);
    }
    let (Some(alpha), Some(beta), Some(dt_bias), Some(a), Some(state)) = (
        cube_of(alpha.clone()),
        cube_of(beta.clone()),
        cube_of(inp.dt_bias.clone()),
        cube_of(inp.a.clone()),
        cube_of(inp.state.clone()),
    ) else {
        return Ok(None);
    };
    let conv = crate::ShortConvRegistry::require("short_conv_cube")?;
    konyok_core::guard::catch("gdn cube decode kernel (serial)", || {
        let (co, nw) = conv.forward(
            inp.qkv.clone().reshape([1, 1, ch]),
            inp.window.clone().reshape([1, taps - 1, ch]),
            inp.conv_w.clone(),
            ctx,
        )?;
        let Some((q, k, v)) =
            konyok_ops::tensor::gdn_qkv(&co.reshape([1, ch]), nk, nv, d, f64::from(inp.l2_eps))?
        else {
            return Ok(None);
        };
        let (Some(q), Some(k), Some(v)) = (cube_of(q), cube_of(k), cube_of(v)) else {
            return Ok(None);
        };
        let state = into_contiguous(state);
        let out = empty(&q, &[nv * d]);
        step_into(
            [&q, &k, &v, &alpha, &beta, &dt_bias, &a],
            &state,
            [&out, &state],
            [1, 1, nk, nv, d],
            true,
            true,
        );
        let y = konyok_ops::tensor::rms_norm_gated(
            BTensor::<1>::from_primitive::<CubeBackend>(out).reshape([nv, d]),
            inp.norm_w.clone(),
            inp.z.clone().reshape([nv, d]),
            f64::from(inp.norm_eps),
        )?
        .reshape([1, nv * d]);
        if !konyok_ops::graph::copy_into(&nw.reshape([taps - 1, ch]), &inp.window) {
            return Err(Error::Internal(
                "gdn decode: in-place window copy declined".into(),
            ));
        }
        Ok(Some((y, inp.window.clone(), inp.state.clone(), None)))
    })
}

/// mmvf's `block_size` for `cols` columns (`konyok_quant::cube::plain::mmvf_block_size`, the GEMV
/// order the gate weights must follow): the size in 32..=256 (step 32) with the fewest
/// `ceil(cols / (2·block_size))` sweeps, ties keep the smaller one.
pub(crate) fn mmvf_block_size(cols: usize) -> usize {
    let mut best = 32;
    let mut niter_best = cols.div_ceil(64);
    let mut bs = 64;
    while bs <= 256 {
        let niter = cols.div_ceil(2 * bs);
        if niter < niter_best {
            niter_best = niter;
            best = bs;
        }
        bs += 32;
    }
    best
}

/// [`run_decode_fused`] on the CubeCL primitives directly: the gates computed in the kernel
/// ([`DecodeGates::Gemv`]) and/or ssm_out's Hadamard fused in ([`GdnDecodeInputs::out_hadamard`]).
/// `None` where that cannot reproduce the stand-alone kernels' bits. Gemv: a runtime with f64
/// where `qmatmul_plain_cube` then accumulates in f64 (not CUDA's f32 decode default,
/// `konyok_ops::numerics::plain_decode_f32`), fewer than `2 · nthreads` units per cube, an
/// odd `k`, a type other than F32 / BF16, a short upload. Hadamard: no device-scope storage
/// sync, a block that is not a multiple of `d` dividing `n_v · d`, a permutation that does not
/// move whole heads.
/// Whether `qmatmul_plain_cube`'s decode GEMV accumulates in f32 on `client` under `numerics`
/// (CUDA's f32 decode default, else `Accum::for_profile`: no f64 on the runtime, or `F32` / `TorchF32` on Vulkan `wgpu<spirv>`,
/// `KONYOK_PLAIN_ACC=f32|f64` overriding) — the in-kernel gate GEMV reproduces its bits then.
fn plain_acc_f32(client: &cubecl::client::Client, numerics: NumericsProfile) -> bool {
    use cubecl::ir::{ElemType, FloatKind};
    if konyok_ops::numerics::plain_decode_f32(client.name(), numerics == NumericsProfile::GgmlCuda)
    {
        return true;
    }
    match konyok_ops::knobs::kernels::get().plain_acc.as_deref() {
        Some("f32") => return true,
        Some("f64") => return false,
        _ => {}
    }
    if matches!(numerics, NumericsProfile::F32 | NumericsProfile::TorchF32)
        && client.name() == "wgpu<spirv>"
    {
        return true;
    }
    !client
        .properties()
        .supports_type(ElemType::Float(FloatKind::F64))
}

fn run_decode_fused_direct(
    shape: &GdnShape,
    inp: &GdnDecodeInputs,
    ctx: &KernelCtx,
) -> Result<Option<GdnDecodeOut>> {
    let numerics = ctx.numerics;
    let (d, nk, nv, taps) = (
        shape.d_state,
        shape.n_k_heads,
        shape.n_v_heads,
        shape.d_conv,
    );
    let ch = shape.conv_channels();
    let Some(state) = cube_of(inp.state.clone()) else {
        return Ok(None);
    };
    let client = state.client.clone();
    let planes = decode_planes(&client, d).unwrap_or(4);
    let gates = match &inp.gates {
        DecodeGates::Raw { alpha, beta } => {
            if alpha.dims() != [1, nv] || beta.dims() != [1, nv] {
                return Ok(None);
            }
            let (Some(alpha), Some(beta)) = (cube_of(alpha.clone()), cube_of(beta.clone())) else {
                return Ok(None);
            };
            DecodeGateArgs::Raw { alpha, beta }
        }
        DecodeGates::Gemv(g) => {
            let elem = match g.dtype {
                konyok_core::DType::F32 => 0u32,
                konyok_core::DType::BF16 => 2u32,
                _ => return Ok(None),
            };
            let k = g.k;
            let nthreads = mmvf_block_size(k);
            let words = |n: usize| if elem == 0 { n } else { n.div_ceil(2) };
            let [wa_len] = g.w_alpha.dims();
            let [wb_len] = g.w_beta.dims();
            let hw = &client.properties().hardware;
            if g.x.dims() != [1, k]
                || k == 0
                || !k.is_multiple_of(2)
                || wa_len < words(nv * k)
                || wb_len < words(nv * k)
                || !plain_acc_f32(&client, numerics)
                || 32 * planes < 2 * nthreads
                || (hw.max_units_per_cube as usize) < 2 * nthreads
            {
                return Ok(None);
            }
            let (Some(wa), Some(wb), Some(xg)) = (
                cube_of_int(g.w_alpha.clone()),
                cube_of_int(g.w_beta.clone()),
                cube_of(g.x.clone()),
            ) else {
                return Ok(None);
            };
            DecodeGateArgs::Gemv {
                wa,
                wb,
                x: xg,
                k,
                nthreads,
                elem,
            }
        }
    };
    let had = match &inp.out_hadamard {
        None => None,
        Some(oh) => {
            let n = nv * d;
            let (nk_p, rep) = match oh.perm {
                None => (1, 1),
                Some((hd, pnk, rep)) if rep <= 1 => {
                    let _ = (hd, pnk);
                    (1, 1)
                }
                Some((hd, pnk, rep)) if hd == d && pnk * rep == nv => (pnk, rep),
                Some(_) => return Ok(None),
            };
            let blocks = n / oh.block.max(1);
            if oh.block == 0
                || !oh.block.is_multiple_of(d)
                || !n.is_multiple_of(oh.block)
                || oh.block > 4096
                || !client.properties().features.device_memory_scope
                || oh.signs.as_ref().is_some_and(|t| t.dims() != [n])
            {
                return Ok(None);
            }
            let Some((counters, ctr_off)) = block_counters(&inp.state.device(), oh.slot, blocks, n)
            else {
                return Ok(None);
            };
            let signs = match &oh.signs {
                Some(t) => match cube_of(t.clone()) {
                    Some(c) => Some(c),
                    None => return Ok(None),
                },
                None => None,
            };
            Some(OutHadamardArgs {
                signs,
                nk: nk_p,
                rep,
                block: oh.block,
                counters,
                ctr_off,
            })
        }
    };
    let (Some(x), Some(window), Some(conv_w), Some(z)) = (
        cube_of(inp.qkv.clone()),
        cube_of(inp.window.clone()),
        cube_of(inp.conv_w.clone()),
        cube_of(inp.z.clone()),
    ) else {
        return Ok(None);
    };
    let (Some(dt_bias), Some(a), Some(norm_w)) = (
        cube_of(inp.dt_bias.clone()),
        cube_of(inp.a.clone()),
        cube_of(inp.norm_w.clone()),
    ) else {
        return Ok(None);
    };
    let in_place = konyok_ops::graph::persistent();
    konyok_core::guard::catch("gdn cube decode kernel (direct)", || {
        let (y, w, st, xt) = launch_decode_fused(
            x,
            window,
            conv_w,
            z,
            gates,
            dt_bias,
            a,
            state,
            norm_w,
            had,
            nk,
            inp.l2_eps,
            inp.norm_eps,
            in_place,
        );
        let w = BTensor::<1>::from_primitive::<CubeBackend>(w).reshape([taps - 1, ch]);
        let (w, st) = if in_place {
            if !konyok_ops::graph::copy_into(&w, &inp.window) {
                return Err(Error::Internal(
                    "gdn decode: in-place window copy declined".into(),
                ));
            }
            (inp.window.clone(), inp.state.clone())
        } else {
            (
                w,
                BTensor::<1>::from_primitive::<CubeBackend>(st).reshape([nv, d, d]),
            )
        };
        Ok(Some((
            BTensor::<1>::from_primitive::<CubeBackend>(y).reshape([1, nv * d]),
            w,
            st,
            xt.map(|t| BTensor::<1>::from_primitive::<CubeBackend>(t).reshape([1, nv * d])),
        )))
    })
}

/// [`block_counters`]' buffers, one per device, and `konyok_backend::lost_work` when they were made.
struct Counters {
    lost: u64,
    buffers: Vec<(burn::tensor::Device, BTensor<1, burn::tensor::Int>)>,
}

static COUNTERS: std::sync::Mutex<Counters> = std::sync::Mutex::new(Counters {
    lost: 0,
    buffers: Vec::new(),
});

/// Drop `device`'s [`block_counters`]: the next fused GDN decode allocates zeroed ones. After a
/// refused graph capture (R03-mt3) the counters the window's launches used carry the failure
/// (CubeCL claims them) and every later fused decode reading them would be skipped; fresh ones
/// carry none. The caller holds the capture lock (`konyok_ops::graph::capture_guard`): no launch
/// of another thread uses the counters meanwhile.
pub fn release_block_counters(device: &burn::tensor::Device) {
    COUNTERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .buffers
        .retain(|(d, _)| d != device);
}

/// Zeroed `u32` block counters of the fused GDN decode's Hadamard, one region of `blocks` per
/// layer slot (a slot's counters are reused a token later, after its kernel has reset them), per
/// device, until the GPU loses work (a launch that stopped half way leaves its counters wrong).
/// The `values` words after [`SHARED_WORDS`] carry the values themselves from one cube to another.
/// `None` past either part.
fn block_counters(
    device: &burn::tensor::Device,
    slot: usize,
    blocks: usize,
    values: usize,
) -> Option<(CubeTensor, usize)> {
    let off = slot.checked_mul(blocks)?;
    if off + blocks > SHARED_WORDS || SHARED_WORDS + values > COUNTER_WORDS {
        return None;
    }
    let lost = konyok_backend::lost_work();
    let mut all = COUNTERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if all.lost != lost {
        all.buffers.clear();
        all.lost = lost;
    }
    let t = match all.buffers.iter().find(|(d, _)| d == device) {
        Some((_, t)) => t.clone(),
        None => {
            let t = BTensor::<1, burn::tensor::Int>::zeros([COUNTER_WORDS], device);
            all.buffers.push((device.clone(), t.clone()));
            t
        }
    };
    Some((cube_of_int(t)?, off))
}

/// Words of [`block_counters`] per device.
pub(crate) const COUNTER_WORDS: usize = 16384;

/// Where the values cubes hand to each other start in [`block_counters`]; the counters are before.
pub(crate) const SHARED_WORDS: usize = 4096;

/// The CubeCL primitive of a float tensor (`None` off CubeCL).
fn cube_of<const D: usize>(t: BTensor<D>) -> Option<CubeTensor> {
    t.try_into_primitive::<CubeBackend>().ok()
}

/// The CubeCL primitive of an int tensor (`None` off CubeCL).
fn cube_of_int(t: BTensor<1, burn::tensor::Int>) -> Option<CubeTensor> {
    t.try_into_primitive::<CubeBackend>().ok()
}

/// The gates of [`launch_decode_fused`]: given (`Raw`), or computed in the kernel from the plain
/// `ssm_alpha` / `ssm_beta` weights (`Gemv`, `konyok_quant` `plain_gemv`'s order; `elem` 0 = F32,
/// 2 = BF16 words, `nthreads` mmvf's block size for `k`).
#[allow(clippy::large_enum_variant)]
pub(crate) enum DecodeGateArgs {
    Raw {
        alpha: CubeTensor,
        beta: CubeTensor,
    },
    Gemv {
        wa: CubeTensor,
        wb: CubeTensor,
        x: CubeTensor,
        k: usize,
        nthreads: usize,
        elem: u32,
    },
}

#[allow(clippy::too_many_arguments)]
fn launch_decode_fused(
    x: CubeTensor,
    window: CubeTensor,
    weight: CubeTensor,
    z: CubeTensor,
    gates: DecodeGateArgs,
    dt_bias: CubeTensor,
    a: CubeTensor,
    state: CubeTensor,
    norm_w: CubeTensor,
    had: Option<OutHadamardArgs>,
    n_k_heads: usize,
    l2_eps: f32,
    norm_eps: f32,
    in_place: bool,
) -> (CubeTensor, CubeTensor, CubeTensor, Option<CubeTensor>) {
    let ws = window.meta.shape();
    let (w, channels) = (ws[0], ws[1]);
    let ss = state.meta.shape();
    let (hv, d) = (ss[0], ss[1]);
    let y = empty(&x, &[hv * d]);
    let new_window = empty(&x, &[w, channels]);
    let state = into_contiguous(state);
    let new_state = if in_place {
        state.clone()
    } else {
        empty(&x, &[hv, d, d])
    };
    let xt = had.as_ref().map(|_| empty(&x, &[hv * d]));
    decode_fused_into(
        [&x, &window, &weight, &z, &dt_bias, &a, &norm_w],
        gates,
        &state,
        had,
        [&y, &new_window, &new_state],
        xt.as_ref(),
        n_k_heads,
        l2_eps,
        norm_eps,
    );
    (y, new_window, new_state, xt)
}

/// The launch of [`launch_decode_fused`] (launcher `gdn.decode_fused`, args `[n_k_heads, hv, d,
/// channels, taps, gemv k (0: raw gates), elem, block (0: no Hadamard), nk, rep, signs, ctr_off
/// (the layer slot's first block counter, 0 without Hadamard), l2_eps bits, norm_eps bits]`): `ins` =
/// `[x, window, weight, z, dt_bias, a, norm_w]`, `state` contiguous; `outs` = `[y [hv·d],
/// new_window [taps − 1, channels], new_state [hv, d, d]]` (`new_state` may be `state`) and `xt`
/// `[hv·d]` (with `had`) written; the unused bindings' placeholders are allocated here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_fused_into(
    ins: [&CubeTensor; 7],
    gates: DecodeGateArgs,
    state: &CubeTensor,
    had: Option<OutHadamardArgs>,
    outs: [&CubeTensor; 3],
    xt: Option<&CubeTensor>,
    n_k_heads: usize,
    l2_eps: f32,
    norm_eps: f32,
) {
    let [x, window, weight, z, dt_bias, a, norm_w] = ins;
    let [y, new_window, new_state] = outs;
    let ws = window.meta.shape();
    let channels = ws[1];
    let taps = weight.meta.shape()[1];
    let ss = state.meta.shape();
    let (hv, d) = (ss[0], ss[1]);
    let _t = {
        let (kg, elem) = match &gates {
            DecodeGateArgs::Raw { .. } => (0, 0),
            DecodeGateArgs::Gemv { k, elem, .. } => (*k as u32, *elem),
        };
        let (block, nk, rep, signs, ctr_off) = match &had {
            Some(h) => (
                h.block as u32,
                h.nk as u32,
                h.rep as u32,
                u32::from(h.signs.is_some()),
                h.ctr_off as u32,
            ),
            None => (0, 1, 1, 0, 0),
        };
        konyok_backend::ltrace::scope(
            "gdn.decode_fused",
            &[
                n_k_heads as u32,
                hv as u32,
                d as u32,
                channels as u32,
                taps as u32,
                kg,
                elem,
                block,
                nk,
                rep,
                signs,
                ctr_off,
                l2_eps.to_bits(),
                norm_eps.to_bits(),
            ],
        )
    };
    let (x, window, weight, z) = (x.clone(), window.clone(), weight.clone(), z.clone());
    let (dt_bias, a, norm_w) = (dt_bias.clone(), a.clone(), norm_w.clone());
    let state = state.clone();
    let client = x.client.clone();
    let planes = decode_planes(&client, d).unwrap_or(4);
    let (alpha, beta, wa, wb, xg, kg, gemv, nthreads, elem) = match gates {
        DecodeGateArgs::Raw { alpha, beta } => {
            let ph = kernel_output(
                client.clone(),
                x.device.clone(),
                Shape::from(vec![1]),
                DType::I32,
            );
            (
                into_contiguous(alpha),
                into_contiguous(beta),
                ph.clone(),
                ph,
                dt_bias.clone(),
                0,
                false,
                32,
                0,
            )
        }
        DecodeGateArgs::Gemv {
            wa,
            wb,
            x: xg,
            k,
            nthreads,
            elem,
        } => (
            dt_bias.clone(),
            dt_bias.clone(),
            into_contiguous(wa),
            into_contiguous(wb),
            into_contiguous(xg),
            k,
            true,
            nthreads,
            elem,
        ),
    };
    let (hsigns, counters, h_nk, h_rep, h_signs, ctr_off, hblock) = match had {
        Some(a) => {
            let has = a.signs.is_some();
            (
                a.signs
                    .map(into_contiguous)
                    .unwrap_or_else(|| dt_bias.clone()),
                a.counters,
                a.nk,
                a.rep,
                u32::from(has),
                a.ctr_off,
                a.block,
            )
        }
        None => {
            let ph = kernel_output(
                client.clone(),
                x.device.clone(),
                Shape::from(vec![1]),
                DType::I32,
            );
            (dt_bias.clone(), ph, 1, 1, 0, 0, d)
        }
    };
    let had_on = xt.is_some();
    let counters_len = counters.meta.shape().iter().product::<usize>();
    let xt_arg = xt.cloned().unwrap_or_else(|| empty(&x, &[1]));
    let q8 = xt
        .and_then(|t| konyok_ops::q8::wanted(t, hv * d))
        .filter(|_| hblock % 32 == 0);
    let (xq, xd, xs) = match &q8 {
        Some(buf) => konyok_ops::q8::views(buf, hv * d / 32),
        None => (xt_arg.clone(), xt_arg.clone(), xt_arg.clone()),
    };
    gdn_decode_fused_kernel::launch(
        &client,
        CubeCount::Static(hv as u32, 1, 1),
        CubeDim::new_2d(32, planes as u32),
        into_contiguous(x).into_tensor_arg(),
        into_contiguous(window).into_tensor_arg(),
        into_contiguous(weight).into_tensor_arg(),
        into_contiguous(z).into_tensor_arg(),
        alpha.into_tensor_arg(),
        beta.into_tensor_arg(),
        wa.into_tensor_arg(),
        wb.into_tensor_arg(),
        xg.into_tensor_arg(),
        into_contiguous(dt_bias).into_tensor_arg(),
        into_contiguous(a).into_tensor_arg(),
        state.into_tensor_arg(),
        into_contiguous(norm_w).into_tensor_arg(),
        hsigns.into_tensor_arg(),
        y.clone().into_tensor_arg(),
        new_window.clone().into_tensor_arg(),
        new_state.clone().into_tensor_arg(),
        xt_arg.into_tensor_arg(),
        // SAFETY: `counters` holds at least `ctr_off + n_v·d / block` u32 words (block_counters
        unsafe { BufferArg::from_raw_parts(counters.handle.clone(), counters_len) },
        xq.into_tensor_arg(),
        xd.into_tensor_arg(),
        xs.into_tensor_arg(),
        n_k_heads as u32,
        channels as u32,
        taps as u32,
        kg as u32,
        h_nk as u32,
        h_rep as u32,
        h_signs,
        1.0f32 / (hblock as f32).sqrt(),
        ctr_off as u32,
        l2_eps,
        norm_eps,
        1.0 / d as f32,
        1.0f32 / (d as f32).sqrt(),
        d,
        planes,
        d / 32,
        gemv,
        nthreads,
        elem,
        had_on,
        hblock,
        gate_gemv_iters(gemv, kg, nthreads),
        q8.is_some(),
    );
    if let (Some(t), Some(codes)) = (xt, &q8) {
        konyok_ops::q8::publish(t, codes);
    }
}

/// ssm_out's Hadamard for [`launch_decode_fused`]: `signs` `[n_v · d]`, the grouped permutation
/// `(nk, rep)` (`rep` 1: none), `block` a multiple of `d`, the block counters (`u32`, zero, one per
/// block from `ctr_off`, reset by the kernel).
pub(crate) struct OutHadamardArgs {
    pub(crate) signs: Option<CubeTensor>,
    pub(crate) nk: usize,
    pub(crate) rep: usize,
    pub(crate) block: usize,
    pub(crate) counters: CubeTensor,
    pub(crate) ctr_off: usize,
}

fn cube_priority(ctx: &KernelCtx, p: i32) -> Option<i32> {
    ctx.caps.cubecl_kernels.then_some(p)
}

/// `gdn_cube_step`: CubeCL token-by-token GDN (decode; prefill token by token).
#[derive(Debug, Clone, Copy)]
pub struct GdnCubeStep;

impl Plugin for GdnCubeStep {
    fn id(&self) -> &'static str {
        "gdn_cube_step"
    }
    fn description(&self) -> &'static str {
        "CubeCL GDN, token by token, a 32-lane plane per state row (CUDA), ggml lane-order dots"
    }
}

impl KernelPlugin for GdnCubeStep {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        cube_priority(ctx, PRIORITY_CUBE)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        matches!(profile, NumericsProfile::F32 | NumericsProfile::GgmlCuda)
    }
}

impl GdnKernel for GdnCubeStep {
    fn forward(
        &self,
        shape: &GdnShape,
        inputs: GdnInputs,
        _ctx: &KernelCtx,
    ) -> Result<(BTensor<4>, BTensor<4>)> {
        run_gdn(shape, inputs, Op::Step)
    }

    fn decode_fused(
        &self,
        shape: &GdnShape,
        inputs: &GdnDecodeInputs,
        ctx: &KernelCtx,
    ) -> Result<Option<GdnDecodeOut>> {
        run_decode_fused(shape, inputs, ctx)
    }
}

/// `gdn_cube_step_serial`: the step kernel with one unit per state row (`gdn_step_kernel`) on
/// every runtime — what `gdn_cube_step` runs where planes are not 32 lanes. Below every other cube
/// kernel: kept so the CUDA tests prove the plane-per-row kernel bit-identical to it and the bench
/// times both.
#[derive(Debug, Clone, Copy)]
pub struct GdnCubeStepSerial;

impl Plugin for GdnCubeStepSerial {
    fn id(&self) -> &'static str {
        "gdn_cube_step_serial"
    }
    fn description(&self) -> &'static str {
        "CubeCL GDN, token by token, one unit per state row (the 32-lane-plane kernel's fallback)"
    }
}

impl KernelPlugin for GdnCubeStepSerial {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        cube_priority(ctx, PRIORITY_CUBE - 10)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        matches!(profile, NumericsProfile::F32 | NumericsProfile::GgmlCuda)
    }
}

impl GdnKernel for GdnCubeStepSerial {
    fn forward(
        &self,
        shape: &GdnShape,
        inputs: GdnInputs,
        _ctx: &KernelCtx,
    ) -> Result<(BTensor<4>, BTensor<4>)> {
        run_gdn(shape, inputs, Op::StepSerial)
    }
}

/// `gdn_cube_chunked`: CubeCL chunk-64 WY/UT GDN for prefill; decode (seq 1) runs the step kernel.
#[derive(Debug, Clone, Copy)]
pub struct GdnCubeChunked;

impl Plugin for GdnCubeChunked {
    fn id(&self) -> &'static str {
        "gdn_cube_chunked"
    }
    fn description(&self) -> &'static str {
        "CubeCL GDN, chunk 64 WY/UT form for prefill (step kernel for single tokens)"
    }
}

impl KernelPlugin for GdnCubeChunked {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        cube_priority(ctx, PRIORITY_CUBE - 5)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        matches!(profile, NumericsProfile::F32 | NumericsProfile::GgmlCuda)
    }
}

impl GdnKernel for GdnCubeChunked {
    fn forward(
        &self,
        shape: &GdnShape,
        inputs: GdnInputs,
        _ctx: &KernelCtx,
    ) -> Result<(BTensor<4>, BTensor<4>)> {
        if inputs.q.dims()[1] <= 1 {
            return run_gdn(shape, inputs, Op::Step);
        }
        run_gdn(shape, inputs, Op::Chunked)
    }

    fn decode_fused(
        &self,
        shape: &GdnShape,
        inputs: &GdnDecodeInputs,
        ctx: &KernelCtx,
    ) -> Result<Option<GdnDecodeOut>> {
        run_decode_fused(shape, inputs, ctx)
    }
}

/// `short_conv_cube`: CubeCL short causal conv.
#[derive(Debug, Clone, Copy)]
pub struct ShortConvCube;

impl Plugin for ShortConvCube {
    fn id(&self) -> &'static str {
        "short_conv_cube"
    }
    fn description(&self) -> &'static str {
        "CubeCL short causal conv1d (ggml tap order), the next window written by the same kernel"
    }
}

impl KernelPlugin for ShortConvCube {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        cube_priority(ctx, PRIORITY_CUBE)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
}

impl ShortConvKernel for ShortConvCube {
    fn forward(
        &self,
        x: BTensor<3>,
        window: BTensor<3>,
        weight: BTensor<2>,
        _ctx: &KernelCtx,
    ) -> Result<(BTensor<3>, BTensor<3>)> {
        validate_conv(&x, &window, &weight)?;
        konyok_core::guard::catch("short conv cube kernel", || {
            let (out, new_window) = <Dispatch as GdnCubeOps>::short_conv_cube(
                x.into_dispatch(),
                window.into_dispatch(),
                weight.into_dispatch(),
            );
            Ok((
                BTensor::from_dispatch(out),
                BTensor::from_dispatch(new_window),
            ))
        })
    }

    fn forward_qkv(
        &self,
        x: BTensor<2>,
        window: BTensor<2>,
        weight: BTensor<2>,
        heads: [usize; 3],
        eps: f32,
        _ctx: &KernelCtx,
    ) -> Result<Option<(BTensor<3>, BTensor<3>, BTensor<3>, BTensor<2>)>> {
        let [nk, nv, d] = heads;
        let [t, ch] = x.dims();
        let [ch_w, taps] = weight.dims();
        let device = x.device();
        if !crate::knobs::kernels::get().conv_qkv
            || !konyok_ops::tensor::use_fused(&device, konyok_ops::tensor::Fusion::GdnQkv)
            || d == 0
            || d > 256
            || taps == 0
            || ch != (2 * nk + nv) * d
            || ch_w != ch
            || window.dims() != [taps - 1, ch]
            || t < taps - 1
            || [x.dtype(), window.dtype(), weight.dtype()]
                .iter()
                .any(|t| *t != DType::F32)
        {
            return Ok(None);
        }
        konyok_core::guard::catch("conv + qkv cube kernel", || {
            let (q, k, v, nw) = <Dispatch as GdnCubeOps>::conv_qkv_cube(
                x.into_dispatch(),
                window.into_dispatch(),
                weight.into_dispatch(),
                heads,
                eps,
            );
            Ok(Some((
                BTensor::<1>::from_dispatch(q).reshape([t, nk, d]),
                BTensor::<1>::from_dispatch(k).reshape([t, nk, d]),
                BTensor::<1>::from_dispatch(v).reshape([t, nv, d]),
                BTensor::from_dispatch(nw),
            )))
        })
    }
}

register!(GdnRegistry, GdnCubeStep);
register!(GdnRegistry, GdnCubeChunked);
register!(GdnRegistry, GdnCubeStepSerial);
register!(ShortConvRegistry, ShortConvCube);
