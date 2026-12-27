// SPDX-License-Identifier: Apache-2.0

//! Task M4-K04a (H): the router kernel `moe_route` moved verbatim (doc comment, `#[cube(launch_unchecked)]`,
//! `#[allow(clippy::too_many_arguments)]` and body) from `crates/konyok-quant/src/cube/moe_cube.rs`
//! lines 544–696 at `4c1df10` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs | sed -n '544,696p'`),
//! replacing the empty stub below. Same signature; nothing else changes. If the body names a helper
//! that does not exist in this file's scope, import it from the old module
//! (`crate::cube::kernels::..`) or, when it is a plain `#[cube]` helper, report it.
//!

use cubecl::prelude::*;
use konyok_backend::cubecl;

/// Router (see the module docs): one cube of `units` threads (a power of two) per token; thread
/// `tid` holds the probabilities of experts `tid + units·j`, `j < per`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_route(
    logits: &Tensor<f32>,
    ids: &mut Tensor<i32>,
    wts: &mut Tensor<f32>,
    n_expert: u32,
    k: u32,
    norm: u32,
    scaled: u32,
    scale: f32,
    #[comptime] units: usize,
    #[comptime] per: usize,
) {
    let t = CUBE_POS;
    let tid = UNIT_POS as usize;
    let ne = n_expert as usize;
    let kk = k as usize;
    let row = t * ne;
    let mut red = Shared::<[f32]>::new_slice(units);
    let mut redi = Shared::<[u32]>::new_slice(units);
    let mut p = Array::<f32>::new(per);
    let mut mx = f32::new(-3.0e38f32);
    #[unroll]
    for j in 0..per {
        let i = tid + units * j;
        let mut v = f32::new(-3.0e38f32);
        if i < ne {
            v = logits[row + i];
        }
        p[j] = v;
        if v > mx {
            mx = v;
        }
    }
    red[tid] = mx;
    sync_cube();
    #[unroll]
    for lv in 0..comptime![units.trailing_zeros() as usize] {
        let s = comptime![units >> (lv + 1)];
        if tid < s {
            let o = red[tid + s];
            if o > red[tid] {
                red[tid] = o;
            }
        }
        sync_cube();
    }
    let m = red[0];
    sync_cube();
    let mut part = 0.0f32;
    #[unroll]
    for j in 0..per {
        let i = tid + units * j;
        if i < ne {
            let e = (p[j] - m).exp();
            p[j] = e;
            part += e;
        }
    }
    red[tid] = part;
    sync_cube();
    #[unroll]
    for lv in 0..comptime![units.trailing_zeros() as usize] {
        let s = comptime![units >> (lv + 1)];
        if tid < s {
            let a = red[tid] + red[tid + s];
            red[tid] = a;
        }
        sync_cube();
    }
    let inv = 1.0f32 / red[0];
    sync_cube();
    #[unroll]
    for j in 0..per {
        let i = tid + units * j;
        if i < ne {
            let a = p[j] * inv;
            p[j] = a;
        } else {
            p[j] = -1.0f32;
        }
    }
    let mut sel = 0.0f32;
    let mut wsum = 0.0f32;
    for r in 0..kk {
        let mut bv = f32::new(-2.0f32);
        let mut bi = 0x7fff_ffffu32;
        #[unroll]
        for j in 0..per {
            if p[j] > bv {
                bv = p[j];
                bi = (tid + units * j) as u32;
            }
        }
        red[tid] = bv;
        redi[tid] = bi;
        sync_cube();
        #[unroll]
        for lv in 0..comptime![units.trailing_zeros() as usize] {
            let s = comptime![units >> (lv + 1)];
            if tid < s {
                let ov = red[tid + s];
                let oi = redi[tid + s];
                let cv = red[tid];
                let ci = redi[tid];
                let mut take = ov > cv;
                if ov == cv && oi < ci {
                    take = true;
                }
                if take {
                    red[tid] = ov;
                    redi[tid] = oi;
                }
            }
            sync_cube();
        }
        let gv = red[0];
        let gi = redi[0] as usize;
        sync_cube();
        #[unroll]
        for j in 0..per {
            if tid + units * j == gi {
                p[j] = -1.0f32;
            }
        }
        let weight = routed_weight(gi, ne, gv);
        if tid == r {
            sel = weight;
        }
        wsum += weight;
        if tid == 0 {
            ids[t * kk + r] = routed_id(gi, ne) as i32;
        }
    }
    if tid < kk {
        let mut wv = sel;
        if norm != 0 {
            let mut d = wsum;
            if d < 6.103_515_6e-5f32 {
                d = 6.103_515_6e-5f32;
            }
            wv /= d;
        }
        if scaled != 0 {
            wv *= scale;
        }
        wts[t * kk + tid] = wv;
    }
}

/// The expert a router slot records: `winner`, or expert 0 when no probability was in range
/// (NaN logits make every probability NaN, so a padding slot or the initial id wins). Never an
/// id past `ne`.
#[cube]
fn routed_id(winner: usize, ne: usize) -> usize {
    let mut id = winner;
    if winner >= ne {
        id = 0;
    }
    id
}

/// The weight of that slot: `prob`, or 0 when [`routed_id`] replaced the winner.
#[cube]
fn routed_weight(winner: usize, ne: usize, prob: f32) -> f32 {
    let mut weight = prob;
    if winner >= ne {
        weight = 0.0f32;
    }
    weight
}
