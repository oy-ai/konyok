// SPDX-License-Identifier: Apache-2.0

//! Task B17c-hc_mix_indep (T-B): the eval of brick `hc_mix` for this variant, called by `hc_mix.rs`
//! (`infer` stays there); accept `cargo test -p konyok-bricks --test b_hc_mix_indep`. Reference: hy:model.rs:215-245.

use super::hc_mix::prep;
use super::hc_mix_sinkhorn::{dot, rms_norm, sigmoid};
use crate::attr::prelude::*;

/// `hc_mix::eval` for this variant: same arguments, same results.
pub fn eval(
    a: &Attrs,
    ins: &[HostVal],
    w: &[Option<HostW<'_>>],
    _: Option<&mut HostState>,
    _: &[SeqRows],
) -> Result<Vec<HostVal>> {
    let p = prep(a, ins, w)?;
    let (x, nt, fnw, base, scale) = (p.x, p.t, &p.w[0], &p.w[1], &p.w[2]);
    let (n, hc) = (p.e, p.l);
    let mut flat = x.to_vec();
    for r in flat.chunks_mut(hc * n) {
        rms_norm(r, p.c.norm_eps);
    }
    let nm = 2 * hc;
    let m: Vec<f32> = flat
        .chunks(hc * n)
        .flat_map(|r| (0..nm).map(|j| dot(&fnw[j * hc * n..(j + 1) * hc * n], r)))
        .collect();
    let mut data = vec![0f32; nt * nm];
    for t in 0..nt {
        let mt = &m[t * nm..(t + 1) * nm];
        for h in 0..hc {
            data[t * nm + h] = sigmoid(mt[h] * scale[0] + base[h]) + p.c.eps;
            data[t * nm + hc + h] =
                p.c.mag * sigmoid(mt[hc + h] * scale[1] + base[hc + h]) + p.c.eps;
        }
    }
    Ok(vec![HostVal::F32 {
        shape: vec![nt, nm],
        data,
    }])
}
