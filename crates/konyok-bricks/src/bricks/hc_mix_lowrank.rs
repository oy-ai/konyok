// SPDX-License-Identifier: Apache-2.0

//! Task B17d-hc_mix_lowrank (T-B): the eval of brick `hc_mix` for this variant, called by `hc_mix.rs`
//! (`infer` stays there); accept `cargo test -p konyok-bricks --test b_hc_mix_lowrank`. Reference: q:metal/msl.rs:981-1086.

use super::hc_mix::prep;
use super::hc_mix_sinkhorn::{dot, sigmoid};
use crate::attr::prelude::*;

/// `hc_mix::eval` for this variant: same arguments, same results.
///
/// The q MSL per token (N07 re-spec): `q_hc_pre` / `q_hc_pre_dn` xn_s = (x_s * sc_s) * norm_s with
/// sc_s = 1 / sqrt(sum x_s^2 / E + eps), inj = inject . xn (partials summed over the streams),
/// lo = silu((down . xn) / L); `q_hc_upmix` g = up . lo, gate = sigmoid(g); the post gain of the next
/// `q_hc_pre` is 2 sigmoid(inj / L). Mix row = [gate (L*E) | post (L)].
pub fn eval(
    a: &Attrs,
    ins: &[HostVal],
    w: &[Option<HostW<'_>>],
    _: Option<&mut HostState>,
    _: &[SeqRows],
) -> Result<Vec<HostVal>> {
    let p = prep(a, ins, w)?;
    let (norm, down, up) = (&p.w[0], &p.w[1], &p.w[2]);
    let inject = p.w.get(3).filter(|_| p.c.post);
    let (nt, hc, n, lr, eps) = (p.t, p.l, p.e, p.c.rank, p.c.norm_eps);
    let hd = hc * n;
    let m = if inject.is_some() { hd + hc } else { hd };
    let inv_hc = 1.0 / hc as f32;
    let mut data = Vec::with_capacity(nt * m);
    let mut xn = vec![0f32; hd];
    for t in 0..nt {
        for s in 0..hc {
            let xr = &p.x[(t * hc + s) * n..(t * hc + s + 1) * n];
            let ss: f32 = xr.iter().map(|v| v * v).sum();
            let sc = 1.0 / (ss / n as f32 + eps).sqrt();
            for i in 0..n {
                xn[s * n + i] = (xr[i] * sc) * norm[s * n + i];
            }
        }
        let lo: Vec<f32> = (0..lr)
            .map(|r| {
                let v = dot(&down[r * hd..(r + 1) * hd], &xn) * inv_hc;
                v * sigmoid(v)
            })
            .collect();
        data.extend((0..hd).map(|k| sigmoid(dot(&up[k * lr..(k + 1) * lr], &lo))));
        if let Some(inject) = inject {
            data.extend(
                (0..hc).map(|r| 2.0 * sigmoid(dot(&inject[r * hd..(r + 1) * hd], &xn) * inv_hc)),
            );
        }
    }
    Ok(vec![HostVal::F32 {
        shape: vec![nt, m],
        data,
    }])
}
