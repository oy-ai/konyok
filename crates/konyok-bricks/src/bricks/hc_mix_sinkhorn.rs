// SPDX-License-Identifier: Apache-2.0

//! Task B17b-hc_mix_sinkhorn (T-B): the eval of brick `hc_mix` for this variant, called by `hc_mix.rs`
//! (`infer` stays there); accept `cargo test -p konyok-bricks --test b_hc_mix_sinkhorn`. Reference: ds:model.rs:258-329.

use super::hc_mix::prep;
use crate::attr::prelude::*;

/// `ggml_rms_norm` (f64 sum of squares) without a weight (ds:model.rs `rms_norm`).
pub(crate) fn rms_norm(x: &mut [f32], eps: f32) {
    let mut s = 0f64;
    for v in x.iter() {
        s += f64::from(*v * *v);
    }
    let mean = (s / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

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
    let (hc, eps, hc_eps) = (p.l, p.c.norm_eps, p.c.eps);
    let d = hc * p.e;
    let nm = (2 + hc) * hc;
    let mut pre = vec![0f32; nt * hc];
    let mut post = vec![0f32; nt * hc];
    let mut comb = vec![0f32; nt * hc * hc];
    for t in 0..nt {
        let mut flat = x[t * d..(t + 1) * d].to_vec();
        rms_norm(&mut flat, eps);
        let m: Vec<f32> = (0..nm)
            .map(|j| dot(&fnw[j * d..(j + 1) * d], &flat))
            .collect();
        for h in 0..hc {
            pre[t * hc + h] = sigmoid(m[h] * scale[0] + base[h]) + hc_eps;
            post[t * hc + h] = sigmoid(m[hc + h] * scale[1] + base[hc + h]) * 2.0;
        }
        let mut c = vec![0f32; hc * hc];
        for s in 0..hc {
            let mut mx = f32::NEG_INFINITY;
            for dd in 0..hc {
                let idx = dd + hc * s;
                let v = m[2 * hc + idx] * scale[2] + base[2 * hc + idx];
                c[idx] = v;
                mx = mx.max(v);
            }
            let mut sum = 0f32;
            for dd in 0..hc {
                let idx = dd + hc * s;
                let v = (c[idx] - mx).exp();
                c[idx] = v;
                sum += v;
            }
            let inv = 1.0 / sum;
            for dd in 0..hc {
                let idx = dd + hc * s;
                c[idx] = c[idx] * inv + hc_eps;
            }
        }
        let norm_cols = |c: &mut [f32]| {
            for dd in 0..hc {
                let mut sum = hc_eps;
                for s in 0..hc {
                    sum += c[dd + hc * s];
                }
                let inv = 1.0 / sum;
                for s in 0..hc {
                    c[dd + hc * s] *= inv;
                }
            }
        };
        let norm_rows = |c: &mut [f32]| {
            for s in 0..hc {
                let mut sum = hc_eps;
                for dd in 0..hc {
                    sum += c[dd + hc * s];
                }
                let inv = 1.0 / sum;
                for dd in 0..hc {
                    c[dd + hc * s] *= inv;
                }
            }
        };
        norm_cols(&mut c);
        for _ in 1..p.c.iters {
            norm_rows(&mut c);
            norm_cols(&mut c);
        }
        comb[t * hc * hc..(t + 1) * hc * hc].copy_from_slice(&c);
    }
    let mut data = Vec::with_capacity(nt * nm);
    for t in 0..nt {
        data.extend_from_slice(&pre[t * hc..(t + 1) * hc]);
        data.extend_from_slice(&post[t * hc..(t + 1) * hc]);
        data.extend_from_slice(&comb[t * hc * hc..(t + 1) * hc * hc]);
    }
    Ok(vec![HostVal::F32 {
        shape: vec![nt, nm],
        data,
    }])
}
