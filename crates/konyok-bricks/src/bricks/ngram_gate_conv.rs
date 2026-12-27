// SPDX-License-Identifier: Apache-2.0

//! Task B20d-ngram_gate_conv (T-B): the eval of brick `ngram_gate` for this variant, called by `ngram_gate.rs`
//! (`infer` stays there); accept `cargo test -p konyok-bricks --test b_ngram_gate_conv`. Reference: q:metal/msl.rs:897-980.
//!
//! Inputs x a[T,L,E], e a[T,(L+1)*E] (key[L*E] then value[E]); weights nk, nq, nc [L*E], conv[L*E,taps]; attrs
//! `eps`, `taps`, `dil`. `q_ple_gate` per row and stream (gated = value * gate, normd = rms(gated) * nc), then per
//! sequence `q_ple_conv` over ch = L*E channels: x += gated + silu(causal dilated depthwise conv of normd), the history
//! being the first (taps-1)*dil*ch values of `per_seq[slot]` ([H][ch], oldest first), replaced by the last H rows.

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, int, need, num, weight};

/// `q_sigmoid`, `q_silu`.
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

/// `1 / sqrt(mean(v²) + eps)`.
fn inv_rms(v: &[f32], eps: f32) -> f32 {
    1.0 / (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32 + eps).sqrt()
}

/// `ngram_gate::eval` for this variant: same arguments, same results.
pub fn eval(
    a: &Attrs,
    ins: &[HostVal],
    w: &[Option<HostW<'_>>],
    st: Option<&mut HostState>,
    seqs: &[SeqRows],
) -> Result<Vec<HostVal>> {
    let eps = num(a, "eps")?.unwrap_or(1e-6) as f32;
    let k = need(int(a, "taps", 1, 64)?, "taps")? as usize;
    let dil = int(a, "dil", 1, 64)?.unwrap_or(1) as usize;
    let [x, e] = ins else {
        return Err(bad("ngram_gate conv: want inputs x, e"));
    };
    let ((shape, x), (_, e)) = (f32s(x)?, f32s(e)?);
    let [nt, hc, n] = *shape else {
        return Err(bad("ngram_gate conv: want x[T,L,E]"));
    };
    let (ch, h) = (hc * n, (k - 1) * dil);
    let wt = |i: usize, len: usize| -> Result<Vec<f32>> {
        match w.get(i) {
            Some(Some(v)) => Ok(weight(v)?).and_then(|v| match v.len() == len {
                true => Ok(v),
                false => Err(bad("ngram_gate conv: weight size")),
            }),
            _ => Err(bad("ngram_gate conv: weights nk, nq, nc, conv required")),
        }
    };
    let (nk, nq, nc, cw) = (wt(0, ch)?, wt(1, ch)?, wt(2, ch)?, wt(3, ch * k)?);
    if e.len() != nt * (ch + n) {
        return Err(bad("ngram_gate conv: e must be [T,(L+1)*E]"));
    }
    let st = st.ok_or_else(|| bad("ngram_gate conv: recurrent state required"))?;
    let (mut gated, mut normd) = (vec![0f32; nt * ch], vec![0f32; nt * ch]);
    for t in 0..nt {
        let (key, vr) = e[t * (ch + n)..(t + 1) * (ch + n)].split_at(ch);
        for s in 0..hc {
            let ro = s * n;
            let (kr, xr) = (&key[ro..ro + n], &x[t * ch + ro..t * ch + ro + n]);
            let (ck, cx) = (inv_rms(kr, eps), inv_rms(xr, eps));
            let d = (0..n)
                .map(|i| (kr[i] * ck * nk[ro + i]) * (xr[i] * cx * nq[ro + i]))
                .sum::<f32>()
                / (n as f32).sqrt();
            let sg = if d > 0.0 {
                1.0
            } else if d < 0.0 {
                -1.0
            } else {
                0.0
            };
            let g = sigmoid(sg * d.abs().max(1e-6).sqrt());
            let gv: Vec<f32> = vr.iter().map(|v| v * g).collect();
            let cg = inv_rms(&gv, eps);
            for i in 0..n {
                gated[t * ch + ro + i] = gv[i];
                normd[t * ch + ro + i] = gv[i] * cg * nc[ro + i];
            }
        }
    }
    let mut y = x.to_vec();
    for sq in seqs {
        let hist = st
            .per_seq
            .get_mut(sq.slot)
            .filter(|b| b.len() >= h * ch)
            .ok_or_else(|| bad("ngram_gate conv: state slot shorter than the history"))?;
        let (r0, rows) = (sq.rows.start, sq.rows.len());
        let nd = |j: isize, c: usize, hist: &[f32]| -> f32 {
            match usize::try_from(j) {
                Ok(j) => normd[(r0 + j) * ch + c],
                Err(_) => hist[(h as isize + j) as usize * ch + c],
            }
        };
        let mut nh = vec![0f32; h * ch];
        for c in 0..ch {
            for t in 0..rows {
                let acc: f32 = (0..k)
                    .map(|kk| {
                        nd(t as isize - ((k - 1 - kk) * dil) as isize, c, hist) * cw[c * k + kk]
                    })
                    .sum();
                let i = (r0 + t) * ch + c;
                y[i] += gated[i] + silu(acc);
            }
            for r in 0..h {
                nh[r * ch + c] = nd(rows as isize - h as isize + r as isize, c, hist);
            }
        }
        hist[..h * ch].copy_from_slice(&nh);
    }
    Ok(vec![HostVal::F32 {
        shape: shape.to_vec(),
        data: y,
    }])
}
