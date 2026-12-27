// SPDX-License-Identifier: Apache-2.0

//! Host (pure Rust) GDN and short-conv algorithms on flat `f32` slices, in the layouts of the crate
//! docs. Two GDN forms:
//!
//! * [`step_ggml`]: token by token in exactly the fork's CPU op order ([`crate::ggml`]) — the oracle
//!   under `GgmlCpu` and the meaning of "the step kernel" everywhere else;
//! * [`chunked`]: the chunk-64 WY/UT form (Yang et al., "Gated Delta Networks"; HF
//!   `torch_chunk_gated_delta_rule`), straightforward f32. For a chunk of `L` tokens with
//!   cumulative log-decay `G_s = g_0 + ... + g_s`, state `M0` at the chunk start:
//!   ```text
//!   A[s][r]  = beta_s exp(G_s - G_r) (k_s . k_r)            r < s   (strictly lower)
//!   T        = (I + A)^-1                                    (forward substitution, unit lower)
//!   U[s]     = sum_r T[s][r] beta_r v_r                       W[s] = sum_r T[s][r] beta_r exp(G_r) k_r
//!   d_s[j]   = U[s][j] - W[s] . M0[j]                         (the delta-rule "new values")
//!   o_s[j]   = scale (exp(G_s) q_s . M0[j] + sum_{r<=s} exp(G_s - G_r)(q_s . k_r) d_r[j])
//!   M[j][i]  = exp(G_{L-1}) M0[j][i] + sum_r exp(G_{L-1} - G_r) d_r[j] k_r[i]
//!   ```
//!   which equals `L` steps exactly in real arithmetic (every decay factor is `<= 1`: no overflow,
//!   no masked `inf * 0`).
//!
//! Both are parallel over (sequence, value head) with rayon.

use crate::ggml;
use konyok_core::{Error, Result};
use rayon::prelude::*;

/// Gates on the host (`[batch, seq, n_v_heads]` each; `dt_bias`, `a`: `[n_v_heads]`).
#[derive(Debug, Clone, Copy)]
pub enum HostGates<'a> {
    Activated {
        g: &'a [f32],
        beta: &'a [f32],
    },
    Raw {
        alpha: &'a [f32],
        beta: &'a [f32],
        dt_bias: &'a [f32],
        a: &'a [f32],
    },
}

/// One GDN call on the host.
#[derive(Debug, Clone, Copy)]
pub struct HostGdn<'a> {
    pub batch: usize,
    pub seq: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub d: usize,
    /// `[batch, seq, n_k_heads, d]`
    pub q: &'a [f32],
    /// `[batch, seq, n_k_heads, d]`
    pub k: &'a [f32],
    /// `[batch, seq, n_v_heads, d]`
    pub v: &'a [f32],
    pub gates: HostGates<'a>,
    /// `[batch, n_v_heads, d, d]`
    pub state: &'a [f32],
}

impl HostGdn<'_> {
    /// Check every slice length.
    pub fn check(&self) -> Result<()> {
        let (b, t, hk, hv, d) = (self.batch, self.seq, self.n_k_heads, self.n_v_heads, self.d);
        if d == 0 || hk == 0 || hv == 0 || !hv.is_multiple_of(hk) {
            return Err(Error::InvalidInput(format!(
                "gdn: bad heads/dims d={d} hk={hk} hv={hv}"
            )));
        }
        let want = |what: &str, got: usize, n: usize| -> Result<()> {
            if got != n {
                return Err(Error::InvalidInput(format!(
                    "gdn: {what} has {got} values, expected {n}"
                )));
            }
            Ok(())
        };
        want("q", self.q.len(), b * t * hk * d)?;
        want("k", self.k.len(), b * t * hk * d)?;
        want("v", self.v.len(), b * t * hv * d)?;
        want("state", self.state.len(), b * hv * d * d)?;
        match self.gates {
            HostGates::Activated { g, beta } => {
                want("g", g.len(), b * t * hv)?;
                want("beta", beta.len(), b * t * hv)?;
            }
            HostGates::Raw {
                alpha,
                beta,
                dt_bias,
                a,
            } => {
                want("alpha", alpha.len(), b * t * hv)?;
                want("beta", beta.len(), b * t * hv)?;
                want("dt_bias", dt_bias.len(), hv)?;
                want("a", a.len(), hv)?;
            }
        }
        Ok(())
    }

    /// `(log-decay g, beta)` of token `t` of sequence `b`, head `h`, as the fork computes them.
    #[inline]
    pub fn gate(&self, b: usize, t: usize, h: usize) -> (f32, f32) {
        let idx = (b * self.seq + t) * self.n_v_heads + h;
        match self.gates {
            HostGates::Activated { g, beta } => (g[idx], beta[idx]),
            HostGates::Raw {
                alpha,
                beta,
                dt_bias,
                a,
            } => (
                ggml::raw_log_decay(alpha[idx], dt_bias[h], a[h]),
                ggml::sigmoid(beta[idx]),
            ),
        }
    }

    #[inline]
    fn qk_off(&self, b: usize, t: usize, h: usize) -> usize {
        ((b * self.seq + t) * self.n_k_heads + h % self.n_k_heads) * self.d
    }

    #[inline]
    fn v_off(&self, b: usize, t: usize, h: usize) -> usize {
        ((b * self.seq + t) * self.n_v_heads + h) * self.d
    }
}

/// Output `[batch, seq, n_v_heads, d]` and the new state `[batch, n_v_heads, d, d]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnOut {
    pub out: Vec<f32>,
    pub state: Vec<f32>,
}

fn scatter(p: &HostGdn<'_>, rows: Vec<(Vec<f32>, Vec<f32>)>) -> GdnOut {
    let (b_n, t_n, hv, d) = (p.batch, p.seq, p.n_v_heads, p.d);
    let mut out = vec![0.0f32; b_n * t_n * hv * d];
    let mut state = Vec::with_capacity(b_n * hv * d * d);
    for (row, (o, m)) in rows.into_iter().enumerate() {
        let (b, h) = (row / hv, row % hv);
        for t in 0..t_n {
            let dst = ((b * t_n + t) * hv + h) * d;
            out[dst..dst + d].copy_from_slice(&o[t * d..(t + 1) * d]);
        }
        state.extend_from_slice(&m);
    }
    GdnOut { out, state }
}

/// The fork's CPU op, token by token, in its exact operation order.
pub fn step_ggml(p: &HostGdn<'_>) -> Result<GdnOut> {
    p.check()?;
    let (hv, d) = (p.n_v_heads, p.d);
    let scale = 1.0f32 / (d as f32).sqrt();
    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..p.batch * hv)
        .into_par_iter()
        .map(|row| {
            let (b, h) = (row / hv, row % hv);
            let mut m = p.state[row * d * d..(row + 1) * d * d].to_vec();
            let mut o = vec![0.0f32; p.seq * d];
            let mut delta = vec![0.0f32; d];
            for t in 0..p.seq {
                let q = &p.q[p.qk_off(b, t, h)..][..d];
                let k = &p.k[p.qk_off(b, t, h)..][..d];
                let v = &p.v[p.v_off(b, t, h)..][..d];
                let (g, beta) = p.gate(b, t, h);
                ggml::vec_scale_f32(&mut m, ggml::expf(g));
                for j in 0..d {
                    let s = ggml::vec_dot_f32(&m[j * d..(j + 1) * d], k);
                    delta[j] = (v[j] - s) * beta;
                }
                for j in 0..d {
                    ggml::vec_mad_f32(&mut m[j * d..(j + 1) * d], k, delta[j]);
                }
                for j in 0..d {
                    o[t * d + j] = ggml::vec_dot_f32(&m[j * d..(j + 1) * d], q) * scale;
                }
            }
            (o, m)
        })
        .collect();
    Ok(scatter(p, rows))
}

/// Plain f32 dot product (shared with the GDP reference).
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The chunked (WY/UT) form with chunk length `chunk` (64 in production; any >= 1 for tests).
pub fn chunked(p: &HostGdn<'_>, chunk: usize) -> Result<GdnOut> {
    p.check()?;
    if chunk == 0 {
        return Err(Error::InvalidInput("gdn: chunk length 0".into()));
    }
    let (hv, d) = (p.n_v_heads, p.d);
    let scale = 1.0f32 / (d as f32).sqrt();
    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..p.batch * hv)
        .into_par_iter()
        .map(|row| {
            let (b, h) = (row / hv, row % hv);
            let mut m = p.state[row * d * d..(row + 1) * d * d].to_vec();
            let mut o = vec![0.0f32; p.seq * d];
            let mut c0 = 0;
            while c0 < p.seq {
                let l = chunk.min(p.seq - c0);
                let mut gc = vec![0.0f32; l];
                let mut beta = vec![0.0f32; l];
                let mut acc = 0.0f32;
                for s in 0..l {
                    let (g, bt) = p.gate(b, c0 + s, h);
                    acc += g;
                    gc[s] = acc;
                    beta[s] = bt;
                }
                let ks: Vec<&[f32]> = (0..l)
                    .map(|s| &p.k[p.qk_off(b, c0 + s, h)..][..d])
                    .collect();
                let qs: Vec<&[f32]> = (0..l)
                    .map(|s| &p.q[p.qk_off(b, c0 + s, h)..][..d])
                    .collect();
                let vs: Vec<&[f32]> = (0..l).map(|s| &p.v[p.v_off(b, c0 + s, h)..][..d]).collect();
                let mut a = vec![0.0f32; l * l];
                for s in 0..l {
                    for r in 0..s {
                        a[s * l + r] = beta[s] * ggml::expf(gc[s] - gc[r]) * dot(ks[s], ks[r]);
                    }
                }
                let mut tm = vec![0.0f32; l * l];
                for r in 0..l {
                    tm[r * l + r] = 1.0;
                    for s in r + 1..l {
                        let mut acc = 0.0f32;
                        for mm in r..s {
                            acc += a[s * l + mm] * tm[mm * l + r];
                        }
                        tm[s * l + r] = -acc;
                    }
                }
                let mut u = vec![0.0f32; l * d];
                let mut w = vec![0.0f32; l * d];
                for s in 0..l {
                    for r in 0..=s {
                        let t_sr = tm[s * l + r];
                        let cu = t_sr * beta[r];
                        let cw = cu * ggml::expf(gc[r]);
                        for x in 0..d {
                            u[s * d + x] += cu * vs[r][x];
                            w[s * d + x] += cw * ks[r][x];
                        }
                    }
                }
                let mut dv = vec![0.0f32; l * d];
                for s in 0..l {
                    for j in 0..d {
                        dv[s * d + j] =
                            u[s * d + j] - dot(&w[s * d..(s + 1) * d], &m[j * d..(j + 1) * d]);
                    }
                }
                for s in 0..l {
                    let es = ggml::expf(gc[s]);
                    let qk: Vec<f32> = (0..=s)
                        .map(|r| ggml::expf(gc[s] - gc[r]) * dot(qs[s], ks[r]))
                        .collect();
                    for j in 0..d {
                        let mut acc = es * dot(qs[s], &m[j * d..(j + 1) * d]);
                        for (r, c) in qk.iter().enumerate() {
                            acc += c * dv[r * d + j];
                        }
                        o[(c0 + s) * d + j] = acc * scale;
                    }
                }
                let el = ggml::expf(gc[l - 1]);
                let decays: Vec<f32> = (0..l).map(|r| ggml::expf(gc[l - 1] - gc[r])).collect();
                for j in 0..d {
                    let mj = &mut m[j * d..(j + 1) * d];
                    for x in mj.iter_mut() {
                        *x *= el;
                    }
                    for r in 0..l {
                        let c = decays[r] * dv[r * d + j];
                        for (x, kv) in mj.iter_mut().zip(ks[r]) {
                            *x += c * kv;
                        }
                    }
                }
                c0 += l;
            }
            (o, m)
        })
        .collect();
    Ok(scatter(p, rows))
}

/// Whether the short conv accumulates with FMA. Measured against the oracle build (11-04, dumps of
/// six bonsai layers x 67 calls): gcc does NOT contract `sumf += s*c` in `ssm_conv` (the loop is
/// vectorised across rows with separate mul/add); `false` reproduces the fork bit for bit, `true`
/// differs by ~1.4e-7 rel.
pub const CONV_FMA: bool = false;

/// ggml `ssm_conv` (no activation): `x [batch, seq, channels]`, `window [batch, k-1, channels]`,
/// `weight [channels, k]`. Returns `(out [batch, seq, channels], new_window)`.
pub fn short_conv(
    batch: usize,
    seq: usize,
    channels: usize,
    k: usize,
    x: &[f32],
    window: &[f32],
    weight: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    if k == 0
        || x.len() != batch * seq * channels
        || window.len() != batch * (k - 1) * channels
        || weight.len() != channels * k
    {
        return Err(Error::InvalidInput(format!(
            "short_conv: sizes x {} window {} weight {} for batch {batch} seq {seq} channels {channels} k {k}",
            x.len(),
            window.len(),
            weight.len()
        )));
    }
    let w = k - 1;
    let at = |b: usize, pos: usize, c: usize| -> f32 {
        if pos < w {
            window[(b * w + pos) * channels + c]
        } else {
            x[(b * seq + pos - w) * channels + c]
        }
    };
    let mut out = vec![0.0f32; batch * seq * channels];
    out.par_chunks_mut(channels)
        .enumerate()
        .for_each(|(bt, row)| {
            let (b, t) = (bt / seq, bt % seq);
            for (c, o) in row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for i0 in 0..k {
                    let s = at(b, t + i0, c);
                    let cw = weight[c * k + i0];
                    sum = if CONV_FMA {
                        s.mul_add(cw, sum)
                    } else {
                        sum + s * cw
                    };
                }
                *o = sum;
            }
        });
    let mut new_window = vec![0.0f32; batch * w * channels];
    for b in 0..batch {
        for r in 0..w {
            for c in 0..channels {
                new_window[(b * w + r) * channels + c] = at(b, seq + r, c);
            }
        }
    }
    Ok((out, new_window))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random numbers (no rand dependency in the library).
    pub(crate) fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn normed(n: usize, d: usize, seed: &mut u64) -> Vec<f32> {
        let mut v: Vec<f32> = (0..n * d).map(|_| lcg(seed)).collect();
        for row in v.chunks_mut(d) {
            let nn = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            row.iter_mut().for_each(|x| *x /= nn);
        }
        v
    }

    fn rel(a: &[f32], b: &[f32]) -> f32 {
        let m = b.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-30);
        a.iter()
            .zip(b)
            .fold(0.0f32, |e, (x, y)| e.max((x - y).abs()))
            / m
    }

    #[test]
    fn chunked_equals_step() {
        let (b, hk, hv, d) = (2, 2, 4, 16);
        for t in [1usize, 7, 8, 9, 30] {
            let mut seed = 7 + t as u64;
            let q = normed(b * t * hk, d, &mut seed);
            let k = normed(b * t * hk, d, &mut seed);
            let v: Vec<f32> = (0..b * t * hv * d).map(|_| lcg(&mut seed)).collect();
            let alpha: Vec<f32> = (0..b * t * hv).map(|_| lcg(&mut seed) * 3.0).collect();
            let beta: Vec<f32> = (0..b * t * hv).map(|_| lcg(&mut seed) * 3.0).collect();
            let dt: Vec<f32> = (0..hv).map(|_| lcg(&mut seed)).collect();
            let a: Vec<f32> = (0..hv).map(|_| -(lcg(&mut seed).abs() + 0.1)).collect();
            let state: Vec<f32> = (0..b * hv * d * d).map(|_| lcg(&mut seed) * 0.1).collect();
            let p = HostGdn {
                batch: b,
                seq: t,
                n_k_heads: hk,
                n_v_heads: hv,
                d,
                q: &q,
                k: &k,
                v: &v,
                gates: HostGates::Raw {
                    alpha: &alpha,
                    beta: &beta,
                    dt_bias: &dt,
                    a: &a,
                },
                state: &state,
            };
            let s = step_ggml(&p).unwrap();
            let c = chunked(&p, 8).unwrap();
            assert!(
                rel(&c.out, &s.out) < 1e-5,
                "t={t} out {}",
                rel(&c.out, &s.out)
            );
            assert!(rel(&c.state, &s.state) < 1e-5, "t={t} state");
        }
    }

    #[test]
    fn bad_sizes_are_errors() {
        let p = HostGdn {
            batch: 1,
            seq: 1,
            n_k_heads: 1,
            n_v_heads: 1,
            d: 2,
            q: &[0.0; 2],
            k: &[0.0; 2],
            v: &[0.0; 3],
            gates: HostGates::Activated {
                g: &[0.0],
                beta: &[0.0],
            },
            state: &[0.0; 4],
        };
        assert!(step_ggml(&p).is_err());
        assert!(chunked(&p, 64).is_err());
        assert!(short_conv(1, 1, 2, 4, &[0.0; 2], &[0.0; 5], &[0.0; 8]).is_err());
    }

    #[test]
    fn short_conv_carries_the_window() {
        let (b, c, k) = (1, 3, 4);
        let mut seed = 3;
        let x: Vec<f32> = (0..b * 10 * c).map(|_| lcg(&mut seed)).collect();
        let w: Vec<f32> = (0..c * k).map(|_| lcg(&mut seed)).collect();
        let win0 = vec![0.0f32; b * (k - 1) * c];
        let (full, _) = short_conv(b, 10, c, k, &x, &win0, &w).unwrap();
        let (o1, win1) = short_conv(b, 6, c, k, &x[..6 * c], &win0, &w).unwrap();
        let (o2, _) = short_conv(b, 4, c, k, &x[6 * c..], &win1, &w).unwrap();
        assert_eq!(&full[..6 * c], &o1[..]);
        assert_eq!(&full[6 * c..], &o2[..]);
    }
}
