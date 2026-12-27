// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Host (pure Rust, f32) Gated `DeltaProduct` algorithms on flat slices, in the layouts of
//! [`crate::gdp`]. Three forms:
//!
//! * [`step`]: token by token, the vLLM recurrence (`gdp_recur.py`) op for op: decay once, then
//!   `R` delta-rule steps, then the read-out. The oracle of every GDP kernel. Can record the state
//!   after every token (the MTP verify snapshots).
//! * [`chunked`]: the WY/UT chunked form over the *sub-step* stream (`R` sub-steps per token; the
//!   decay sits on a token's first sub-step, the query on its last). For a chunk of `L` tokens
//!   (`N = R·L` sub-steps), cumulative log-decay `γ_s` (constant within a token), state `S0`:
//!   ```text
//!   A[s][r] = β_s e^(γ_s − γ_r) (k_s · k_r)              r < s   (strictly lower)
//!   T       = (I + A)^-1                                  (unit lower triangular)
//!   Δ       = T · diag(β) · (V − diag(e^γ) K S0ᵀ)          (N × d_v, the delta-rule new values)
//!   o_l     = scale (e^(G_l) S0 q_l + Σ_{r ≤ R·l + R − 1} e^(G_l − γ_r) (q_l · k_r) Δ_r)
//!   S       = e^(γ_N) S0 + Σ_r e^(γ_N − γ_r) Δ_r k_rᵀ
//!   ```
//!   (`G_l` = the log-decay of token `l`, which is `γ` of its sub-steps.) This is the GDN chunked
//!   form of [`crate::reference::chunked`] with outputs at token boundaries only and a non-square
//!   state; it is the reference of the Metal chunked kernel.
//! * [`expand_to_gdn`]: llama.cpp's emulation: a GDN call on the `R·T` sub-step
//!   sequence, the state padded to `max(d_k, d_v)` square, `q` zero except on each token's last
//!   sub-step, `g` zero except on its first. Used by the tests (the emulation is the same math)
//!   and by the bench (the route the native kernels replace).

use super::{GdpHostGates, HostGdp};
use crate::reference::{GdnOut, HostGates, HostGdn, dot};
use konyok_core::{Error, Result};
use rayon::prelude::*;

/// Output `[batch, seq, n_v_heads, d_v]`, the new state `[batch, n_v_heads, d_v, d_k]` and, when
/// asked for, the state after every token `[batch, seq, n_v_heads, d_v, d_k]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpOut {
    pub out: Vec<f32>,
    pub state: Vec<f32>,
    pub snaps: Option<Vec<f32>>,
}

/// Run `f(b, h, state, out)` on every (sequence, head) row in parallel; `state` starts as the
/// row's initial state, `out` zeroed `[seq][d_v]`; `f` returns the row's snapshots.
fn per_row<F>(p: &HostGdp<'_>, f: F) -> Vec<RowOut>
where
    F: Fn(usize, usize, &mut [f32], &mut [f32]) -> Vec<f32> + Sync,
{
    let st = p.value_dim * p.key_dim;
    (0..p.batch * p.value_heads)
        .into_par_iter()
        .map(|row| {
            let mut m = p.state[row * st..(row + 1) * st].to_vec();
            let mut o = vec![0.0f32; p.seq * p.value_dim];
            let sn = f(row / p.value_heads, row % p.value_heads, &mut m, &mut o);
            (o, m, sn)
        })
        .collect()
}

/// One (sequence, head) row's results: outputs `[seq][d_v]`, final state, per-token snapshots.
type RowOut = (Vec<f32>, Vec<f32>, Vec<f32>);

fn scatter(p: &HostGdp<'_>, rows: Vec<RowOut>, snaps: bool) -> GdpOut {
    let (batch, seq, value_heads, value_dim, key_dim) =
        (p.batch, p.seq, p.value_heads, p.value_dim, p.key_dim);
    let st = value_dim * key_dim;
    let mut out = vec![0.0f32; batch * seq * value_heads * value_dim];
    let mut state = Vec::with_capacity(batch * value_heads * st);
    let mut sn = if snaps {
        vec![0.0f32; batch * seq * value_heads * st]
    } else {
        Vec::new()
    };
    for (row, (o, m, s)) in rows.into_iter().enumerate() {
        let (b, h) = (row / value_heads, row % value_heads);
        for t in 0..seq {
            let dst = ((b * seq + t) * value_heads + h) * value_dim;
            out[dst..dst + value_dim].copy_from_slice(&o[t * value_dim..(t + 1) * value_dim]);
            if snaps {
                let dst = ((b * seq + t) * value_heads + h) * st;
                sn[dst..dst + st].copy_from_slice(&s[t * st..(t + 1) * st]);
            }
        }
        state.extend_from_slice(&m);
    }
    GdpOut {
        out,
        state,
        snaps: snaps.then_some(sn),
    }
}

/// `x / sqrt(|x|² + eps)` (vLLM's `x * rsqrt(|x|² + eps)`), or `x` when `eps` is `None`.
fn l2(x: &[f32], eps: Option<f32>) -> Vec<f32> {
    match eps {
        None => x.to_vec(),
        Some(e) => {
            let n = 1.0 / (dot(x, x) + e).sqrt();
            x.iter().map(|v| v * n).collect()
        }
    }
}

/// Token by token (vLLM `gdp_recur` order). `snaps`: also record the state after every token.
pub fn step(p: &HostGdp<'_>, snaps: bool) -> Result<GdpOut> {
    p.check()?;
    let (value_dim, key_dim, nh) = (p.value_dim, p.key_dim, p.householder);
    let scale = p.scale();
    let st = value_dim * key_dim;
    let rows = per_row(p, |b, h, m, o| {
        let mut sn = if snaps {
            Vec::with_capacity(p.seq * st)
        } else {
            Vec::new()
        };
        for t in 0..p.seq {
            let (g, _) = p.gate(b, t, 0, h);
            let decay = g.exp();
            m.iter_mut().for_each(|x| *x *= decay);
            for r in 0..nh {
                let k = l2(p.k_row(b, t, r, h), p.l2_eps);
                let v = p.value_row(b, t, r, h);
                let (_, beta) = p.gate(b, t, r, h);
                for j in 0..value_dim {
                    let state_row = &mut m[j * key_dim..(j + 1) * key_dim];
                    let d = (v[j] - dot(state_row, &k)) * beta;
                    state_row
                        .iter_mut()
                        .zip(&k)
                        .for_each(|(x, key_elem)| *x += d * key_elem);
                }
            }
            let q = l2(p.q_row(b, t, h), p.l2_eps);
            for j in 0..value_dim {
                o[t * value_dim + j] = dot(&m[j * key_dim..(j + 1) * key_dim], &q) * scale;
            }
            if snaps {
                sn.extend_from_slice(m);
            }
        }
        sn
    });
    Ok(scatter(p, rows, snaps))
}

/// One chunk's inputs of one (sequence, head) row: per-token cumulative log-decay, per-sub-step
/// `β`, normalized keys and values, per-token normalized queries.
struct ChunkInputs<'a> {
    householder: usize,
    cumulative: Vec<f32>,
    beta: Vec<f32>,
    ks: Vec<Vec<f32>>,
    values: Vec<&'a [f32]>,
    queries: Vec<Vec<f32>>,
}

impl<'a> ChunkInputs<'a> {
    /// Gathers the `l` tokens from `chunk_start` of row (`b`, `h`).
    fn gather(p: &'a HostGdp<'_>, b: usize, h: usize, chunk_start: usize, l: usize) -> Self {
        let nh = p.householder;
        let n = l * nh;
        let mut cumulative = vec![0.0f32; l];
        let mut total = 0.0f32;
        for (t, g) in cumulative.iter_mut().enumerate() {
            total += p.gate(b, chunk_start + t, 0, h).0;
            *g = total;
        }
        let beta: Vec<f32> = (0..n)
            .map(|s| p.gate(b, chunk_start + s / nh, s % nh, h).1)
            .collect();
        let ks: Vec<Vec<f32>> = (0..n)
            .map(|s| l2(p.k_row(b, chunk_start + s / nh, s % nh, h), p.l2_eps))
            .collect();
        let values: Vec<&[f32]> = (0..n)
            .map(|s| p.value_row(b, chunk_start + s / nh, s % nh, h))
            .collect();
        let queries: Vec<Vec<f32>> = (0..l)
            .map(|t| l2(p.q_row(b, chunk_start + t, h), p.l2_eps))
            .collect();
        Self {
            householder: nh,
            cumulative,
            beta,
            ks,
            values,
            queries,
        }
    }

    /// The cumulative log-decay `γ_s` of sub-step `s`.
    fn gamma_sum(&self, s: usize) -> f32 {
        self.cumulative[s / self.householder]
    }

    /// The number of sub-steps `N`.
    fn steps(&self) -> usize {
        self.beta.len()
    }

    /// `T = (I + A)^-1`, `N × N` row-major.
    fn inverse(&self) -> Vec<f32> {
        let n = self.steps();
        let mut a = vec![0.0f32; n * n];
        for s in 0..n {
            for r in 0..s {
                a[s * n + r] = self.beta[s]
                    * (self.gamma_sum(s) - self.gamma_sum(r)).exp()
                    * dot(&self.ks[s], &self.ks[r]);
            }
        }
        let mut tm = vec![0.0f32; n * n];
        for c in 0..n {
            tm[c * n + c] = 1.0;
            for s in c + 1..n {
                let mut total = 0.0f32;
                for mm in c..s {
                    total += a[s * n + mm] * tm[mm * n + c];
                }
                tm[s * n + c] = -total;
            }
        }
        tm
    }

    /// `Δ = T · diag(β) · (V − diag(e^γ) K S0ᵀ)`, `N × d_v`.
    fn deltas(&self, tm: &[f32], m: &[f32], value_dim: usize, key_dim: usize) -> Vec<f32> {
        let n = self.steps();
        let mut y = vec![0.0f32; n * value_dim];
        for s in 0..n {
            let e = self.gamma_sum(s).exp();
            for j in 0..value_dim {
                let x = dot(&self.ks[s], &m[j * key_dim..(j + 1) * key_dim]);
                y[s * value_dim + j] = self.beta[s] * (self.values[s][j] - e * x);
            }
        }
        let mut delta = vec![0.0f32; n * value_dim];
        for s in 0..n {
            for r in 0..=s {
                let inverse_entry = tm[s * n + r];
                for j in 0..value_dim {
                    delta[s * value_dim + j] += inverse_entry * y[r * value_dim + j];
                }
            }
        }
        delta
    }

    /// Writes the chunk's outputs into `o` (rows from `chunk_start`).
    #[allow(clippy::too_many_arguments)]
    fn write_outputs(
        &self,
        delta: &[f32],
        m: &[f32],
        o: &mut [f32],
        chunk_start: usize,
        value_dim: usize,
        key_dim: usize,
        scale: f32,
    ) {
        let nh = self.householder;
        for (t, q) in self.queries.iter().enumerate() {
            let last = t * nh + nh - 1;
            let et = self.cumulative[t].exp();
            let qk: Vec<f32> = (0..=last)
                .map(|r| (self.cumulative[t] - self.gamma_sum(r)).exp() * dot(q, &self.ks[r]))
                .collect();
            for j in 0..value_dim {
                let mut total = et * dot(q, &m[j * key_dim..(j + 1) * key_dim]);
                for (r, c) in qk.iter().enumerate() {
                    total += c * delta[r * value_dim + j];
                }
                o[(chunk_start + t) * value_dim + j] = total * scale;
            }
        }
    }

    /// Advances the state `m` past the chunk.
    fn update_state(&self, delta: &[f32], m: &mut [f32], value_dim: usize, key_dim: usize) {
        let chunk_decay = self.cumulative[self.cumulative.len() - 1];
        let el = chunk_decay.exp();
        for j in 0..value_dim {
            let state_row = &mut m[j * key_dim..(j + 1) * key_dim];
            state_row.iter_mut().for_each(|x| *x *= el);
            for (r, kr) in self.ks.iter().enumerate() {
                let c = (chunk_decay - self.gamma_sum(r)).exp() * delta[r * value_dim + j];
                state_row
                    .iter_mut()
                    .zip(kr)
                    .for_each(|(x, kv)| *x += c * kv);
            }
        }
    }
}

/// The chunked (WY/UT) form with `chunk` tokens per chunk (any >= 1).
pub fn chunked(p: &HostGdp<'_>, chunk: usize) -> Result<GdpOut> {
    p.check()?;
    if chunk == 0 {
        return Err(Error::InvalidInput("gdp: chunk length 0".into()));
    }
    let (value_dim, key_dim) = (p.value_dim, p.key_dim);
    let scale = p.scale();
    let rows = per_row(p, |b, h, m, o| {
        let mut chunk_start = 0;
        while chunk_start < p.seq {
            let l = chunk.min(p.seq - chunk_start);
            let inputs = ChunkInputs::gather(p, b, h, chunk_start, l);
            let tm = inputs.inverse();
            let delta = inputs.deltas(&tm, m, value_dim, key_dim);
            inputs.write_outputs(&delta, m, o, chunk_start, value_dim, key_dim, scale);
            inputs.update_state(&delta, m, value_dim, key_dim);
            chunk_start += l;
        }
        Vec::new()
    });
    Ok(scatter(p, rows, false))
}

/// The state of every sequence after `keep[b]` of the verified tokens (`0`: the state before the
/// call, `state0` `[batch, hv, d_v, d_k]`; else snapshot `keep[b] − 1` of `snaps` `[batch, seq,
/// hv, d_v, d_k]`).
pub fn rollback(
    initial_state: &[f32],
    snaps: &[f32],
    keep: &[u32],
    seq: usize,
) -> Result<Vec<f32>> {
    let batch = keep.len();
    if batch == 0 || !initial_state.len().is_multiple_of(batch) {
        return Err(Error::InvalidInput(format!(
            "gdp rollback: {} state values for {batch} sequences",
            initial_state.len()
        )));
    }
    let per = initial_state.len() / batch;
    if snaps.len() != batch * seq * per {
        return Err(Error::InvalidInput(format!(
            "gdp rollback: {} snapshot values, expected {}",
            snaps.len(),
            batch * seq * per
        )));
    }
    let mut out = Vec::with_capacity(initial_state.len());
    for (b, &kp) in keep.iter().enumerate() {
        let kp = kp as usize;
        if kp > seq {
            return Err(Error::InvalidInput(format!(
                "gdp rollback: keep {kp} > {seq} verified tokens"
            )));
        }
        if kp == 0 {
            out.extend_from_slice(&initial_state[b * per..(b + 1) * per]);
        } else {
            let o = (b * seq + kp - 1) * per;
            out.extend_from_slice(&snaps[o..o + per]);
        }
    }
    Ok(out)
}

/// llama.cpp's emulated GDP input, owned: a GDN call on `R·T` sub-steps of a square
/// `d = max(d_k, d_v)` state (see the module docs).
#[derive(Debug, Clone)]
pub struct Expanded {
    pub batch: usize,
    pub seq: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub d: usize,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// Activated gates `[batch, R·T, hv]`.
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
    /// `[batch, hv, d, d]`.
    pub state: Vec<f32>,
}

impl Expanded {
    /// The GDN view.
    pub fn view(&self) -> HostGdn<'_> {
        HostGdn {
            batch: self.batch,
            seq: self.seq,
            n_k_heads: self.key_heads,
            n_v_heads: self.value_heads,
            d: self.d,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            gates: HostGates::Activated {
                g: &self.g,
                beta: &self.beta,
            },
            state: &self.state,
        }
    }

    /// The GDP output and state of the GDN result on the expanded call: each token's last
    /// sub-step, the first `d_v` values, rescaled from GDN's `1/sqrt(d)` to GDP's `1/sqrt(d_k)`.
    pub fn collapse(&self, p: &HostGdp<'_>, r: &GdnOut) -> GdpOut {
        let (batch, seq, value_heads, value_dim, key_dim, nh, d) = (
            p.batch,
            p.seq,
            p.value_heads,
            p.value_dim,
            p.key_dim,
            p.householder,
            self.d,
        );
        let fix = p.scale() * (d as f32).sqrt();
        let mut out = vec![0.0f32; batch * seq * value_heads * value_dim];
        for b in 0..batch {
            for t in 0..seq {
                for h in 0..value_heads {
                    let src = ((b * seq * nh + t * nh + nh - 1) * value_heads + h) * d;
                    let dst = ((b * seq + t) * value_heads + h) * value_dim;
                    for j in 0..value_dim {
                        out[dst + j] = r.out[src + j] * fix;
                    }
                }
            }
        }
        let mut state = vec![0.0f32; batch * value_heads * value_dim * key_dim];
        for head_row in 0..batch * value_heads {
            for j in 0..value_dim {
                for i in 0..key_dim {
                    state[(head_row * value_dim + j) * key_dim + i] =
                        r.state[(head_row * d + j) * d + i];
                }
            }
        }
        GdpOut {
            out,
            state,
            snaps: None,
        }
    }
}

/// The emulated call of `p` (q / k L2-normalised here when `p.l2_eps` is set; GDN takes them
/// normalised).
pub fn expand_to_gdn(p: &HostGdp<'_>) -> Result<Expanded> {
    p.check()?;
    let (batch, seq, key_heads, value_heads, value_dim, key_dim, nh) = (
        p.batch,
        p.seq,
        p.key_heads,
        p.value_heads,
        p.value_dim,
        p.key_dim,
        p.householder,
    );
    let d = key_dim.max(value_dim);
    let sub_steps = seq * nh;
    let mut q = vec![0.0f32; batch * sub_steps * key_heads * d];
    let mut k = vec![0.0f32; batch * sub_steps * key_heads * d];
    let mut v = vec![0.0f32; batch * sub_steps * value_heads * d];
    let mut g = vec![0.0f32; batch * sub_steps * value_heads];
    let mut beta = vec![0.0f32; batch * sub_steps * value_heads];
    for b in 0..batch {
        for t in 0..seq {
            for r in 0..nh {
                let s = (b * seq + t) * nh + r;
                for hq in 0..key_heads {
                    let kr = l2(p.k_row(b, t, r, hq), p.l2_eps);
                    k[(s * key_heads + hq) * d..][..key_dim].copy_from_slice(&kr);
                    if r == nh - 1 {
                        let qr = l2(p.q_row(b, t, hq), p.l2_eps);
                        q[(s * key_heads + hq) * d..][..key_dim].copy_from_slice(&qr);
                    }
                }
                for h in 0..value_heads {
                    v[(s * value_heads + h) * d..][..value_dim]
                        .copy_from_slice(p.value_row(b, t, r, h));
                    let (log_decay, bb) = p.gate(b, t, r, h);
                    g[s * value_heads + h] = if r == 0 { log_decay } else { 0.0 };
                    beta[s * value_heads + h] = bb;
                }
            }
        }
    }
    let mut state = vec![0.0f32; batch * value_heads * d * d];
    for head_row in 0..batch * value_heads {
        for j in 0..value_dim {
            for i in 0..key_dim {
                state[(head_row * d + j) * d + i] =
                    p.state[(head_row * value_dim + j) * key_dim + i];
            }
        }
    }
    Ok(Expanded {
        batch,
        seq: sub_steps,
        key_heads,
        value_heads,
        d,
        q,
        k,
        v,
        g,
        beta,
        state,
    })
}

/// [`HostGdp::gate`] for activated or raw gates.
pub(super) fn gate_of(g: &GdpHostGates<'_>, gi: usize, bi: usize, h: usize) -> (f32, f32) {
    match *g {
        GdpHostGates::Activated { g, beta } => (g[gi], beta[bi]),
        GdpHostGates::Raw {
            alpha,
            beta,
            dt_bias,
            a,
        } => (
            crate::ggml::raw_log_decay(alpha[gi], dt_bias[h], a[h]),
            crate::ggml::sigmoid(beta[bi]),
        ),
    }
}
