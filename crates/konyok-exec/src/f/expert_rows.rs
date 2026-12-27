// SPDX-License-Identifier: Apache-2.0

//! Task GM1 (H), konyok-m2b §5: gemma4's host experts, ← `g4:moe.rs:18–302` whole
//! (`ExpertMatrix`, `dot`, `gelu_tanh`, `GateUp`, `Experts`) at `4c1df10`, its tests `304–322`.
//! Not a kernel file (no `eager_kernels!`): `f_geglu_moe` and `qmatmul_decoded_dense` use it.
//! `matmul` becomes `pub`. Accept: `cargo test -p konyok-exec --test expert_rows`.

use konyok_core::{Error, Result, SharedBytes};
use konyok_quant::QuantFormat;
use rayon::prelude::*;

/// Rows per rayon job.
const ROWS_PER_JOB: usize = 32;

/// One 3-D expert tensor `[n_expert, rows, cols]` in a block format.
pub struct ExpertMatrix {
    pub name: String,
    pub format: &'static dyn QuantFormat,
    pub n_expert: usize,
    pub rows: usize,
    pub cols: usize,
    row_bytes: usize,
    bytes: SharedBytes,
}

impl std::fmt::Debug for ExpertMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ExpertMatrix({} {} [{}, {}, {}])",
            self.name,
            self.format.id(),
            self.n_expert,
            self.rows,
            self.cols
        )
    }
}

impl ExpertMatrix {
    pub fn new(
        name: String,
        format: &'static dyn QuantFormat,
        shape: [usize; 3],
        bytes: SharedBytes,
    ) -> Result<ExpertMatrix> {
        let [n_expert, rows, cols] = shape;
        let row_bytes = konyok_quant::row_bytes(format, cols)?;
        let need = row_bytes
            .checked_mul(rows)
            .and_then(|b| b.checked_mul(n_expert))
            .ok_or_else(|| Error::Format(format!("{name}: size overflows")))?;
        if bytes.len() != need {
            return Err(Error::Format(format!(
                "{name}: {} bytes, {} [{n_expert}, {rows}, {cols}] needs {need}",
                bytes.len(),
                format.id()
            )));
        }
        Ok(ExpertMatrix {
            name,
            format,
            n_expert,
            rows,
            cols,
            row_bytes,
            bytes,
        })
    }

    pub fn stored_bytes(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// The stored blocks (`[n_expert, rows, cols]`, expert-major).
    pub fn bytes(&self) -> &SharedBytes {
        &self.bytes
    }

    /// Decode row `r` of expert `e` into `out` (`cols` long).
    fn decode_row(&self, e: usize, r: usize, out: &mut [f32]) -> Result<()> {
        let off = (e * self.rows + r) * self.row_bytes;
        let src = &self.bytes.as_slice()[off..off + self.row_bytes];
        let be = self.format.block_bytes();
        let ne = self.format.block_elems();
        for (b, o) in src.chunks_exact(be).zip(out.chunks_exact_mut(ne)) {
            self.format.decode_block(b, o)?;
        }
        Ok(())
    }

    /// `y[t][r] = Σ_c W_e[r][c] · x[t][c]` for every token row of `x` (`[n, cols]`, row-major),
    /// written to `y` (`[n, rows]`), rows `r0..r1` only.
    fn matmul_rows(
        &self,
        e: usize,
        r0: usize,
        r1: usize,
        x: &[f32],
        n: usize,
        y: &mut [f32],
    ) -> Result<()> {
        let mut w = vec![0f32; self.cols];
        for r in r0..r1 {
            self.decode_row(e, r, &mut w)?;
            for t in 0..n {
                y[t * (r1 - r0) + (r - r0)] = dot(&w, &x[t * self.cols..(t + 1) * self.cols]);
            }
        }
        Ok(())
    }

    /// `[n, rows]` = expert `e` applied to `x` (`[n, cols]`), row blocks in parallel.
    pub fn matmul(&self, e: usize, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let blocks: Vec<(usize, usize)> = (0..self.rows)
            .step_by(ROWS_PER_JOB)
            .map(|r0| (r0, (r0 + ROWS_PER_JOB).min(self.rows)))
            .collect();
        let parts: Vec<Vec<f32>> = blocks
            .par_iter()
            .map(|&(r0, r1)| {
                let mut y = vec![0f32; n * (r1 - r0)];
                self.matmul_rows(e, r0, r1, x, n, &mut y)?;
                Ok(y)
            })
            .collect::<Result<_>>()?;
        let mut out = vec![0f32; n * self.rows];
        for (&(r0, r1), part) in blocks.iter().zip(&parts) {
            let w = r1 - r0;
            for t in 0..n {
                out[t * self.rows + r0..t * self.rows + r1]
                    .copy_from_slice(&part[t * w..(t + 1) * w]);
            }
        }
        Ok(out)
    }
}

/// f32 dot product with 8 independent accumulators (vectorises; the order differs from a serial
/// sum only by f32 rounding noise).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = a.len().min(b.len());
    let (ca, ra) = a[..n].as_chunks::<8>();
    let (cb, rb) = b[..n].as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// `ggml_gelu_f32` (tanh approximation), exact (not ggml-CPU's f16 table).
fn gelu_tanh(x: f32) -> f32 {
    const GELU_COEF_A: f32 = 0.044715;
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// The gate/up projections of the experts: merged (`ffn_gate_up_exps`, gate = first half) or split.
#[derive(Debug)]
pub enum GateUp {
    Merged(ExpertMatrix),
    Split {
        gate: ExpertMatrix,
        up: ExpertMatrix,
    },
}

/// One layer's experts.
#[derive(Debug)]
pub struct Experts {
    pub gate_up: GateUp,
    pub down: ExpertMatrix,
    /// Per-expert output scale (`ffn_down_exps.scale`), or all ones.
    pub down_scale: Vec<f32>,
    pub n_used: usize,
    pub n_ff: usize,
    pub n_embd: usize,
}

impl Experts {
    pub fn n_expert(&self) -> usize {
        self.down.n_expert
    }

    pub fn stored_bytes(&self) -> u64 {
        let gu = match &self.gate_up {
            GateUp::Merged(m) => m.stored_bytes(),
            GateUp::Split { gate, up } => gate.stored_bytes() + up.stored_bytes(),
        };
        gu + self.down.stored_bytes()
    }

    /// Routing of one token: `(expert, weight)` for the top `n_used` experts of `logits`.
    pub fn route(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
        let sum: f32 = probs.iter().sum();
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
        let mut idx: Vec<usize> = (0..probs.len()).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        idx.truncate(self.n_used);
        let wsum: f32 = idx
            .iter()
            .map(|&e| probs[e])
            .sum::<f32>()
            .max(6.103_515_6e-5);
        idx.into_iter().map(|e| (e, probs[e] / wsum)).collect()
    }

    /// The MoE output `[n, n_embd]` for expert inputs `x` (`[n, n_embd]`) and each token's routing.
    pub fn forward(&self, x: &[f32], routes: &[Vec<(usize, f32)>]) -> Result<Vec<f32>> {
        let (e_dim, ff) = (self.n_embd, self.n_ff);
        let n = routes.len();
        if x.len() != n * e_dim {
            return Err(Error::InvalidInput(format!(
                "moe: {} inputs for {n} tokens of {e_dim}",
                x.len()
            )));
        }
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.n_expert()];
        for (t, r) in routes.iter().enumerate() {
            for &(e, w) in r {
                by_expert
                    .get_mut(e)
                    .ok_or_else(|| Error::Internal(format!("moe: expert {e} out of range")))?
                    .push((t, w));
            }
        }
        let active: Vec<(usize, &Vec<(usize, f32)>)> = by_expert
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .collect();
        let outs: Vec<Vec<f32>> = active
            .par_iter()
            .map(|&(e, toks)| {
                let m = toks.len();
                let mut xe = Vec::with_capacity(m * e_dim);
                for &(t, _) in toks {
                    xe.extend_from_slice(&x[t * e_dim..(t + 1) * e_dim]);
                }
                let (g, u) = match &self.gate_up {
                    GateUp::Merged(gu) => {
                        let y = gu.matmul(e, &xe, m)?;
                        let mut g = Vec::with_capacity(m * ff);
                        let mut u = Vec::with_capacity(m * ff);
                        for t in 0..m {
                            g.extend_from_slice(&y[t * 2 * ff..t * 2 * ff + ff]);
                            u.extend_from_slice(&y[t * 2 * ff + ff..(t + 1) * 2 * ff]);
                        }
                        (g, u)
                    }
                    GateUp::Split { gate, up } => (gate.matmul(e, &xe, m)?, up.matmul(e, &xe, m)?),
                };
                let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| gelu_tanh(g) * u).collect();
                let mut y = self.down.matmul(e, &h, m)?;
                let s = self.down_scale[e];
                for v in &mut y {
                    *v *= s;
                }
                Ok(y)
            })
            .collect::<Result<_>>()?;
        let mut per_token: Vec<Vec<(usize, f32, usize, usize)>> = vec![Vec::new(); n];
        for (k, &(e, toks)) in active.iter().enumerate() {
            for (j, &(t, w)) in toks.iter().enumerate() {
                per_token[t].push((e, w, k, j));
            }
        }
        let mut out = vec![0f32; n * e_dim];
        for (t, list) in per_token.iter_mut().enumerate() {
            let order: Vec<usize> = routes[t].iter().map(|&(e, _)| e).collect();
            list.sort_by_key(|&(e, ..)| order.iter().position(|&o| o == e));
            let o = &mut out[t * e_dim..(t + 1) * e_dim];
            for &(_, w, k, j) in list.iter() {
                let y = &outs[k][j * e_dim..(j + 1) * e_dim];
                for (a, &b) in o.iter_mut().zip(y) {
                    *a += b * w;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn dot_matches_serial_sum() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32) * 0.25 - 3.0).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 - (i as f32) * 0.125).collect();
        let s: f64 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        assert!((f64::from(dot(&a, &b)) - s).abs() < 1e-3);
    }

    #[test]
    fn gelu_matches_formula() {
        assert_eq!(gelu_tanh(0.0), 0.0);
        assert!((gelu_tanh(1.0) - 0.841_192).abs() < 1e-5);
    }
}
