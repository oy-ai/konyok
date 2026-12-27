// SPDX-License-Identifier: Apache-2.0

//! Task GM2 (H), konyok-m2b §5: gemma4's RoPE with per-pair divisors ("proportional" RoPE), ←
//! `g4:lib.rs:307–371` (`Rope`) at `4c1df10`. Not a kernel file. Accept: `cargo test -p konyok-exec
//! --test prop_rope`.

use burn::tensor::{Device, Tensor, TensorData};

/// RoPE of one layer kind: NeoX over the first `n_rot` dims, angle `pos · θ^(−2i/n_rot) / ff[i]`.
#[derive(Debug)]
pub struct Rope {
    pub n_rot: usize,
    pub theta: f32,
    /// Per-pair divisors (`rope_freqs`), full layers only.
    pub factors: Option<Vec<f32>>,
    /// Device cos / sin tables `[cap, n_rot/2]` for positions `0..cap`, grown on demand.
    table: std::sync::Mutex<Option<(usize, Tensor<2>, Tensor<2>)>>,
}

impl Rope {
    pub fn new(n_rot: usize, theta: f32, factors: Option<Vec<f32>>) -> Rope {
        Rope {
            n_rot,
            theta,
            factors,
            table: std::sync::Mutex::new(None),
        }
    }

    /// cos / sin rows of positions `pos0..pos0+s` as `[1, 1, s, half]`.
    fn rows(&self, device: &Device, pos0: usize, s: usize) -> (Tensor<4>, Tensor<4>) {
        let half = self.n_rot / 2;
        let end = pos0 + s;
        let mut g = self
            .table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.as_ref().is_none_or(|(cap, ..)| *cap < end) {
            konyok_ops::graph::note_baked("a grown RoPE table");
            let cap = end.next_power_of_two().max(4096);
            let mut cos = Vec::with_capacity(cap * half);
            let mut sin = Vec::with_capacity(cap * half);
            for p in 0..cap {
                for i in 0..half {
                    let inv = f64::from(self.theta).powf(-2.0 * i as f64 / self.n_rot as f64);
                    let ff = self.factors.as_ref().map_or(1.0, |f| f64::from(f[i]));
                    let a = p as f64 * inv / ff;
                    cos.push(a.cos() as f32);
                    sin.push(a.sin() as f32);
                }
            }
            *g = Some((
                cap,
                Tensor::<2>::from_data(TensorData::new(cos, [cap, half]), device),
                Tensor::<2>::from_data(TensorData::new(sin, [cap, half]), device),
            ));
        }
        let Some((_, c, sn)) = g.as_ref() else {
            unreachable!("rope table just built")
        };
        if s == 1 && konyok_ops::graph::persistent() {
            if let Some(step) = konyok_ops::step::active(device, pos0) {
                let idx = step.narrow(0, konyok_ops::step::POS, 1);
                return (
                    c.clone().select(0, idx.clone()).reshape([1, 1, 1, half]),
                    sn.clone().select(0, idx).reshape([1, 1, 1, half]),
                );
            }
            konyok_ops::graph::note_baked("a RoPE angle row");
        }
        (
            c.clone().narrow(0, pos0, s).reshape([1, 1, s, half]),
            sn.clone().narrow(0, pos0, s).reshape([1, 1, s, half]),
        )
    }

    /// `x`: `[1, heads, s, d]`; `pos0..pos0+s`.
    pub fn apply(&self, x: Tensor<4>, pos0: usize) -> Tensor<4> {
        let [b, h, s, d] = x.dims();
        let half = self.n_rot / 2;
        let (ct, st) = self.rows(&x.device(), pos0, s);
        let x0 = x.clone().narrow(3, 0, half);
        let x1 = x.clone().narrow(3, half, half);
        let y0 = x0.clone() * ct.clone() - x1.clone() * st.clone();
        let y1 = x0 * st + x1 * ct;
        let rotated = Tensor::cat(vec![y0, y1], 3);
        if self.n_rot == d {
            rotated
        } else {
            Tensor::cat(vec![rotated, x.narrow(3, self.n_rot, d - self.n_rot)], 3)
        }
        .reshape([b, h, s, d])
    }
}
