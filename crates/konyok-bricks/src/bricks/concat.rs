// SPDX-License-Identifier: Apache-2.0

//! Brick `concat` (opset-1 amendment, N07 re-spec); accept `cargo test -p konyok-bricks --test b_concat`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (a[T,…,W0], a[T,…,W1], …) → a[T,…,W0+W1+…]: two or more activations joined along the last
//! axis; every dim but the last is equal (`T` first). No attrs, no weights. Eval: per row (all dims
//! but the last), the inputs' last-axis slices in input order.
//! Use: MLA scores over `[latent | k_rope]` (hy:model.rs:268–300 at 4c1df10: the key row `kvl + nr`
//! = the normed latent then the roped part; the absorbed query `[q_nope · wk_b | q_rope]`).

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, only, row};

#[derive(Debug)]
pub struct Concat;

impl Plugin for Concat {
    fn id(&self) -> &'static str {
        "concat"
    }
}

impl Brick for Concat {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &[])?;
        if ins.len() < 2 || ins.iter().any(|t| t.kind != VKind::Act) {
            let got: Vec<VKind> = ins.iter().map(|t| t.kind).collect();
            return Err(bad(format!("concat: inputs {got:?}, want two or more Act")));
        }
        let lead = &row(&ins[0])?[..];
        let mut width = 0u32;
        for t in ins {
            let r = row(t)?;
            let (&w, rest) = r.split_last().unwrap_or((&0, &[]));
            if r.len() != lead.len() || rest != &lead[..lead.len() - 1] {
                return Err(bad(format!(
                    "concat: {:?} and {:?} differ before the last axis",
                    ins[0], t
                )));
            }
            width = width
                .checked_add(w)
                .ok_or_else(|| bad("concat: width overflows u32"))?;
        }
        let mut dims = ins[0].dims.clone();
        if let Some(last) = dims.last_mut() {
            *last = Dim::C(width);
        }
        Ok(Sig {
            outs: vec![VTy {
                kind: VKind::Act,
                dims,
            }],
            weights: vec![],
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let _ = (a, w, st, seqs);
        if ins.len() < 2 {
            return Err(bad(format!(
                "concat: {} inputs, want two or more",
                ins.len()
            )));
        }
        let parts = ins.iter().map(f32s).collect::<Result<Vec<_>>>()?;
        let (s0, _) = parts[0];
        let Some((_, lead)) = s0.split_last() else {
            return Err(bad("concat: input of rank 0"));
        };
        let rows: usize = lead.iter().product();
        let mut width = 0usize;
        for &(s, d) in &parts {
            match s.split_last() {
                Some((&n, l)) if l == lead && d.len() == rows * n => width += n,
                _ => {
                    return Err(bad(format!(
                        "concat: shapes {s0:?} and {s:?} differ before the last axis"
                    )));
                }
            }
        }
        let mut data = Vec::with_capacity(rows * width);
        for r in 0..rows {
            for &(s, d) in &parts {
                let n = s[s.len() - 1];
                data.extend_from_slice(&d[r * n..(r + 1) * n]);
            }
        }
        let mut shape = s0.to_vec();
        if let Some(last) = shape.last_mut() {
            *last = width;
        }
        Ok(vec![HostVal::F32 { shape, data }])
    }
}

konyok_core::register!(BrickRegistry, Concat);
