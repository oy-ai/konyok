// SPDX-License-Identifier: Apache-2.0

//! Task B07-gate (T-B, H): brick `gate`; accept `cargo test -p konyok-bricks --test b_gate`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (x, g) → a, both of one type, or g with last dim 1 (one gate per row, broadcast: the shared
//! expert's `ffn_gate_inp_shexp`). Attrs: `fn` id | sigmoid | silu (required). Eval: `x · fn(g)`
//! with `id` the identity, `konyok_ops::reference::{sigmoid_one, silu_one}`. Reference: konyok-ops
//! `tensor.rs::sigmoid_gate`.

use crate::attr::prelude::*;
use konyok_ir::ty::Dim;
use konyok_ops::reference::{sigmoid_one, silu_one};

use crate::attr::{bad, f32s, kinds, need, only, word};

#[derive(Debug)]
pub struct Gate;

impl Plugin for Gate {
    fn id(&self) -> &'static str {
        "gate"
    }
}

impl Brick for Gate {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["fn"])?;
        need(word(a, "fn", &["id", "sigmoid", "silu"])?, "fn")?;
        kinds("gate", ins, &[VKind::Act, VKind::Act])?;
        let (x, g) = (&ins[0].dims, &ins[1].dims);
        let row = x.len() == g.len()
            && g.last() == Some(&Dim::C(1))
            && x[..x.len() - 1] == g[..g.len() - 1];
        if x != g && !row {
            return Err(bad(format!(
                "gate: shapes {:?} and {:?} differ",
                ins[0].dims, ins[1].dims
            )));
        }
        Ok(Sig {
            outs: vec![ins[0].clone()],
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
        let _ = (w, st, seqs);
        let one: fn(f32) -> f32 = match need(word(a, "fn", &["id", "sigmoid", "silu"])?, "fn")? {
            "id" => |v| v,
            "sigmoid" => sigmoid_one,
            _ => silu_one,
        };
        let [x, g] = ins else {
            return Err(bad("gate: want 2 inputs (x, g)"));
        };
        let (shape, xs) = f32s(x)?;
        let (gs, gv) = f32s(g)?;
        let row = shape.len() == gs.len()
            && gs.last() == Some(&1)
            && gs[..gs.len() - 1] == shape[..shape.len() - 1];
        if shape != gs && !row {
            return Err(bad(format!("gate: shapes {shape:?} and {gs:?} differ")));
        }
        let per = if shape == gs {
            1
        } else {
            shape[shape.len() - 1].max(1)
        };
        let data = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| x * one(gv[i / per]))
            .collect();
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data,
        }])
    }
}

konyok_core::register!(BrickRegistry, Gate);
