// SPDX-License-Identifier: Apache-2.0

//! Task B07-act (T-B, H): brick `act`; accept `cargo test -p konyok-bricks --test b_act`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type). Attrs: `fn` silu | gelu | gelu_tanh | sigmoid | softplus | `relu_squared`
//! (required). Eval: per value,
//! `konyok_ops::reference::{silu, gelu_erf, gelu_tanh, sigmoid, softplus, relu_squared}_one`.

use crate::attr::{bad, f32s, kinds, need, only, word};
use crate::attr::prelude::*;
use konyok_ops::reference as r;

#[derive(Debug)]
pub struct Act;

impl Plugin for Act {
    fn id(&self) -> &'static str {
        "act"
    }
}

/// The scalar function named by the `fn` attr.
fn pick(a: &Attrs) -> Result<fn(f32) -> f32> {
    let f = need(
        word(
            a,
            "fn",
            &["silu", "gelu", "gelu_tanh", "sigmoid", "softplus", "relu_squared"],
        )?,
        "fn",
    )?;
    Ok(match f {
        "silu" => r::silu_one,
        "gelu" => r::gelu_erf_one,
        "gelu_tanh" => r::gelu_tanh_one,
        "sigmoid" => r::sigmoid_one,
        "relu_squared" => r::relu_squared_one,
        _ => r::softplus_one,
    })
}

impl Brick for Act {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["fn"])?;
        pick(a)?;
        kinds("act", ins, &[VKind::Act])?;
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
        _w: &[Option<HostW<'_>>],
        _st: Option<&mut HostState>,
        _seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let one = pick(a)?;
        let [x] = ins else {
            return Err(bad("act: want one input"));
        };
        let (shape, data) = f32s(x)?;
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: data.iter().map(|&v| one(v)).collect(),
        }])
    }
}

konyok_core::register!(BrickRegistry, Act);
