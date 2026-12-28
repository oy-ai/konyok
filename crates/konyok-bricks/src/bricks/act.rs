// SPDX-License-Identifier: Apache-2.0

//! Task B07-act (T-B, H): brick `act`; accept `cargo test -p konyok-bricks --test b_act`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type). Attrs: `fn` silu | gelu | gelu_tanh | sigmoid | softplus | `relu_squared`
//! (required). Eval: per value,
//! `konyok_ops::reference::{silu, gelu_erf, gelu_tanh, sigmoid, softplus, relu_squared}_one`.

use crate::attr::{bad, f32s, kinds, need, only, word};
use crate::attr::prelude::*;
use crate::pure::pure_brick;
use konyok_ops::reference as r;

#[derive(Debug)]
pub struct Act;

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

/// `a` in, the same type out; refuses unknown attrs and non-`a` inputs.
fn out(a: &Attrs, ins: &[VTy]) -> Result<VTy> {
    only(a, &["fn"])?;
    pick(a)?;
    kinds("act", ins, &[VKind::Act])?;
    Ok(ins[0].clone())
}

/// The input values with the `fn` scalar applied to each.
fn run(a: &Attrs, ins: &[HostVal]) -> Result<HostVal> {
    let one = pick(a)?;
    let [x] = ins else {
        return Err(bad("act: want one input"));
    };
    let (shape, data) = f32s(x)?;
    Ok(HostVal::F32 {
        shape: shape.to_vec(),
        data: data.iter().map(|&v| one(v)).collect(),
    })
}

pure_brick!(Act, "act", out, run);
