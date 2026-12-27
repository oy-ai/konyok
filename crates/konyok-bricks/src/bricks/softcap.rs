// SPDX-License-Identifier: Apache-2.0

//! Task B08-softcap (T-B, H): brick `softcap`; accept `cargo test -p konyok-bricks --test b_softcap`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type). Attrs: `cap` a number > 0 (required). Eval: `cap · tanh(x / cap)`.
//! Reference: gemma4 `lib.rs::logits`.

use crate::attr::{bad, f32s, kinds, need, num, only};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct Softcap;

impl Plugin for Softcap {
    fn id(&self) -> &'static str {
        "softcap"
    }
}

/// The `cap` attr: a number > 0 (finite, since `num` refuses the rest).
fn cap(a: &Attrs) -> Result<f32> {
    only(a, &["cap"])?;
    let c = need(num(a, "cap")?, "cap")?;
    if c <= 0.0 {
        return Err(bad(format!("attr `cap` = {c}: want a number > 0")));
    }
    Ok(c as f32)
}

impl Brick for Softcap {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        kinds("softcap", ins, &[VKind::Act])?;
        cap(a)?;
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
        let c = cap(a)?;
        let [x] = ins else {
            return Err(bad("softcap: want one input"));
        };
        let (shape, data) = f32s(x)?;
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: data.iter().map(|&v| c * (v / c).tanh()).collect(),
        }])
    }
}

konyok_core::register!(BrickRegistry, Softcap);
