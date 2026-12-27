// SPDX-License-Identifier: Apache-2.0

//! Task B15-argmax (T-B, H): brick `argmax`; accept `cargo test -p konyok-bricks --test b_argmax`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,V] → ids[T]. No attrs. Eval per row: `konyok_decode::sampler::argmax` (lowest id on ties,
//! NaN skipped; an all-NaN row is an error). Reference: konyok-ops `tensor.rs::argmax_rows`.

use crate::attr::{bad, f32s, kinds, only, row, ty};
use crate::attr::prelude::*;
use konyok_decode::sampler::argmax;

#[derive(Debug)]
pub struct Argmax;

impl Plugin for Argmax {
    fn id(&self) -> &'static str {
        "argmax"
    }
}

impl Brick for Argmax {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &[])?;
        kinds("argmax", ins, &[VKind::Act])?;
        if row(&ins[0])?.len() != 1 {
            return Err(bad(format!("argmax: input a[T, V] expected, got {ins:?}")));
        }
        Ok(Sig {
            outs: vec![ty(VKind::Ids, &[])],
            weights: Vec::new(),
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
        only(a, &[])?;
        let [x] = ins else {
            return Err(bad("argmax: one input a[T, V] expected"));
        };
        let (shape, data) = f32s(x)?;
        let [t, v] = shape else {
            return Err(bad(format!("argmax: input shape {shape:?}, want [T, V]")));
        };
        if *v == 0 || data.len() != t * v {
            return Err(bad(format!(
                "argmax: data of {shape:?} with V = 0 or wrong length"
            )));
        }
        let ids = data
            .chunks(*v)
            .enumerate()
            .map(|(r, lg)| argmax(lg).ok_or_else(|| bad(format!("argmax: row {r} is all NaN"))))
            .collect::<Result<Vec<u32>>>()?;
        Ok(vec![HostVal::U32 {
            shape: vec![*t],
            data: ids,
        }])
    }
}

konyok_core::register!(BrickRegistry, Argmax);
