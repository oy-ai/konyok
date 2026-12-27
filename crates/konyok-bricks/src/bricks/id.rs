// SPDX-License-Identifier: Apache-2.0

//! Task B08-id (T-B, H): brick `id`; accept `cargo test -p konyok-bricks --test b_id`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type). No attrs. Weights: `s?[W]` (W = last dim; it only binds a tensor to a site
//! and is never read). Eval: `x`.

use crate::attr::{bad, kinds, only, row};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct Id;

impl Plugin for Id {
    fn id(&self) -> &'static str {
        "id"
    }
}

impl Brick for Id {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &[])?;
        let [x] = ins else {
            return Err(bad("id: want one input"));
        };
        kinds("id", ins, &[VKind::Act])?;
        let w = *row(x)?.last().ok_or_else(|| bad("id: no row dim"))?;
        Ok(Sig {
            outs: vec![x.clone()],
            weights: vec![WTy {
                slot: "s",
                shape: vec![u64::from(w)],
                optional: true,
            }],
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
        match ins {
            [x] => Ok(vec![x.clone()]),
            _ => Err(bad("id: want one input")),
        }
    }
}

konyok_core::register!(BrickRegistry, Id);
