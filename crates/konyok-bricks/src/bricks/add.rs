// SPDX-License-Identifier: Apache-2.0

//! Task B08-add (T-B, H): brick `add`; accept `cargo test -p konyok-bricks --test b_add`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (x, y) → a, both of one type. No attrs, no weights. Eval: `x + y`.

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, kinds, only};

#[derive(Debug)]
pub struct Add;

impl Plugin for Add {
    fn id(&self) -> &'static str {
        "add"
    }
}

impl Brick for Add {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &[])?;
        kinds("add", ins, &[VKind::Act, VKind::Act])?;
        if ins[0] != ins[1] {
            return Err(bad(format!(
                "add: inputs {:?} and {:?} differ",
                ins[0], ins[1]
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
        let _ = (a, w, st, seqs);
        let [x, y] = ins else {
            return Err(bad(format!("add: {} inputs, want 2", ins.len())));
        };
        let ((sx, dx), (sy, dy)) = (f32s(x)?, f32s(y)?);
        if sx != sy {
            return Err(bad(format!("add: shapes {sx:?} and {sy:?} differ")));
        }
        Ok(vec![HostVal::F32 {
            shape: sx.to_vec(),
            data: dx.iter().zip(dy).map(|(p, q)| p + q).collect(),
        }])
    }
}

konyok_core::register!(BrickRegistry, Add);
