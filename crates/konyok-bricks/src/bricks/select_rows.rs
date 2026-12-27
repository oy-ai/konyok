// SPDX-License-Identifier: Apache-2.0

//! Task B15-select_rows (T-B, H): brick `select_rows`; accept `cargo test -p konyok-bricks --test b_select_rows`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a → a (same type). No attrs. Eval: the last row of every sequence, in sequence order (the
//! output has one row per sequence).

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, kinds, only, row};

#[derive(Debug)]
pub struct SelectRows;

impl Plugin for SelectRows {
    fn id(&self) -> &'static str {
        "select_rows"
    }
}

impl Brick for SelectRows {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &[])?;
        kinds("select_rows", ins, &[VKind::Act])?;
        row(&ins[0])?;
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
        let _ = (w, st);
        only(a, &[])?;
        let [x] = ins else {
            return Err(bad("select_rows: want one input"));
        };
        let (shape, data) = f32s(x)?;
        let Some((&t, rest)) = shape.split_first() else {
            return Err(bad("select_rows: input has no rows"));
        };
        let rl: usize = rest.iter().product();
        if data.len() != t * rl {
            return Err(bad("select_rows: data does not match the shape"));
        }
        let mut out = Vec::with_capacity(seqs.len() * rl);
        for s in seqs {
            if s.rows.is_empty() || s.rows.end > t {
                return Err(bad("select_rows: sequence rows outside the input"));
            }
            let r = s.rows.end - 1;
            out.extend_from_slice(&data[r * rl..(r + 1) * rl]);
        }
        let mut oshape = vec![seqs.len()];
        oshape.extend_from_slice(rest);
        Ok(vec![HostVal::F32 {
            shape: oshape,
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, SelectRows);
