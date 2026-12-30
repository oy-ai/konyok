// SPDX-License-Identifier: Apache-2.0

//! Brick `accept`: greedy speculative verification; accept
//! `cargo test -p konyok-bricks --test it b_accept::`.
//!
//! ids[T], ids[T] → ids[S], ids[S] (S = the sequences of the call). The first input holds each
//! row's input token — a sequence's newest token, then its drafts; the second the model's choice
//! after each row. Per sequence, `konyok_decode::speculative::greedy_accept` keeps the drafts up
//! to the first disagreement with the model; each output holds one entry per sequence: the number
//! of rows to keep (1 + the accepted drafts) and the token that follows them — the tokens plain
//! greedy decode would write. No attrs, no weights, no state. Refusals in `infer` and `eval` are
//! `Error::Format`: inputs of different length, rows outside the inputs, a sequence without rows.
//! Example: tokens `[7, 8, 3]`, choices `[8, 9, 10]`: draft 8 is right, draft 3 is wrong; keep 2
//! rows, next token 9.

use crate::attr::{bad, kinds, only, ty, u32s};
use crate::attr::prelude::*;
use konyok_decode::speculative::greedy_accept;

#[derive(Debug)]
pub struct Accept;

/// The signature of the brick: two ids[T] inputs, no attrs, two ids outputs of one value each.
fn accept_sig(a: &Attrs, ins: &[VTy]) -> Result<Sig> {
    only(a, &[])?;
    kinds("accept", ins, &[VKind::Ids, VKind::Ids])?;
    if ins[0].dims.as_slice() != [Dim::T] || ins[1].dims.as_slice() != [Dim::T] {
        return Err(bad(format!(
            "accept: inputs {ins:?}, want ids[T], ids[T]"
        )));
    }
    Ok(Sig {
        outs: vec![ty(VKind::Ids, &[]), ty(VKind::Ids, &[])],
        weights: vec![],
        state: None,
    })
}

/// Per sequence, the rows to keep (1 + the accepted drafts) and the token that follows them.
fn accept_run(a: &Attrs, ins: &[HostVal], seqs: &[SeqRows]) -> Result<Vec<HostVal>> {
    only(a, &[])?;
    let [tokens, chosen] = ins else {
        return Err(bad("accept: want two inputs ids[T], ids[T]"));
    };
    let (token_shape, tokens) = u32s(tokens)?;
    let (chosen_shape, chosen) = u32s(chosen)?;
    let [t] = token_shape else {
        return Err(bad(format!(
            "accept: input shape {token_shape:?}, want [T]"
        )));
    };
    if chosen_shape != token_shape || tokens.len() != *t || chosen.len() != *t {
        return Err(bad(format!(
            "accept: inputs of different length ({token_shape:?}, {chosen_shape:?})"
        )));
    }
    let (mut kept, mut next) = (Vec::new(), Vec::new());
    for sq in seqs {
        if sq.rows.is_empty() || sq.rows.end > *t {
            return Err(bad(format!(
                "accept: sequence rows {:?} empty or outside the inputs [T] with T = {t}",
                sq.rows
            )));
        }
        let (mut seq_tokens, mut seq_choices) = (Vec::new(), Vec::new());
        for row in sq.rows.clone() {
            let Some(token) = tokens.get(row) else {
                return Err(bad("accept: rows outside the inputs"));
            };
            let Some(choice) = chosen.get(row) else {
                return Err(bad("accept: rows outside the inputs"));
            };
            seq_tokens.push(*token);
            seq_choices.push(*choice);
        }
        let (accepted, token) = greedy_accept(&seq_choices, &seq_tokens[1..]);
        let keep = u32::try_from(accepted + 1)
            .map_err(|_| bad("accept: more rows to keep than u32::MAX"))?;
        kept.push(keep);
        next.push(token);
    }
    Ok(vec![
        HostVal::U32 {
            shape: vec![seqs.len()],
            data: kept,
        },
        HostVal::U32 {
            shape: vec![seqs.len()],
            data: next,
        },
    ])
}

impl Plugin for Accept {
    fn id(&self) -> &'static str {
        "accept"
    }
}

impl Brick for Accept {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        accept_sig(a, ins)
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        _w: &[Option<HostW<'_>>],
        _st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        accept_run(a, ins, seqs)
    }
}

konyok_core::register!(BrickRegistry, Accept);
