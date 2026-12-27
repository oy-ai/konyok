// SPDX-License-Identifier: Apache-2.0

//! Task B05-combine (T-B, H): brick `combine`; accept `cargo test -p konyok-bricks --test b_combine`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (a[T,K,O], sel[T,K]) → a[T,O]. Attrs: `experts` 1..=4096 (optional; when given, declares the
//! weight `scale?[experts]`, else no weight). Eval: `y[t] = 0`, then for k in order
//! `y[t] += (w[t,k] · scale[id[t,k]]) · x[t,k]` in f32 (no scale: `w[t,k]`).
//! Reference: konyok-quant `cube/moe.rs::combine`.

use crate::attr::prelude::*;

use crate::attr;

#[derive(Debug)]
pub struct Combine;

impl Plugin for Combine {
    fn id(&self) -> &'static str {
        "combine"
    }
}

impl Brick for Combine {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        attr::only(a, &["experts"])?;
        attr::kinds("combine", ins, &[VKind::Act, VKind::Sel])?;
        let &[k, o] = attr::row(&ins[0])?.as_slice() else {
            return Err(attr::bad(format!("combine: a {:?}, want [T,K,O]", ins[0])));
        };
        if attr::row(&ins[1])? != [k] {
            return Err(attr::bad("combine: sel must be [T,K] with the K of a"));
        }
        let weights = match attr::int(a, "experts", 1, 4096)? {
            Some(e) => vec![WTy {
                slot: "scale",
                shape: vec![e as u64],
                optional: true,
            }],
            None => vec![],
        };
        Ok(Sig {
            outs: vec![attr::ty(VKind::Act, &[o])],
            weights,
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
        let _ = (a, st, seqs);
        let scale = match w.first() {
            Some(Some(s)) => Some(attr::weight(s)?),
            _ => None,
        };
        let (xs, x) = attr::f32s(&ins[0])?;
        let HostVal::Sel { k, ids, w: wt } = &ins[1] else {
            return Err(attr::bad("combine: want a sel input"));
        };
        let &[t, kk, o] = xs else {
            return Err(attr::bad(format!("combine: a {xs:?}, want [T,K,O]")));
        };
        if kk != *k || ids.len() != t * kk || wt.len() != ids.len() {
            return Err(attr::bad("combine: sel does not match a"));
        }
        let mut y = vec![0.0f32; t * o];
        for (p, (&id, &wk)) in ids.iter().zip(wt).enumerate() {
            let wk = match &scale {
                Some(s) => {
                    wk * *s
                        .get(id as usize)
                        .ok_or_else(|| attr::bad("combine: id out of range"))?
                }
                None => wk,
            };
            for c in 0..o {
                y[(p / kk) * o + c] += wk * x[p * o + c];
            }
        }
        Ok(vec![HostVal::F32 {
            shape: vec![t, o],
            data: y,
        }])
    }
}

konyok_core::register!(BrickRegistry, Combine);
