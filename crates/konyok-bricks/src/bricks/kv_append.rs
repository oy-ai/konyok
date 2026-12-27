// SPDX-License-Identifier: Apache-2.0

//! Task B11-kv_append (T-B, H): brick `kv_append`; accept `cargo test -p konyok-bricks --test b_kv_append`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! k a[T,Hk,D] (, v of the same type) → nothing; state `Kv`. One input: the value row
//! is the key row. Eval per sequence (`st` required, `per_seq[slot]` must exist): cut the vector to
//! `pos0 · 2·Hk·D` values (shorter = a gap, an error), then append per row the key row and the value
//! row (the `Kv` layout of the crate docs). Returns no values.
//! M4-C0b (additive): attr `ver` (bool, default false); `ver: true` yields the version value
//! `ids[1]` = the rows held after the append, summed over the call's sequences (as `kv_compress`),
//! which an `attend` of the same state reads as its version input (state as values, konyok-m4 §1.1).
//! Reference: konyok-ops `tensor.rs::kv_store`, konyok-cache `paged.rs`.

use crate::attr::prelude::*;
use konyok_ir::ty::Dim;

use crate::attr::{bad, f32s, flag, only, row};

#[derive(Debug)]
pub struct KvAppend;

impl Plugin for KvAppend {
    fn id(&self) -> &'static str {
        "kv_append"
    }
}

impl Brick for KvAppend {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["ver"])?;
        let ver = flag(a, "ver")?.unwrap_or(false);
        let k = match ins {
            [k] => k,
            [k, v] if k == v => k,
            _ => return Err(bad("kv_append: want k (and v of the same type)")),
        };
        if k.kind != VKind::Act || row(k)?.len() != 2 {
            return Err(bad("kv_append: k must be an activation [T, Hk, D]"));
        }
        Ok(Sig {
            outs: if ver {
                vec![VTy::new(VKind::Ids, &[Dim::C(1)])]
            } else {
                Vec::new()
            },
            weights: Vec::new(),
            state: Some(StateKind::Kv),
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
        let _ = w;
        let ver = flag(a, "ver")?.unwrap_or(false);
        let st = st.ok_or_else(|| bad("kv_append: needs the Kv state"))?;
        let (shape, k) = f32s(ins.first().ok_or_else(|| bad("kv_append: no input"))?)?;
        let v = match ins.get(1) {
            Some(v) => f32s(v)?.1,
            None => k,
        };
        let row: usize = shape.iter().skip(1).product();
        let mut held: u32 = 0;
        for s in seqs {
            let cache = st
                .per_seq
                .get_mut(s.slot)
                .ok_or_else(|| bad("kv_append: no state for this slot"))?;
            let keep = s
                .pos0
                .checked_mul(2 * row)
                .ok_or_else(|| bad("kv_append: position overflows"))?;
            if cache.len() < keep {
                return Err(bad(format!("kv_append: gap before position {}", s.pos0)));
            }
            cache.truncate(keep);
            for r in s.rows.clone() {
                let span = r * row..(r + 1) * row;
                let kr = k
                    .get(span.clone())
                    .ok_or_else(|| bad("kv_append: rows past the input"))?;
                let vr = v
                    .get(span)
                    .ok_or_else(|| bad("kv_append: rows past the input"))?;
                cache.extend_from_slice(kr);
                cache.extend_from_slice(vr);
            }
            let rows = u32::try_from(s.pos0 + s.rows.len()).unwrap_or(u32::MAX);
            held = held.saturating_add(rows);
        }
        if !ver {
            return Ok(Vec::new());
        }
        Ok(vec![HostVal::U32 {
            shape: vec![1],
            data: vec![held],
        }])
    }
}

konyok_core::register!(BrickRegistry, KvAppend);
