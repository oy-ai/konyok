// SPDX-License-Identifier: Apache-2.0

//! Brick `markov_head` (O opset-1 amendment, the DSpark / dflash drafter); accept
//! `cargo test -p konyok-bricks --test b_markov_head`.
//!
//! (logits a[T,V], ids[T]) → (logits a[T,V], drafts ids[T], feat a[T,R]). Attrs: `rank` R 1..=65536
//! (required); `bonus` bool (default false). Weights `w1[V,R]` (the token rows), `w2[V,R]`.
//! Per sequence of the call (a draft block), chained: `prev_0` = the block's first id (the committed
//! last token); row i: `e = w1[prev_i]`, `logits_i += w2 · e`, `drafts_i = argmax logits_i` (lowest
//! id on ties), `feat_i = e`, `prev_{i+1} = drafts_i`. `bonus` (llama.cpp `!dflash.sample_from_anchor`):
//! the first row of each block keeps its logits and does not move `prev`. An id ≥ V is an error.
//! The confidence head is not here: `sigmoid(conf_proj · [h ; feat] (+ b))` = `concat`, `linear` (out 1),
//! `act` sigmoid, so conf_proj stays an optional part of the graph.
//! Reference: ds:metal/dspark.rs:17-19, 116-153 (MSL), 502-510 at 4c1df10; llama.cpp fork
//! src/models/dflash.cpp:383-460 (`build_dspark_markov_head`).

use crate::attr::{bad, f32s, flag, int, kinds, only, row, ty, u32s, weight};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct MarkovHead;

impl Plugin for MarkovHead {
    fn id(&self) -> &'static str {
        "markov_head"
    }
}

/// `(rank, bonus)`.
fn cfg(a: &Attrs) -> Result<(usize, bool)> {
    only(a, &["rank", "bonus"])?;
    let r = int(a, "rank", 1, 65536)?.ok_or_else(|| bad("markov_head: attr `rank` is required"))?;
    Ok((r as usize, flag(a, "bonus")?.unwrap_or(false)))
}

impl Brick for MarkovHead {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let (r, _) = cfg(a)?;
        kinds("markov_head", ins, &[VKind::Act, VKind::Ids])?;
        let [v] = row(&ins[0])?[..] else {
            return Err(bad(format!(
                "markov_head: logits {:?}, want a[T,V]",
                ins[0]
            )));
        };
        if ins[1].dims.as_slice() != [Dim::T] {
            return Err(bad("markov_head: want ids[T]"));
        }
        let (v, r) = (u64::from(v), r as u64);
        let w = |slot| WTy {
            slot,
            shape: vec![v, r],
            optional: false,
        };
        Ok(Sig {
            outs: vec![ins[0].clone(), ins[1].clone(), ty(VKind::Act, &[r as u32])],
            weights: vec![w("w1"), w("w2")],
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        _: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let (r, bonus) = cfg(a)?;
        let [lg, ids] = ins else {
            return Err(bad("markov_head: want (logits, ids)"));
        };
        let ((shape, lg), (_, ids)) = (f32s(lg)?, u32s(ids)?);
        let &[t, v] = shape else {
            return Err(bad("markov_head: logits shape"));
        };
        let (w1, w2) = match w {
            [Some(a), Some(b)] if a.shape == [v as u64, r as u64] && b.shape == a.shape => {
                (weight(a)?, weight(b)?)
            }
            _ => return Err(bad("markov_head: want weights w1[V,R], w2[V,R]")),
        };
        if ids.len() != t || seqs.iter().any(|s| s.rows.end > t) {
            return Err(bad(
                "markov_head: rows of logits, ids and sequences disagree",
            ));
        }
        let (mut out, mut drafts, mut feat) = (lg.to_vec(), vec![0u32; t], vec![0f32; t * r]);
        for sq in seqs.iter().filter(|s| !s.rows.is_empty()) {
            let mut prev = ids[sq.rows.start] as usize;
            for i in sq.rows.clone() {
                if prev >= v {
                    return Err(bad(format!(
                        "markov_head: id {prev} outside the vocabulary {v}"
                    )));
                }
                let e = &w1[prev * r..(prev + 1) * r];
                feat[i * r..(i + 1) * r].copy_from_slice(e);
                let row = &mut out[i * v..(i + 1) * v];
                let skip = bonus && i == sq.rows.start;
                if !skip {
                    for (o, wr) in row.iter_mut().zip(w2.chunks(r)) {
                        *o += wr.iter().zip(e).map(|(x, y)| x * y).sum::<f32>();
                    }
                }
                let best = (0..v).fold(0, |b, j| if row[j] > row[b] { j } else { b });
                drafts[i] = best as u32;
                if !skip {
                    prev = best;
                }
            }
        }
        Ok(vec![
            HostVal::F32 {
                shape: vec![t, v],
                data: out,
            },
            HostVal::U32 {
                shape: vec![t],
                data: drafts,
            },
            HostVal::F32 {
                shape: vec![t, r],
                data: feat,
            },
        ])
    }
}

konyok_core::register!(BrickRegistry, MarkovHead);
