// SPDX-License-Identifier: Apache-2.0

//! Task B01-embed (T-B, H): brick `embed`; accept `cargo test -p konyok-bricks --test b_embed`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! ids[T] → a[T,dim] (lanes 1) or a[T,lanes,dim]. Attrs: `vocab` 1..=2^24, `dim` 1..=2^20
//! (required); `lanes` 1..=64 (default 1); `scale` a number (default 1). Weights: `table[vocab,dim]`.
//! Eval: row `t` (each lane) = `table[ids[t]] · scale`; an id ≥ vocab is an error.
//! Reference: `konyok_ops::reference::embedding` (konyok-graph `blocks.rs::Embedding`).

use crate::attr::prelude::*;

use crate::attr::{bad, int, kinds, need, num, only, u32s, weight};

#[derive(Debug)]
pub struct Embed;

impl Plugin for Embed {
    fn id(&self) -> &'static str {
        "embed"
    }
}

/// `(vocab, dim, lanes, scale)` from the attrs.
fn params(a: &Attrs) -> Result<(i64, i64, i64, f32)> {
    only(a, &["vocab", "dim", "lanes", "scale"])?;
    let vocab = need(int(a, "vocab", 1, 1 << 24)?, "vocab")?;
    let dim = need(int(a, "dim", 1, 1 << 20)?, "dim")?;
    let lanes = int(a, "lanes", 1, 64)?.unwrap_or(1);
    let scale = num(a, "scale")?.unwrap_or(1.0);
    Ok((vocab, dim, lanes, scale as f32))
}

impl Brick for Embed {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let (vocab, dim, lanes, _) = params(a)?;
        kinds("embed", ins, &[VKind::Ids])?;
        let row: Vec<Dim> = match lanes {
            1 => vec![Dim::C(dim as u32)],
            _ => vec![Dim::C(lanes as u32), Dim::C(dim as u32)],
        };
        let mut out = VTy::new(VKind::Act, &[Dim::T]);
        out.dims.extend(row);
        Ok(Sig {
            outs: vec![out],
            weights: vec![WTy {
                slot: "table",
                shape: vec![vocab as u64, dim as u64],
                optional: false,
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
        let _ = (st, seqs);
        let (_, dim, lanes, scale) = params(a)?;
        let [ids] = ins else {
            return Err(bad("embed: want one ids input"));
        };
        let (_, ids) = u32s(ids)?;
        let wt = w
            .first()
            .and_then(Option::as_ref)
            .ok_or_else(|| bad("embed: weight `table` missing"))?;
        let table = weight(wt)?;
        let dim = dim as usize;
        let lanes = lanes as usize;
        let mut rows = vec![0.0; ids.len() * dim];
        konyok_ops::reference::embedding(&table, dim, ids, &mut rows)?;
        let mut out = Vec::with_capacity(rows.len() * lanes);
        for r in rows.chunks_exact(dim) {
            for _ in 0..lanes {
                out.extend(r.iter().map(|v| v * scale));
            }
        }
        let shape = match lanes {
            1 => vec![ids.len(), dim],
            _ => vec![ids.len(), lanes, dim],
        };
        Ok(vec![HostVal::F32 { shape, data: out }])
    }
}

konyok_core::register!(BrickRegistry, Embed);
