// SPDX-License-Identifier: Apache-2.0

//! Task E04 (H): the rows whose logits are returned ← `plugins/konyok-model-qwen35/src/model.rs:677–708`
//! at `4c1df10`.

use konyok_core::{Error, Result};
use konyok_graph::{AdapterSegment, ForwardBatch};
use konyok_ir::ty::SeqRows;
use std::ops::Range;

/// What `select_rows` keeps and how the result splits per sequence.
#[derive(Clone, Default)]
pub struct OutRows {
    /// Batch rows, ascending: all of a sequence's rows with `all_logits`, else its last.
    pub idx: Vec<usize>,
    /// Per sequence: its range in `idx`.
    pub per_seq: Vec<Range<usize>>,
    /// The sequences' adapters re-based on `idx`.
    pub adapters: Vec<AdapterSegment>,
}

impl std::fmt::Debug for OutRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutRows")
            .field("idx", &self.idx)
            .field("per_seq", &self.per_seq)
            .field("adapters", &self.adapters.len())
            .finish()
    }
}

/// E04. `seqs[i]` belongs to `batch.seqs[i]`; a row index above `i32::MAX` is `InvalidInput`
/// ("batch too large").
pub fn out_rows(seqs: &[SeqRows], batch: &ForwardBatch) -> Result<OutRows> {
    let mut o = OutRows::default();
    for (s, chunk) in seqs.iter().zip(&batch.seqs) {
        let r0 = o.idx.len();
        let rows = if chunk.all_logits {
            s.rows.clone()
        } else {
            s.rows.end - 1..s.rows.end
        };
        for r in rows {
            if i32::try_from(r).is_err() {
                return Err(Error::InvalidInput("qwen35: batch too large".into()));
            }
            o.idx.push(r);
        }
        if let Some(h) = &chunk.adapter {
            o.adapters
                .push(AdapterSegment::new(r0..o.idx.len(), h.clone()));
        }
        o.per_seq.push(r0..o.idx.len());
    }
    Ok(o)
}
