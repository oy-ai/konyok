// SPDX-License-Identifier: Apache-2.0

//! Per-request adapters (LoRA and friends). L6 (`konyok-train`) implements [`AdapterHook`] for trained
//! adapters; [`Linear`](crate::Linear) asks the hook of the current sequence for a delta at every
//! *site* (the logical weight name from the arch spec, e.g. `layers.12.attn.wq`).
//!
//! Serving rule: adapters are per sequence, so one batch may mix adapters (BGMV-style kernels in M3;
//! the reference path asks each segment's hook for the delta of its rows). A model plugin turns its
//! batch into row segments with [`segments_for_batch`] (or [`AdapterSegment::all`] for a service call)
//! and passes the same slice to every `Linear` of the forward.

use crate::model::ForwardBatch;
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use std::ops::Range;
use std::sync::Arc;

/// Supplies output deltas for linear sites.
pub trait AdapterHook: Send + Sync {
    /// Stable id (adapter name + sha256), reported in responses and logs.
    fn id(&self) -> &str;

    /// `Some(delta)` (`[tokens, out_features]`) to add to the base output of `site` for input `x`
    /// (`[tokens, in_features]`, the *untransformed* activation of this segment's rows), or `None`
    /// when this adapter does not touch `site`. On an autodiff device the delta carries the graph
    /// to the adapter's parameters.
    fn delta(&self, site: &str, x: &Tensor<2>) -> Result<Option<Tensor<2>>>;
}

/// One adapter applied to a contiguous run of rows (tokens) of a batched activation. A mixed batch
/// passes several segments; rows outside every segment get no delta (base model).
#[derive(Clone)]
pub struct AdapterSegment {
    pub rows: Range<usize>,
    pub hook: Arc<dyn AdapterHook>,
}

impl std::fmt::Debug for AdapterSegment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdapterSegment")
            .field("rows", &self.rows)
            .field("hook", &self.hook.id())
            .finish()
    }
}

impl AdapterSegment {
    pub fn new(rows: Range<usize>, hook: Arc<dyn AdapterHook>) -> AdapterSegment {
        AdapterSegment { rows, hook }
    }

    /// One adapter for all `n_rows` rows (a service call, a training batch).
    pub fn all(n_rows: usize, hook: Arc<dyn AdapterHook>) -> AdapterSegment {
        AdapterSegment {
            rows: 0..n_rows,
            hook,
        }
    }
}

/// The row segments of a batch whose sequences are concatenated in order (`seqs[0]`'s tokens first):
/// one segment per sequence with an adapter; consecutive sequences sharing one adapter (`Arc::ptr_eq`)
/// merge into one segment.
pub fn segments_for_batch(batch: &ForwardBatch) -> Vec<AdapterSegment> {
    let mut out: Vec<AdapterSegment> = Vec::new();
    let mut row = 0;
    for seq in &batch.seqs {
        let n = seq.tokens.len();
        if let Some(hook) = &seq.adapter
            && n > 0
        {
            match out.last_mut() {
                Some(last) if last.rows.end == row && Arc::ptr_eq(&last.hook, hook) => {
                    last.rows.end = row + n;
                }
                _ => out.push(AdapterSegment::new(row..row + n, Arc::clone(hook))),
            }
        }
        row += n;
    }
    out
}

/// Check that `segments` are well-formed (`start <= end`), inside `0..n_rows` and pairwise disjoint.
pub fn validate_segments(segments: &[AdapterSegment], n_rows: usize) -> Result<()> {
    let mut spans: Vec<&Range<usize>> = Vec::with_capacity(segments.len());
    for s in segments {
        if s.rows.start > s.rows.end {
            return Err(Error::InvalidInput(format!(
                "adapter segment {:?} is reversed",
                s.rows
            )));
        }
        if s.rows.end > n_rows {
            return Err(Error::InvalidInput(format!(
                "adapter segment {:?} beyond {n_rows} rows",
                s.rows
            )));
        }
        if !s.rows.is_empty() {
            spans.push(&s.rows);
        }
    }
    spans.sort_by_key(|r| r.start);
    for w in spans.windows(2) {
        if let [a, b] = w
            && b.start < a.end
        {
            return Err(Error::InvalidInput(format!(
                "adapter segments {a:?} and {b:?} overlap"
            )));
        }
    }
    Ok(())
}
