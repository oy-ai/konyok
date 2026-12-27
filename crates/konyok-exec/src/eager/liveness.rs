// SPDX-License-Identifier: Apache-2.0

//! When a value of a forward is read for the last time, and what is freed then.
//!
//! The readers of a value are counted by graph node, not by plan step, so the count holds whatever
//! tiling runs: a kernel that declines re-tiles the nodes that have not run, and their inputs are
//! still there. After every step [`Liveness::settle`] drops, from the forward's [`Eager`], each
//! value whose last reader ran and the memoised input transforms of such values. Dropping a value
//! only lets go of its handle: the allocator hands the bytes to a later launch of the same stream,
//! which the device runs after everything that read them, so nothing waits.

use crate::eager::cx::{Eager, VALUE_INPUT, node};
use crate::eager::vals::Dyn;
use burn::tensor::Tensor;
use konyok_core::Result;
use konyok_ir::ty::{Graph, NodeId, ValId};

/// The most a forward held at the end of any of its steps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LivePeak {
    /// Device values: activations and expert weights.
    pub values: usize,
    /// Their bytes with those of the memoised input transforms. Two values that share a buffer
    /// (a reshape) count twice.
    pub bytes: u64,
}

/// The values of one forward that a node has yet to read.
#[derive(Debug)]
pub struct Liveness {
    /// Per value: the reads by nodes that have not run.
    pending: Vec<u32>,
    /// Per value: held to the end of the forward.
    kept: Vec<bool>,
    /// Nothing is freed before the end ([`Liveness::hold_all`]).
    frozen: bool,
    ran: Vec<bool>,
    /// Per value: its device bytes while it is held.
    held: Vec<u64>,
    now: LivePeak,
    peak: LivePeak,
}

fn tensor_bytes<const RANK: usize>(tensor: &Tensor<RANK>) -> u64 {
    (tensor.dims().iter().product::<usize>() * tensor.dtype().size()) as u64
}

/// The device bytes of a value (`None`: it lives on the host).
fn device_bytes(value: &Dyn) -> Option<u64> {
    match value {
        Dyn::A2(rows) => Some(tensor_bytes(rows)),
        Dyn::A3(rows) => Some(tensor_bytes(rows)),
        Dyn::Sel(picks) => Some(tensor_bytes(&picks.w)),
        Dyn::Idx(ids) => Some((ids.dims().iter().product::<usize>() * ids.dtype().size()) as u64),
        Dyn::Ids(_) => None,
    }
}

impl Liveness {
    /// The liveness of a forward of `graph` whose caller reads the values `results` after it.
    pub fn new(graph: &Graph, results: &[ValId]) -> Liveness {
        let mut pending = vec![0u32; graph.vals.len()];
        for input in graph.nodes.iter().flat_map(|reader| &reader.ins) {
            if let Some(count) = pending.get_mut(*input as usize) {
                *count += 1;
            }
        }
        let kept = (0..graph.vals.len())
            .map(|value| results.iter().any(|&result| result as usize == value))
            .collect();
        Liveness {
            pending,
            kept,
            frozen: false,
            ran: vec![false; graph.nodes.len()],
            held: vec![0; graph.vals.len()],
            now: LivePeak::default(),
            peak: LivePeak::default(),
        }
    }

    /// [`Liveness::new`] of a forward that holds every value and every memoised transform to its
    /// end: a decode step that a recording may capture. The recorded run may add no page to the
    /// pools, and which pages a run takes would depend on when the host thread drops each buffer.
    pub fn hold_all(graph: &Graph) -> Liveness {
        Liveness {
            frozen: true,
            ..Liveness::new(graph, &[])
        }
    }

    /// The most the forward held after any step so far.
    pub fn peak(&self) -> LivePeak {
        self.peak
    }

    /// `nodes` ran as one step: free what nothing reads any more. A node that already ran is
    /// left out.
    pub fn settle(&mut self, graph: &Graph, nodes: &[NodeId], eager: &mut Eager) -> Result<()> {
        let mut settled = Vec::with_capacity(nodes.len());
        for &id in nodes {
            let done = node(graph, id)?;
            if !std::mem::replace(&mut self.ran[id as usize], true) {
                settled.push(done);
            }
        }
        for done in &settled {
            for &value in done.ins.iter().chain(&done.outs) {
                self.count(value as usize, eager);
            }
            for &input in &done.ins {
                if let Some(count) = self.pending.get_mut(input as usize) {
                    *count = count.saturating_sub(1);
                }
            }
        }
        self.peak.values = self.peak.values.max(self.now.values);
        self.peak.bytes = self.peak.bytes.max(self.now.bytes + eager.memo.bytes());
        if self.frozen {
            return Ok(());
        }
        for done in &settled {
            for &value in done.ins.iter().chain(&done.outs) {
                self.release(value as usize, eager);
            }
        }
        eager
            .memo
            .retain(|key| key.input == VALUE_INPUT && !self.is_dead(key.slot));
        Ok(())
    }

    /// Add value `value` to what is held, once.
    fn count(&mut self, value: usize, eager: &Eager) {
        let bytes = eager.vals.get(value).and_then(Option::as_ref);
        if let (Some(bytes), Some(held @ 0)) =
            (bytes.and_then(device_bytes), self.held.get_mut(value))
        {
            *held = bytes;
            self.now.values += 1;
            self.now.bytes += bytes;
        }
    }

    /// Drop value `value` when it is dead.
    fn release(&mut self, value: usize, eager: &mut Eager) {
        if !self.is_dead(value) {
            return;
        }
        if let Some(slot) = eager.vals.get_mut(value) {
            *slot = None;
        }
        let bytes = self.held.get_mut(value).map_or(0, std::mem::take);
        if bytes > 0 {
            self.now.values -= 1;
            self.now.bytes -= bytes;
        }
    }

    /// Whether no node reads value `value` any more and the caller does not either. The value of
    /// the tokens (0) stays: its rows are the batch's (`Parts::adapters_for`).
    fn is_dead(&self, value: usize) -> bool {
        value != 0
            && self.pending.get(value).is_some_and(|&count| count == 0)
            && self.kept.get(value).is_some_and(|&kept| !kept)
    }
}
