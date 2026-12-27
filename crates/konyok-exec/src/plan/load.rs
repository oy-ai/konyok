// SPDX-License-Identifier: Apache-2.0

//! Task W2-12 (S): [`PlanLoad`]: header-only, and on a device: map, derived weights, state and
//! scratch allocation, format lists (`ds:metal/mod.rs:588–627`), prewarm and residency
//! (`704–732`).
//!
//! Every buffer a kernel's `prepare` asks for is a reference ([`B`] over a `BufRef`): a weight is
//! an entry of the plan's weight table (`BufId::W`, one per file tensor by source and name, or
//! per derived key), a value part, scratch buffer, state part or io buffer is named by its id,
//! sized as the old engines allocate it (`ds:metal/mod.rs` `Wt`, `Act`). The declarations
//! ([`Decls`]) are recorded as they come, so the planner sizes the arena, scratch and state from
//! them. Header-only nothing is read or allocated: the weight table, the declarations and the
//! format lists are what the device side (W2-13 `DevEnc`, W2-17) maps, allocates, compiles,
//! prewarms and makes resident.

use super::cx::{B, LibFmts, PlanLoad, Wt};
use super::state::Tail;
use crate::metal::fmt::Fmt;
use konyok_core::{Error, GgmlType, Result};
use konyok_ir::kernel::{BufId, BufRef, Io};
use konyok_ir::{Graph, NodeId, ValId};
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::{AttrVal, BoundWeight, Val};
use konyok_plan::plan::{Decls, Tie};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

/// A derived weight: bytes, ggml type, values per row, rows.
pub type Derived = (Vec<u8>, u32, usize, usize);

/// Steps of uniforms the device sampler holds (`ds:metal/mod.rs` `UNI_MAX`).
const UNI_MAX: u64 = 4096;

/// What one entry of the weight table is.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) enum Entry {
    /// A file tensor of source `src` (`main`, `host`, `attach.<id>`).
    File { src: String, name: String },
    /// A file tensor whose rows only the host reads ([`PlanLoad::host_rows`]).
    Rows { src: String, name: String },
    /// A plain vector weight stored in another type, converted to f32 at load.
    F32 { src: String, name: String },
    /// A weight made at load by a kernel ([`PlanLoad::derived`]); its bytes (empty header-only).
    /// The device takes the bytes when it uploads them, so that they are in memory once.
    Made {
        key: String,
        bytes: Mutex<Option<Vec<u8>>>,
    },
}

/// What a [`PlanLoad`] holds (W2-12).
/// What a model's plans are built for: the same for its own and its attachments'
/// ([`PlanLoad::set_target`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Target {
    tops: bool,
    /// Rows of a call a sequence can go back into ([`PlanLoad::set_undo_rows`]).
    undo_rows: usize,
    /// Rows of a decode call at most ([`PlanLoad::set_call_rows`]).
    call_rows: usize,
}

pub(crate) struct Inner {
    r: Arc<Resolved>,
    g: Arc<Graph>,
    /// The sources by id: `main` always; `host` for an attached part on its target.
    srcs: BTreeMap<String, Arc<dyn WeightSource>>,
    max_t: usize,
    max_ctx: usize,
    target: Target,
    headless: bool,
    decls: Decls,
    /// What the fixed tails of the state parts hold ([`PlanLoad::tail`]).
    tails: Vec<(u32, u8, Tail)>,
    /// In-place writes ([`PlanLoad::in_place`]): output part, input part.
    ties: Vec<Tie>,
    /// The weight table: `BufId::W(i)` is entry `i`.
    pub(crate) table: Vec<(Entry, Wt)>,
    /// Table index by entry key.
    by_key: HashMap<String, u32>,
    /// Scratch index by name.
    scratch: HashMap<&'static str, u32>,
    pub(crate) fmts: BTreeMap<&'static str, LibFmts>,
    /// Kernels built while loading ([`PlanLoad::kernel`]).
    pub(crate) kernels: BTreeSet<&'static str>,
}

/// Bytes of one row of `k` values of ggml type `ty` (checked: shapes come from headers).
fn row_bytes(ty: u32, k: usize) -> Result<usize> {
    let f = konyok_quant::format_for_ggml(GgmlType(ty))?;
    konyok_quant::row_bytes(f, k)
}

/// A table entry's [`Wt`] (`ds:metal/mod.rs` `wt`): `shape` row-major, `[n_expert,] rows, k`;
/// leading dimensions past three fold into the expert count.
fn wt_of(id: u32, ty: u32, shape: &[u64]) -> Result<Wt> {
    let us = |d: u64| {
        usize::try_from(d).map_err(|_| Error::Format(format!("tensor dimension {d} past usize")))
    };
    let over = || Error::Format("tensor size overflows".into());
    let (k, rows, ne) = match shape {
        [] => (1, 1, 1),
        [k] => (us(*k)?, 1, 1),
        [r, k] => (us(*k)?, us(*r)?, 1),
        [lead @ .., r, k] => {
            let mut ne = 1usize;
            for d in lead {
                ne = ne.checked_mul(us(*d)?).ok_or_else(over)?;
            }
            (us(*k)?, us(*r)?, ne)
        }
    };
    let rb = row_bytes(ty, k)?;
    let len = rows
        .checked_mul(rb)
        .and_then(|b| b.checked_mul(ne))
        .ok_or_else(over)?;
    Ok(Wt {
        buf: B(BufRef {
            id: BufId::W(id),
            off: 0,
            len: len as u64,
        }),
        fmt: Fmt::of_ggml(ty),
        ty,
        k,
        rows,
        n_expert: ne,
        rb,
    })
}

impl Inner {
    /// The bound weight at slot `slot` of node `n`; `None` when it is optional and absent.
    fn bound(&self, n: NodeId, slot: &str) -> Result<Option<&BoundWeight>> {
        let node = self
            .g
            .nodes
            .get(n as usize)
            .ok_or_else(|| Error::NotFound(format!("node {n}")))?;
        let i = node
            .sig
            .weights
            .iter()
            .position(|w| w.slot == slot)
            .ok_or_else(|| {
                Error::NotFound(format!("node {n} ({}): no weight slot {slot:?}", node.name))
            })?;
        let Some(wi) = node.w.get(i).copied().flatten() else {
            return Ok(None);
        };
        let bw =
            self.r.weights.get(wi as usize).ok_or_else(|| {
                Error::Format(format!("node {n}: weight index {wi} out of range"))
            })?;
        Ok(bw.file.as_ref().map(|_| bw))
    }

    /// Add an entry under `key` (or find it): its [`Wt`] from `ty` and `shape`.
    fn add(&mut self, key: String, e: Entry, ty: u32, shape: &[u64]) -> Result<Wt> {
        if let Some(&i) = self.by_key.get(&key) {
            return Ok(self.table[i as usize].1.clone());
        }
        let id = u32::try_from(self.table.len())
            .map_err(|_| Error::Format("weight table past u32".into()))?;
        let w = wt_of(id, ty, shape)?;
        self.table.push((e, w.clone()));
        self.by_key.insert(key, id);
        Ok(w)
    }

    fn wt_opt(&mut self, n: NodeId, slot: &str) -> Result<Option<Wt>> {
        self.file_wt(n, slot, false)
    }

    fn file_wt(&mut self, n: NodeId, slot: &str, rows: bool) -> Result<Option<Wt>> {
        let Some(bw) = self.bound(n, slot)? else {
            return Ok(None);
        };
        let (src, name) = (bw.src.clone(), bw.file.clone().unwrap_or_default());
        let (ty, shape) = match &bw.ty {
            Some(t) => (t.ggml.0, t.shape.clone()),
            None => {
                let s = self.srcs.get(&src).ok_or_else(|| {
                    Error::NotFound(format!(
                        "weight {}: source {src:?} is not open",
                        bw.declared
                    ))
                })?;
                let t = konyok_mdf::tensors::ty_of(&s.tensor(&name)?)?;
                (t.ggml.0, t.shape)
            }
        };
        let (key, entry) = if rows {
            (format!("rows\0{src}\0{name}"), Entry::Rows { src, name })
        } else {
            (format!("{src}\0{name}"), Entry::File { src, name })
        };
        self.add(key, entry, ty, &shape).map(Some)
    }
}

impl PlanLoad {
    /// W2-12. Header only: shapes and formats from `src`'s header, buffers as references.
    pub fn header(
        r: Arc<Resolved>,
        g: Arc<Graph>,
        src: Arc<dyn WeightSource>,
        max_t: usize,
        max_ctx: usize,
    ) -> Result<PlanLoad> {
        let mut srcs = BTreeMap::new();
        srcs.insert("main".to_string(), src);
        Ok(PlanLoad(Inner {
            r,
            g,
            srcs,
            max_t,
            max_ctx,
            target: Target {
                tops: false,
                undo_rows: 0,
                call_rows: super::device::GEMV_T,
            },
            headless: false,
            decls: Decls::default(),
            tails: Vec::new(),
            ties: Vec::new(),
            table: Vec::new(),
            by_key: HashMap::new(),
            scratch: HashMap::new(),
            fmts: BTreeMap::new(),
            kernels: BTreeSet::new(),
        }))
    }
    /// Open one more source as `id` (an attached part reads its target's tensors as `host`).
    pub(crate) fn with_source(&mut self, id: &str, src: Arc<dyn WeightSource>) {
        self.0.srcs.insert(id.to_string(), src);
    }
    /// The source `id` (`main`: the file the plan was loaded from).
    pub(crate) fn source(&self, id: &str) -> Option<&Arc<dyn WeightSource>> {
        self.0.srcs.get(id)
    }
    /// What `prepare` declared so far.
    pub fn decls(&self) -> &Decls {
        &self.0.decls
    }
    /// The weight bound at slot `slot` of node `n`.
    pub fn wt(&mut self, n: NodeId, slot: &str) -> Result<Wt> {
        self.0
            .wt_opt(n, slot)?
            .ok_or_else(|| Error::NotFound(format!("node {n}: weight slot {slot:?} is absent")))
    }
    pub fn wt_opt(&mut self, n: NodeId, slot: &str) -> Result<Option<Wt>> {
        self.0.wt_opt(n, slot)
    }
    /// The weight at `slot` of node `n` for host work that reads single rows of it
    /// ([`konyok_ir::kernel::Encoder::at_start`]); no launch may bind it. Only the pages of the
    /// rows read come into memory, and the system may take them back. A weight that a launch reads
    /// too is an entry of its own ([`PlanLoad::wt`]).
    pub fn host_rows(&mut self, n: NodeId, slot: &str) -> Result<Wt> {
        self.0
            .file_wt(n, slot, true)?
            .ok_or_else(|| Error::NotFound(format!("node {n}: weight slot {slot:?} is absent")))
    }
    /// A plain (f32) vector weight.
    pub fn vec(&mut self, n: NodeId, slot: &str) -> Result<B> {
        let w = self.wt(n, slot)?;
        if w.ty == GgmlType::F32.0 {
            return Ok(w.buf);
        }
        let Some(bw) = self.0.bound(n, slot)? else {
            return Err(Error::NotFound(format!("node {n}: weight slot {slot:?}")));
        };
        let (src, name) = (bw.src.clone(), bw.file.clone().unwrap_or_default());
        let numel =
            w.k.checked_mul(w.rows)
                .and_then(|x| x.checked_mul(w.n_expert))
                .ok_or_else(|| Error::Format("tensor size overflows".into()))?;
        let key = format!("f32\0{src}\0{name}");
        let v = self.0.add(
            key,
            Entry::F32 { src, name },
            GgmlType::F32.0,
            &[numel as u64],
        )?;
        Ok(v.buf)
    }
    pub fn producer(&self, v: ValId) -> Option<NodeId> {
        self.0.g.vals.get(v as usize).and_then(|x| x.src)
    }
    /// A weight converted at load (`make`: bytes, ggml type, k, rows), cached by `key`.
    pub fn derived(
        &mut self,
        key: &str,
        make: &mut dyn FnMut(&dyn WeightSource) -> Result<Derived>,
    ) -> Result<Wt> {
        let k = format!("made\0{key}");
        if let Some(&i) = self.0.by_key.get(&k) {
            return Ok(self.0.table[i as usize].1.clone());
        }
        let src = self
            .0
            .srcs
            .get("main")
            .cloned()
            .ok_or_else(|| Error::Internal("PlanLoad: no main source".into()))?;
        let (bytes, ty, kk, rows) = make(src.as_ref())?;
        let e = Entry::Made {
            key: key.to_string(),
            bytes: Mutex::new(Some(bytes)),
        };
        self.0.add(k, e, ty, &[rows as u64, kk as u64])
    }
    /// Part `part` of value `v`, `row_bytes` per row, under the hint `hint` (the `Act` field).
    pub fn val(&mut self, v: ValId, part: u8, hint: &'static str, row_bytes: u64) -> B {
        let d = &mut self.0.decls;
        if !d.hints.contains(&(v, part, hint, row_bytes)) {
            d.hints.push((v, part, hint, row_bytes));
        }
        B(BufRef {
            id: BufId::Val(v, part),
            off: 0,
            len: row_bytes.saturating_mul(self.0.max_t as u64),
        })
    }
    /// The rows whose logits one call may ask for: those of the largest decode call.
    pub fn head_rows(&self) -> usize {
        self.call_rows().min(self.max_t())
    }
    /// The logits as part 0 of value `value`, `row_bytes` per row, with room for
    /// [`PlanLoad::head_rows`] of them.
    pub fn logits(&mut self, value: ValId, row_bytes: u64) -> B {
        let rows = self.head_rows() as u64;
        let limits = &mut self.0.decls.most_rows;
        if !limits.contains(&(value, 0, rows)) {
            limits.push((value, 0, rows));
        }
        let mut logits = self.val(value, 0, "logits", row_bytes);
        logits.0.len = row_bytes.saturating_mul(rows);
        logits
    }
    /// Part `part` of value `out` is written in place over part `part` of value `inp` (a stream
    /// writer such as the ds `ngram_gate`): the arena gives both one slot
    /// (`konyok_plan::plan::layout`). Both parts must be hinted ([`PlanLoad::val`]).
    pub fn in_place(&mut self, out: ValId, inp: ValId, part: u8) {
        let t = ((out, part), (inp, part));
        if out != inp && !self.0.ties.contains(&t) {
            self.0.ties.push(t);
        }
    }
    /// The in-place writes declared so far.
    pub fn ties(&self) -> &[Tie] {
        &self.0.ties
    }
    pub fn scratch(&mut self, name: &'static str, bytes: u64) -> B {
        let d = &mut self.0.decls;
        let i = match self.0.scratch.get(name) {
            Some(&i) => {
                let e = &mut d.scratch[i as usize].1;
                *e = (*e).max(bytes);
                i
            }
            None => {
                let i = d.scratch.len() as u32;
                d.scratch.push((name, bytes));
                self.0.scratch.insert(name, i);
                i
            }
        };
        B(BufRef {
            id: BufId::Scratch(i),
            off: 0,
            len: bytes,
        })
    }
    /// BAT-07. The scratch buffer `name` declared so far (its whole size), `None` before a kernel
    /// declared it.
    pub fn scratch_ref(&self, name: &str) -> Option<BufRef> {
        let &i = self.0.scratch.get(name)?;
        let &(_, bytes) = self.0.decls.scratch.get(i as usize)?;
        Some(BufRef {
            id: BufId::Scratch(i),
            off: 0,
            len: bytes,
        })
    }
    /// Part `part` of state `st`: `per_token` bytes per context token + `fixed`.
    pub fn state(&mut self, st: u32, part: u8, per_token: u64, fixed: u64) -> B {
        let d = &mut self.0.decls;
        match d.state.iter_mut().find(|e| (e.0, e.1) == (st, part)) {
            Some(e) => {
                e.2 = e.2.max(per_token);
                e.3 = e.3.max(fixed);
            }
            None => d.state.push((st, part, per_token, fixed)),
        }
        B(BufRef {
            id: BufId::State(st, part),
            off: 0,
            len: per_token
                .saturating_mul(self.0.max_ctx as u64)
                .saturating_add(fixed),
        })
    }
    /// What the fixed tail of part `part` of state `st` holds: how a snapshot of the sequence
    /// treats it. A part whose kernel says nothing is a state ([`Tail::State`]).
    pub fn tail(&mut self, st: u32, part: u8, tail: Tail) {
        let tails = &mut self.0.tails;
        match tails.iter_mut().find(|e| (e.0, e.1) == (st, part)) {
            Some(e) => e.2 = tail,
            None => tails.push((st, part, tail)),
        }
    }
    /// The tails declared so far: `(state, part, tail)`.
    pub fn tails(&self) -> &[(u32, u8, Tail)] {
        &self.0.tails
    }
    /// The io buffers as the old engines allocate them (`ds:metal/mod.rs` `Act`): an `i32` token
    /// per row, two uniforms per pipelined step; drafts, kept flags and chosen ids for the rows of the
    /// widest decode call.
    pub fn io(&self, io: Io) -> B {
        let len = match io {
            Io::Tokens => self.0.max_t as u64 * 4,
            Io::Uniforms => 2 * UNI_MAX * 4,
            Io::Drafts | Io::Kept | Io::Chosen => super::opts::CALL_ROWS as u64 * 4,
        };
        B(BufRef {
            id: BufId::Io(io),
            off: 0,
            len,
        })
    }
    pub fn attr(&self, n: NodeId, name: &str) -> Option<&AttrVal> {
        self.0.g.nodes.get(n as usize)?.attrs.get(name)
    }
    pub fn hp(&self, name: &str) -> Option<&Val> {
        self.0.r.hparams.get(name)
    }
    /// The library formats of `flavor` (a kernel adds the ones it needs).
    pub fn fmts(&mut self, flavor: &'static str) -> &mut LibFmts {
        self.0.fmts.entry(flavor).or_default()
    }
    /// Has kernel `entry` built while loading: for one the server's warm-up does not reach.
    pub fn kernel(&mut self, entry: &'static str) {
        self.0.kernels.insert(entry);
    }
    pub fn max_t(&self) -> usize {
        self.0.max_t
    }
    pub fn max_ctx(&self) -> usize {
        self.0.max_ctx
    }
    /// Metal 4 tensor ops (`Ctx::tops`; false header-only until [`PlanLoad::set_tops`]).
    pub fn tops(&self) -> bool {
        self.0.target.tops
    }
    /// Task FIX-plan-tops (S). Plan for Metal 4 tensor ops (`on`) or for the Metal 3 path.
    /// Call before the kernels' `prepare` (the plans are built after it); `header` is
    /// header-only and keeps `tops: false`.
    pub fn set_tops(&mut self, on: bool) {
        self.0.target.tops = on;
    }
    /// [`PlanLoad::set_undo_rows`]; at least 1, the default: a sequence with a recurrent state
    /// never goes back into its last call.
    pub fn undo_rows(&self) -> usize {
        self.0.target.undo_rows.max(1)
    }
    /// Recurrent kernels keep the states behind the rows of a call of at most `rows` rows of a
    /// sequence, so that it can go back to each of them (0 and 1: no call). Every slot holds the
    /// memory for them. Call before the kernels' `prepare`.
    pub fn set_undo_rows(&mut self, rows: usize) {
        self.0.target.undo_rows = rows.min(super::device::GEMV_T);
    }
    /// Whether the model runs without an MTP head: its trunk keeps no rows for one.
    pub fn headless(&self) -> bool {
        self.0.headless
    }
    /// Plan the trunk without (`on`) or with an MTP head. Call before the kernels' `prepare`.
    pub fn set_headless(&mut self, on: bool) {
        self.0.headless = on;
    }
    /// Rows of a decode call at most, over all its sequences (one sequence:
    /// [`super::device::GEMV_T`]).
    pub fn call_rows(&self) -> usize {
        self.0.target.call_rows
    }
    /// Size the scratch of decode calls for `rows` rows, from [`super::device::GEMV_T`] to the rows
    /// the buffers hold. Call before the kernels' `prepare`.
    pub fn set_call_rows(&mut self, rows: usize) {
        self.0.target.call_rows = rows.min(self.0.max_t).max(super::device::GEMV_T);
    }
    /// What the plans are built for.
    pub(crate) fn target(&self) -> Target {
        self.0.target
    }
    /// Plan for what another part of the model is planned for. Call before the kernels' `prepare`.
    pub(crate) fn set_target(&mut self, target: Target) {
        self.0.target = target;
    }
}
