// SPDX-License-Identifier: Apache-2.0

//! Task M4-E05 (S, design closed 12-11 by m4a): one call of a Cube plan.
//!
//! Recipe (all in this file; ~250 lines). `run` builds a `CubeEnc` and loops
//! `for (i, (s, p)) in plan.steps.iter().zip(&plan.preps).enumerate()`: set `enc.cur = i`, then
//! `s.kernel.emit(&s.m, p, &mut enc)?`; after the loop return the first kept error, then publish
//! the logits (below). Do NOT call `super::emit` (it has no step index).
//!
//! 1. The eager bridge (islands, M4-E06, run Burn kernels on the SAME per-call state the eager
//!    path uses, so an islands-only plan is the eager path, bit for bit). At the start:
//!    `let l = run.ld.eager.as_deref()` (`None` → `Error::Unsupported("cube plan without the
//!    eager loader")`); `let mut e = crate::eager::cx::Eager::new(l.ops, l.kctx, l.device.clone(),
//!    g.vals.len())` exactly as `model.rs` `run_in` (810d2b01 lines 464–471): `e.vals[0] =
//!    Some(Dyn::Ids(tokens))` with `tokens` = `run.vals[0]` read back to the host
//!    (`client.read_one(t.handle)`, i32 → `TokenId`); `e.out_rows` = the rows the call wants,
//!    exactly as the eager path sets them (manager decision 12-11: never all rows, so plan_diff
//!    compares like with like; `cube_logits` slices the last of the returned rows); `out_adapters`, `adapters` empty; `kv_cells = 0`; `tapping = false`; `chain = None`.
//!    `g` = `run.g` (the graph the plan was tiled from).
//! 2. `impl Encoder for CubeEnc` (template: `dry.rs` `DryEnc`, same `pso` table, `err` kept,
//!    `regs` map): `step` = `StepCx { class: plan.class, nt, p0: seqs[0].pos0, max_t: nt,
//!    max_ctx: 256-or-cache-cap, .. }` as `dry.rs`; `pso` / `pso_src` as `DryEnc::pso_id`
//!    (`pso_src` → `Unsupported`, seam table); `write` → bind `to` (3) and upload `bytes`
//!    (`client.write` of that handle range); `commit`, `barrier`, `wait`, `signal` no-ops;
//!    `host` → `Unsupported` (no Cube rule has a host job); `tap` → `Unsupported` unless
//!    `run.tap.is_none()` (M4-N01 owns taps; return `Ok(())` when no tap is attached); `seqs` =
//!    `run.seqs`; `focus` = the trait default.
//!    `launch(l)`: `l.grid` has a 0 → return (as `DryEnc`); params → `u32` (else keep
//!    `Error::Format`); `l.name == island::ISLAND` → `island::run_step(steps[cur], preps[cur],
//!    &mut bridge)` (4) and return; else `bufs = l.bufs.iter().map(bind)`, `LaunchRegistry::get
//!    (&l.name)` (None → keep `Unsupported`) `.launch(&LaunchCx { client, device, caps }, &a,
//!    &bufs)`; then publish every written `Val` ref (bit `i` of `l.writes`) into `e.vals` (3).
//!    `KONYOK_LAUNCH_CHECK=1` (read once per `run`): around the launch `ltrace::begin()` / `end()`;
//!    the records must equal `[Rec { w: l.name, a, d: describe(a, caps) }]`, else keep
//!    `Error::Internal("launch check {name}: ..")` with both sides (process-global recorder:
//!    the check is for single-threaded runs; document it).
//! 3. `bind(b: BufRef) -> Result<CubeTensor>`:
//!    - `Val(v, p)`: slot = `plan.arena.slot[v][p]`; `!= u32::MAX` → `run.arena.view(slot,
//!      shape, dt)` with `shape` = the graph type of `v` at `T = nt` (rows × the trailing dims of
//!      `g.vals[v]`; part 1 of `sel` / `idx` as `konyok_plan::arena` sizes it) and `dt` F32 (Form F16 /
//!      Q8 views: M4-C4's `accepts`; F32 only until the first rule needs it); no slot → the value's
//!      tensor in `e.vals[v]` (`Dyn::A2` / `A3` → `into_primitive` → `CubeTensor`), else in
//!      `run.vals[v]`; neither → `Error::Internal("value {v} read before it is written")`.
//!      Publishing a written value: `e.vals[v] = Some(Dyn::A2 | A3(Tensor::from_primitive(view)))`
//!      (rank of `g.vals[v]`) so a later island reads it.
//!    - `W(w)` → `run.ld.get(BufId::W(w))?.clone()`; `Scratch(i)` → one tensor of
//!      `plan.decl.scratch[i].1` bytes per call, allocated on first use (cache by `i`); `Io(_)` →
//!      `Unsupported`.
//!    - `State(s, part)` → `state_buf` (M4-E05s below, a separate row).
//!    - `off` / `len` not the whole buffer → a 1-D view `[len / 4]` at byte offset `off`
//!      (`handle.clone().offset_start(off)`); refuse (`InvalidInput`) a range past the buffer.
//! 4. Islands: `island::run_step(step, prep, &mut RunCx { g: run.g, seqs: run.seqs, caches:
//!    run.caches, tap: None, x: &mut e })` (M4-E06) runs the island's Burn kernel on `e`.
//!    `kv_append` islands append to the caches themselves (`KvLayer::append`); `run` does not
//!    `advance` (the caller does, as `cube_logits`).
//! 5. Publishing: after the loop, `run.vals[v] = Some(Val { t, form: F32 })` for `g.logits` (from
//!    `e.vals` or the arena view), and for every value a rule wrote.
//!
//! - Rows: a value's rows are the call's `nt`, except downstream of a `select_rows` node, which
//!   keeps `Eager::out_rows` (one per sequence; every row on a `chain` call, as a verify wants).
//!   An arena view or a per-call output of a rule has that many rows.
//! - A rule output with no arena slot (a rule whose `Prep` is a `RulePrep`, not a `Decls`, hints
//!   nothing) gets one device buffer for this call, so a rule never fails for lack of a hint.
//! - A value is read where it was written: a rule's buffer (arena view or per-call), else the
//!   island's tensor in `e.vals` (made contiguous), else the caller's `run.vals`.
//! - `KONYOK_LAUNCH_CHECK=1`: the recorder is process-global, so the check is for single-threaded
//!   runs (one Cube call at a time). On a runtime that files name-only dispatches (cube-cpu, the
//!   M4-C3e CUDA observer) only the dispatch names are compared, as `region::check_launcher` does.
//! - States (E05s): a KV layer is `reserve`d at its first bind with a write bit and
//!   `commit_replayed` after the call; a recurrent state bound with a write bit is `set` back
//!   after the call. Taps stay M4-N01 (`tap` with a tap attached is `Unsupported`).

use super::{CubeRun, Form, Val, island};
use crate::eager::cx::Eager;
use crate::eager::vals::{Dyn, Sel};
use burn::tensor::{Int, Tensor, TensorData};
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::burn_cubecl::{CubeBackend, CubeDevice};
use konyok_backend::ltrace::{self, Rec};
use konyok_core::{Error, Result};
use konyok_graph::SequenceCache;
use konyok_ir::kernel::{
    BufId, BufRef, Encoder, HostJob, Launch, PsoId, RowChains, RunCx, StepCx, per_seq,
};
use konyok_ir::ty::{Dim, Graph, SeqRows, VKind, ValId};
use konyok_kernel::launch::{LaunchCx, LaunchRegistry};
use konyok_mdf::resolved::StateTy;
use konyok_plan::plan::Plan;
use std::collections::{BTreeMap, HashMap};

/// A Burn tensor (any kind) as a contiguous `CubeTensor` (a copy only when it is not contiguous).
macro_rules! cube {
    ($t:expr, $what:expr) => {
        $t.try_into_primitive::<CubeBackend>()
            .map_err(|e| Error::Internal(format!("{}: not a CubeCL tensor ({e:?})", $what)))
            .map(konyok_backend::burn_cubecl::kernel::into_contiguous)
    };
}

/// `ids` on the device as `i32[shape]`.
fn upload_ids(ids: &[u32], shape: &[usize], device: &burn::tensor::Device) -> Result<CubeTensor> {
    let v: Vec<i32> = ids
        .iter()
        .map(|&i| i32::try_from(i).map_err(|_| Error::InvalidInput(format!("id {i} past i32"))))
        .collect::<Result<_>>()?;
    match shape {
        [n] => cube!(
            Tensor::<1, Int>::from_data(TensorData::new(v, [*n]), device),
            "ids"
        ),
        [r, k] => cube!(
            Tensor::<2, Int>::from_data(TensorData::new(v, [*r, *k]), device),
            "ids"
        ),
        _ => Err(Error::Internal(format!("ids of shape {shape:?}"))),
    }
}

/// The burn dtype of a value part (the arena views are F32 for activations, I32 for ids).
fn part_dtype(kind: VKind, part: u8) -> konyok_core::DType {
    match (kind, part) {
        (VKind::Act | VKind::Pix, _) | (VKind::Sel, 1) => konyok_core::DType::F32,
        _ => konyok_core::DType::I32,
    }
}

/// Per value: its rows this call (`nt`, or the wanted rows downstream of `select_rows`).
fn value_rows(g: &Graph, nt: usize, out: usize) -> Vec<usize> {
    let mut r = vec![nt; g.vals.len()];
    for v in 0..g.vals.len() {
        let Some(n) = g.vals[v].src.and_then(|n| g.nodes.get(n as usize)) else {
            continue;
        };
        r[v] = if n.op == "select_rows" {
            out
        } else {
            n.ins
                .iter()
                .map(|&i| i as usize)
                .find(|&i| i < v && g.vals[i].ty.dims.first() == Some(&Dim::T))
                .map_or(nt, |i| r[i])
        };
    }
    r
}

/// The per-call state buffers (M4-E05s).
#[derive(Default)]
struct States {
    /// KV layers reserved this call: `(slot, layer)` → rows (committed after the call).
    kv: BTreeMap<(usize, usize), usize>,
    /// Block tables uploaded this call.
    tables: HashMap<(usize, usize), CubeTensor>,
    /// Recurrent states bound this call: conv window, SSM state, written.
    rec: BTreeMap<(usize, usize), (CubeTensor, CubeTensor, bool)>,
}

/// The executing [`Encoder`] of [`run`] (template: `dry.rs` `DryEnc`).
struct CubeEnc<'p, 'r, 'a, 'c> {
    plan: &'p Plan,
    run: &'r mut CubeRun<'a, 'c>,
    /// The islands' state (one per call, set up as `model.rs` `run_in`).
    e: Eager,
    dev: CubeDevice,
    /// The step of the whole call, and the one reported (the focused sequence's).
    whole: StepCx,
    step: StepCx,
    focus: Option<usize>,
    /// The plan step being emitted.
    cur: usize,
    psos: Vec<String>,
    regs: HashMap<&'static str, [u64; 6]>,
    err: Option<Error>,
    /// Per value: its rows this call.
    rows: Vec<usize>,
    scratch: HashMap<u32, CubeTensor>,
    /// The buffer of every value part a rule wrote (the whole value, unfocused).
    wrote: BTreeMap<(ValId, u8), CubeTensor>,
    st: States,
    check: bool,
}

impl CubeEnc<'_, '_, '_, '_> {
    fn keep(&mut self, e: Error) {
        self.err.get_or_insert(e);
    }

    /// The index of `entry` in the `pso` table; an id no launcher owns is `Unsupported`.
    fn pso_id(&mut self, entry: &str) -> Result<PsoId> {
        if let Some(i) = self.psos.iter().position(|e| e == entry) {
            return Ok(i as PsoId);
        }
        if entry != island::ISLAND && LaunchRegistry::get(entry).is_none() {
            return Err(Error::Unsupported(format!("no launcher {entry:?}")));
        }
        self.psos.push(entry.to_owned());
        Ok((self.psos.len() - 1) as PsoId)
    }

    /// Shape and dtype of value part `(v, p)` this call.
    fn shape(&self, v: ValId, p: u8) -> Result<(Vec<usize>, konyok_core::DType)> {
        let val = self
            .run
            .g
            .vals
            .get(v as usize)
            .ok_or_else(|| Error::Internal(format!("no value {v}")))?;
        let rows = self.rows[v as usize];
        let mut dims: Vec<usize> = val
            .ty
            .dims
            .iter()
            .map(|d| match d {
                Dim::T => rows,
                Dim::C(c) => *c as usize,
            })
            .collect();
        if val.ty.kind == VKind::Idx && p == 1 {
            dims.truncate(1);
        }
        Ok((dims, part_dtype(val.ty.kind, p)))
    }

    /// A fresh device buffer of `shape` / `dt` for this call.
    fn alloc(&self, shape: &[usize], dt: konyok_core::DType) -> Result<CubeTensor> {
        let size = dt
            .element_size()
            .ok_or_else(|| Error::Internal(format!("no element size for {dt:?}")))?;
        let bytes = shape.iter().product::<usize>() * size;
        let bdt = match dt {
            konyok_core::DType::F32 => burn::tensor::DType::F32,
            konyok_core::DType::I32 => burn::tensor::DType::I32,
            o => return Err(Error::Internal(format!("cube run: buffer of {o:?}"))),
        };
        Ok(CubeTensor::new_contiguous(
            self.run.ld.client.clone(),
            self.dev.clone(),
            shape.into(),
            self.run.ld.client.empty(bytes.max(4)),
            bdt,
        ))
    }

    /// The whole buffer of value part `(v, p)`; `write`: the launch writes it.
    fn val(&mut self, v: ValId, p: u8, write: bool) -> Result<CubeTensor> {
        if let Some(t) = self.wrote.get(&(v, p)) {
            return Ok(t.clone());
        }
        let slot = self
            .plan
            .arena
            .slot
            .get(v as usize)
            .map_or(u32::MAX, |s| s[usize::from(p.min(1))]);
        if write {
            let (shape, dt) = self.shape(v, p)?;
            let t = if slot != u32::MAX {
                self.run.arena.view(slot, &shape, dt)?
            } else {
                self.alloc(&shape, dt)?
            };
            self.wrote.insert((v, p), t.clone());
            return Ok(t);
        }
        match self.e.vals.get(v as usize).and_then(Option::as_ref) {
            Some(Dyn::A2(t)) if p == 0 => return cube!(t.clone(), "value"),
            Some(Dyn::A3(t)) if p == 0 => return cube!(t.clone(), "value"),
            Some(Dyn::Sel(s)) if p == 1 => return cube!(s.w.clone(), "sel weights"),
            Some(Dyn::Sel(s)) if p == 0 => {
                let k = s.k.max(1);
                return upload_ids(&s.ids, &[s.ids.len() / k, k], &self.e.device);
            }
            Some(Dyn::Ids(ids))
                if p == 0 && self.run.vals.get(v as usize).is_none_or(Option::is_none) =>
            {
                return upload_ids(ids, &[ids.len()], &self.e.device);
            }
            _ => {}
        }
        if p == 0
            && let Some(Some(x)) = self.run.vals.get(v as usize)
        {
            return Ok(x.t.clone());
        }
        Err(Error::Internal(format!(
            "value {v} read before it is written"
        )))
    }

    /// The rows of sequence `f` of value `v`'s buffer `t` (`Encoder::focus`).
    fn seq_rows(&self, t: CubeTensor, v: ValId, f: usize) -> Result<CubeTensor> {
        let s = &self.run.seqs[f];
        let (start, n) = if self.rows[v as usize] == self.whole.nt {
            (s.rows.start, s.rows.len())
        } else if self.rows[v as usize] == self.run.seqs.len() {
            (f, 1)
        } else {
            return Err(Error::Unsupported(format!(
                "focus: value {v} has {} rows",
                self.rows[v as usize]
            )));
        };
        let dims: Vec<usize> = t.meta.shape().iter().copied().collect();
        let total = dims.first().copied().unwrap_or(1).max(1);
        let row_bytes = t.meta.shape().num_elements() / total * t.dtype.size();
        let mut shape = dims;
        if let Some(r) = shape.first_mut() {
            *r = n;
        }
        Ok(CubeTensor::new_contiguous(
            t.client.clone(),
            t.device.clone(),
            shape.as_slice().into(),
            t.handle.clone().offset_start((start * row_bytes) as u64),
            t.dtype,
        ))
    }

    /// `b` bound: the buffer, then the focused rows, then the byte range.
    fn bind(&mut self, b: BufRef, write: bool) -> Result<CubeTensor> {
        let t = match b.id {
            BufId::Val(v, p) => {
                let t = self.val(v, p, write)?;
                match self.focus {
                    Some(f) => self.seq_rows(t, v, f)?,
                    None => t,
                }
            }
            BufId::W(w) => self.run.ld.get(BufId::W(w))?.clone(),
            BufId::Scratch(i) => self.scratch_buf(i)?,
            BufId::State(s, part) => {
                let seq = self.seq()?;
                self.state_buf(s, part, write, seq)?
            }
            BufId::Io(io) => {
                return Err(Error::Unsupported(format!("cube run: io buffer {io:?}")));
            }
        };
        if b.off == 0 && b.len == 0 {
            return Ok(t);
        }
        let total = (t.meta.shape().num_elements() * t.dtype.size()) as u64;
        let len = if b.len == 0 {
            total.saturating_sub(b.off)
        } else {
            b.len
        };
        if b.off.checked_add(len).is_none_or(|e| e > total) {
            return Err(Error::InvalidInput(format!(
                "cube run: range {}+{len} past a buffer of {total} bytes",
                b.off
            )));
        }
        let elems = len as usize / t.dtype.size();
        Ok(CubeTensor::new_contiguous(
            t.client.clone(),
            t.device.clone(),
            [elems].as_slice().into(),
            t.handle.clone().offset_start(b.off),
            t.dtype,
        ))
    }

    /// Scratch buffer `i` (`plan.decl.scratch[i]` bytes), one per call.
    fn scratch_buf(&mut self, i: u32) -> Result<CubeTensor> {
        if let Some(t) = self.scratch.get(&i) {
            return Ok(t.clone());
        }
        let bytes = self
            .plan
            .decl
            .scratch
            .get(i as usize)
            .ok_or_else(|| Error::Internal(format!("cube run: no scratch {i}")))?
            .1;
        let t = self.alloc(&[(bytes as usize).div_ceil(4)], konyok_core::DType::F32)?;
        self.scratch.insert(i, t.clone());
        Ok(t)
    }

    /// The sequence the launches cover: its cache slot and rows. Unfocused, a call of several
    /// sequences has no such sequence (a state belongs to one).
    fn seq(&self) -> Result<(usize, usize)> {
        if self.focus.is_none() && self.run.seqs.len() > 1 {
            return Err(Error::Unsupported(format!(
                "cube run: step {} binds a state outside a focused sequence ({} sequences)",
                self.cur,
                self.run.seqs.len()
            )));
        }
        let i = self.focus.unwrap_or(0);
        Ok(self
            .run
            .seqs
            .get(i)
            .map_or((0, self.whole.nt), |s| (s.slot, s.rows.len())))
    }
}

impl CubeEnc<'_, '_, '_, '_> {
    /// Task M4-E05s (S, after M4-C4 names the state refs its attention / GDN rules emit; decided
    /// 12-11 by m4a, provisional until C4 confirms): the device tensor of `BufId::State(s, part)` for
    /// the sequence whose rows the launch covers (`Encoder::focus`; one sequence: `caches[0]`),
    /// given as its cache slot and rows (`seq`).
    /// `layer` = `g.states[s].layer` (`eager/cx.rs::cache_slot`). A KV state
    /// (`caches[slot].kv(layer)?.pages()`, `None` → `Unsupported`): part 0 = `k_pool`, 1 = `v_pool`,
    /// 2 = the block table (`device_table`, else `block_table` uploaded as i32 once per call). A
    /// recurrent state (`caches[slot].state(layer)?`): part 0 = the conv window, 1 = the SSM state,
    /// from `get()` (`None` → zeros of the shapes `Decls::state` sizes) and handed back with
    /// `set(conv, ssm)` after the call (the rules write them in place). Before the first launch that
    /// binds a KV state: `reserve(nt)` on that layer; after the call `commit_replayed(nt)` on it
    /// (rows written by a rule, not by a `kv_append` island, which appends itself). Burn tensors →
    /// `CubeTensor` with `into_primitive` (pools are contiguous, `PagedView` contract).
    ///
    fn state_buf(
        &mut self,
        s: u32,
        part: u8,
        write: bool,
        (slot, n): (usize, usize),
    ) -> Result<CubeTensor> {
        let g = self.run.g;
        let st = g
            .states
            .get(s as usize)
            .ok_or_else(|| Error::Internal(format!("cube run: no state {s}")))?;
        let layer = st
            .layer
            .map(|l| l as usize)
            .ok_or_else(|| Error::Unsupported(format!("state {:?} outside the layers", st.id)))?;
        let device = self.e.device.clone();
        let cache = self
            .run
            .caches
            .get_mut(slot)
            .ok_or_else(|| Error::Internal(format!("cube run: no cache for slot {slot}")))?;
        match &st.ty {
            StateTy::Kv { .. } => {
                let kv = cache.kv(layer)?;
                if write && !self.st.kv.contains_key(&(slot, layer)) {
                    if !kv.reserve(n)? {
                        return Err(Error::Unsupported(format!(
                            "cube run: KV layer {layer} cannot reserve rows"
                        )));
                    }
                    self.st.kv.insert((slot, layer), n);
                }
                let pv = kv.pages().ok_or_else(|| {
                    Error::Unsupported(format!("cube run: KV layer {layer} is not paged"))
                })?;
                let pool = |t: Tensor<4>| -> Result<CubeTensor> {
                    let t = t
                        .try_into_primitive::<CubeBackend>()
                        .map_err(|e| Error::Internal(format!("kv pool: not CubeCL ({e:?})")))?;
                    if !t.is_contiguous() {
                        return Err(Error::InvalidInput("kv pool is not contiguous".into()));
                    }
                    Ok(t)
                };
                match part {
                    0 => pool(pv.k_pool),
                    1 => pool(pv.v_pool),
                    2 => {
                        if let Some(t) = self.st.tables.get(&(slot, layer)) {
                            return Ok(t.clone());
                        }
                        let t = match pv.device_table {
                            Some(t) => cube!(t, "block table")?,
                            None => upload_ids(&pv.block_table, &[pv.block_table.len()], &device)?,
                        };
                        self.st.tables.insert((slot, layer), t.clone());
                        Ok(t)
                    }
                    p => Err(Error::InvalidInput(format!("KV state {s}: no part {p}"))),
                }
            }
            StateTy::Recurrent { window, cells } => {
                if let Some(r) = self.st.rec.get_mut(&(slot, layer)) {
                    r.2 |= write;
                    return match part {
                        0 => Ok(r.0.clone()),
                        1 => Ok(r.1.clone()),
                        p => Err(Error::InvalidInput(format!(
                            "recurrent state {s}: no part {p}"
                        ))),
                    };
                }
                let (conv, ssm) = match cache.state(layer)?.get()? {
                    Some((c, h)) => (cube!(c, "conv window")?, cube!(h, "ssm state")?),
                    None => {
                        let fixed = |p: u8| {
                            self.plan
                                .decl
                                .state
                                .iter()
                                .find(|d| d.0 == s && d.1 == p)
                                .map(|d| (d.3 / 4) as usize)
                        };
                        let (w, c) = (*window as usize, *cells as usize);
                        let conv = match fixed(0) {
                            Some(e) if w > 0 && e % w == 0 => [w, e / w],
                            Some(e) => [1, e],
                            None => [w, c.max(1)],
                        };
                        let ssm = [1, 1, fixed(1).unwrap_or(c)];
                        (
                            cube!(Tensor::<2>::zeros(conv, &device), "conv window")?,
                            cube!(Tensor::<3>::zeros(ssm, &device), "ssm state")?,
                        )
                    }
                };
                let t = match part {
                    0 => conv.clone(),
                    1 => ssm.clone(),
                    p => {
                        return Err(Error::InvalidInput(format!(
                            "recurrent state {s}: no part {p}"
                        )));
                    }
                };
                self.st.rec.insert((slot, layer), (conv, ssm, write));
                Ok(t)
            }
            StateTy::Rows { .. } => Err(Error::Unsupported(format!(
                "cube run: row state {:?}",
                st.id
            ))),
        }
    }

    fn finish_states(&mut self) -> Result<()> {
        let st = std::mem::take(&mut self.st);
        for ((slot, layer), n) in st.kv {
            self.run.caches[slot].kv(layer)?.commit_replayed(n)?;
        }
        for ((slot, layer), (conv, ssm, written)) in st.rec {
            if written {
                self.run.caches[slot].state(layer)?.set(
                    Tensor::<2>::from_primitive::<CubeBackend>(conv),
                    Tensor::<3>::from_primitive::<CubeBackend>(ssm),
                )?;
            }
        }
        Ok(())
    }

    /// The expert picks a rule wrote, for the island of step `cur` that reads them: the eager form
    /// keeps the ids on the host, so they are read back here and only for such an island.
    fn publish_picks(&mut self) -> Result<()> {
        let g = self.run.g;
        for &(_, v) in &self.plan.steps[self.cur].m.vals {
            let val = &g.vals[v as usize];
            if val.ty.kind != VKind::Sel || self.e.vals[v as usize].is_some() {
                continue;
            }
            let (Some(ids), Some(w)) = (self.wrote.get(&(v, 0)), self.wrote.get(&(v, 1))) else {
                continue;
            };
            let Some(Dim::C(k)) = val.ty.dims.last() else {
                return Err(Error::Internal(format!("picks {v} are not [T, K]")));
            };
            let raw = ids
                .client
                .read_one(ids.handle.clone())
                .map_err(|e| Error::Backend(format!("picks {v}: {e:?}")))?;
            let n = ids.meta.shape().num_elements();
            self.e.vals[v as usize] = Some(Dyn::Sel(Sel {
                k: *k as usize,
                ids: raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(n)
                    .map(|b| u32::from_le_bytes(*b))
                    .collect(),
                w: Tensor::<2>::from_primitive::<CubeBackend>(w.clone()),
            }));
        }
        Ok(())
    }

    /// Runs the island of step `cur` on the call's eager state. The eager kernels take the cache
    /// of `seqs[i]` at `caches[i]`, so a call whose slots are not in sequence order hands them the
    /// caches in sequence order, each sequence's slot renumbered to its index.
    fn run_island(&mut self) -> Result<()> {
        self.publish_picks()?;
        let (s, p) = (&self.plan.steps[self.cur], &self.plan.preps[self.cur]);
        let (g, seqs) = (self.run.g, self.run.seqs);
        let ran = if seqs
            .iter()
            .enumerate()
            .all(|(index, seq)| seq.slot == index)
        {
            let mut context = RunCx {
                g,
                seqs,
                caches: &mut *self.run.caches,
                tap: None,
                x: &mut self.e,
            };
            island::run_step(s.kernel, &s.m, p, &mut context)?
        } else {
            let ordered: Vec<SeqRows> = seqs
                .iter()
                .enumerate()
                .map(|(index, seq)| SeqRows {
                    slot: index,
                    ..seq.clone()
                })
                .collect();
            let mut by_slot: Vec<Option<&mut dyn SequenceCache>> = self
                .run
                .caches
                .iter_mut()
                .map(|cache| Some(&mut **cache as &mut dyn SequenceCache))
                .collect();
            let mut caches = Vec::with_capacity(seqs.len());
            for seq in seqs {
                let cache = by_slot
                    .get_mut(seq.slot)
                    .and_then(Option::take)
                    .ok_or_else(|| {
                        Error::InvalidInput(format!("cube run: no cache for slot {}", seq.slot))
                    })?;
                caches.push(cache);
            }
            let mut context = RunCx {
                g,
                seqs: &ordered,
                caches: &mut caches,
                tap: None,
                x: &mut self.e,
            };
            island::run_step(s.kernel, &s.m, p, &mut context)?
        };
        if ran {
            Ok(())
        } else {
            Err(Error::Internal(format!(
                "step {}: {} launches {} but is not an island",
                self.cur,
                s.kernel.id(),
                island::ISLAND
            )))
        }
    }

    /// One launch of a Cube rule: bind, launch (checked under `KONYOK_LAUNCH_CHECK`), publish.
    fn rule(&mut self, l: &Launch, a: &[u32]) -> Result<()> {
        let launcher = LaunchRegistry::get(&l.name)
            .ok_or_else(|| Error::Unsupported(format!("no launcher {:?}", l.name)))?;
        let w = |i: usize| i < 32 && (l.writes >> i) & 1 == 1;
        let mut bufs = Vec::with_capacity(l.bufs.len());
        for (i, b) in l.bufs.iter().enumerate() {
            bufs.push(self.bind(*b, w(i))?);
        }
        let cx = LaunchCx {
            client: &self.run.ld.client,
            device: &self.run.ld.device,
            caps: &self.run.ld.caps,
        };
        if self.check {
            ltrace::begin();
        }
        let r = launcher.launch(&cx, a, &bufs);
        if self.check {
            let got = ltrace::end();
            r?;
            let want = Rec {
                w: l.name.clone(),
                a: a.to_vec(),
                d: launcher.describe(a, &self.run.ld.caps).ok_or_else(|| {
                    Error::Unsupported(format!("launcher {:?} refuses args {a:?}", l.name))
                })?,
            };
            if !same_launch(&got, &want) {
                return Err(Error::Internal(format!(
                    "launch check {}: recorded {got:?}, described {want:?}",
                    l.name
                )));
            }
        } else {
            r?;
        }
        for (i, b) in l.bufs.iter().enumerate() {
            if let (true, BufId::Val(v, 0)) = (w(i), b.id) {
                let t = self.wrote[&(v, 0)].clone();
                let val = &self.run.g.vals[v as usize];
                if val.ty.kind != VKind::Act {
                    continue;
                }
                self.e.vals[v as usize] = match val.ty.dims.len() {
                    2 => Some(Dyn::A2(Tensor::<2>::from_primitive::<CubeBackend>(t))),
                    3 => Some(Dyn::A3(Tensor::<3>::from_primitive::<CubeBackend>(t))),
                    _ => continue,
                };
            }
        }
        Ok(())
    }
}

/// `got` (the recorder) is `[want]`; name-only dispatches (cube-cpu, the CUDA observer) compare by
/// count and name (`region::check_launcher`).
fn same_launch(got: &[Rec], want: &Rec) -> bool {
    let [g] = got else {
        return false;
    };
    if g.w != want.w || g.a != want.a {
        return false;
    }
    if !g.d.is_empty()
        && g.d
            .iter()
            .all(|d| d.grid == [0, 0, 0] && d.sizes.is_empty())
    {
        let short = |n: &str| n.rsplit("::").next().unwrap_or(n).to_string();
        let same = |rec: &str, desc: &str| {
            let d = short(desc);
            short(rec) == d || rec.split("::").any(|s| s == d)
        };
        return g.d.len() == want.d.len()
            && g.d.iter().zip(&want.d).all(|(x, y)| same(&x.name, &y.name));
    }
    g.d == want.d
}

impl Encoder for CubeEnc<'_, '_, '_, '_> {
    fn step(&self) -> &StepCx {
        &self.step
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        self.pso_id(entry)
    }
    fn pso_src(&mut self, entry: &str, _src: &str) -> Result<PsoId> {
        Err(Error::Unsupported(format!(
            "cube run: hand source {entry:?} (a Cube plan reaches hand MSL through a launcher)"
        )))
    }
    fn launch(&mut self, l: Launch) {
        if self.err.is_some() || l.grid.contains(&0) {
            return;
        }
        let mut a = Vec::with_capacity(l.params.len());
        for &p in &l.params {
            match u32::try_from(p) {
                Ok(v) => a.push(v),
                Err(_) => {
                    self.keep(Error::Format(format!(
                        "launcher {}: param {p} does not fit u32",
                        l.name
                    )));
                    return;
                }
            }
        }
        let r = if l.name == island::ISLAND {
            self.run_island()
        } else {
            self.rule(&l, &a)
        };
        if let Err(e) = r {
            self.keep(e);
        }
    }
    fn write(&mut self, to: BufRef, bytes: &[u8]) -> Result<()> {
        let t = self.bind(to, true)?;
        let have = t.meta.shape().num_elements() * t.dtype.size();
        if bytes.len() > have {
            return Err(Error::InvalidInput(format!(
                "cube run: write of {} bytes into {have}",
                bytes.len()
            )));
        }
        t.client.write(
            &t.handle,
            konyok_backend::cubecl::bytes::Bytes::from_bytes_vec(bytes.to_vec()),
        );
        Ok(())
    }
    fn commit(&mut self) {}
    fn barrier(&mut self) {}
    fn wait(&mut self, _ev: u8, _v: u64) {}
    fn signal(&mut self, _ev: u8, _v: u64) {}
    fn host(&mut self, _job: HostJob) -> Result<()> {
        Err(Error::Unsupported(
            "cube run: host jobs (no Cube rule has one)".into(),
        ))
    }
    fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
        self.regs.entry(key).or_insert([0; 6])
    }
    fn tap(
        &mut self,
        _base: &str,
        _layer: i32,
        _b: BufRef,
        _ne0: usize,
        _rows: usize,
    ) -> Result<()> {
        if self.run.tap.is_none() {
            Ok(())
        } else {
            Err(Error::Unsupported("cube run: taps (M4-N01)".into()))
        }
    }
    fn seqs(&self) -> &[konyok_ir::ty::SeqRows] {
        self.run.seqs
    }
    fn focus(&mut self, i: Option<usize>) -> Result<()> {
        match i {
            None => {
                self.focus = None;
                self.step = self.whole.clone();
            }
            Some(i) => {
                let s = self
                    .run
                    .seqs
                    .get(i)
                    .ok_or_else(|| Error::InvalidInput(format!("focus: no sequence {i}")))?;
                self.step = StepCx {
                    nt: s.rows.len(),
                    p0: s.pos0,
                    ..self.whole.clone()
                };
                self.focus = Some(i);
            }
        }
        Ok(())
    }
}

/// The `media` / `media_pos` inputs of a family that has them, as `model.rs` `bind_media` binds
/// them for a text-only call: no rows. (A `CubeRun` carries no media; an image call stays on the
/// eager path until a Cube plan takes media.)
fn bind_media(e: &mut Eager, ld: &super::CubeLoader, g: &Graph) -> Result<()> {
    let inputs = ld.r.inputs();
    let id = |name: &str| {
        inputs
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, v)| v as usize)
    };
    let (Some(mv), Some(pv)) = (id("media"), id("media_pos")) else {
        return Ok(());
    };
    let width = match g.vals.get(mv).and_then(|v| v.ty.dims.last()) {
        Some(Dim::C(w)) => *w as usize,
        _ => return Err(Error::Format("graph: `media` has no fixed width".into())),
    };
    if mv >= e.vals.len() || pv >= e.vals.len() {
        return Err(Error::Internal(
            "graph: `media` / `media_pos` are not values".into(),
        ));
    }
    e.vals[mv] = Some(Dyn::A2(Tensor::from_data(
        TensorData::new(Vec::<f32>::new(), [0, width]),
        &e.device,
    )));
    e.vals[pv] = Some(Dyn::Ids(Vec::new()));
    Ok(())
}

/// Bricks whose kernels read the step position or a sequence's own state.
const SEQUENCE_OPS: &[&str] = &[
    "attend",
    "gdn",
    "index",
    "index_keys",
    "index_pool",
    "index_topk",
    "kv_append",
    "kv_compress",
    "ngram_gate_conv",
    "ngram_rows",
    "ngram_rows_ple",
    "short_conv",
];

/// Whether step kernel `k` over `m` runs once per sequence of a call ([`per_seq`]): a rule (not
/// an island, whose eager kernel walks the sequences itself) whose match holds a brick with
/// state, one of [`SEQUENCE_OPS`], or a `rope` without a position input. Row-parallel rules run
/// once over the rows of every sequence.
fn seq_dependent(g: &Graph, k: &dyn konyok_ir::Kernel, m: &konyok_ir::Match) -> bool {
    if k.id().starts_with("island.") {
        return false;
    }
    m.nodes.iter().any(|mn| {
        g.nodes.get(mn.id as usize).is_some_and(|node| {
            node.state.is_some()
                || SEQUENCE_OPS.contains(&node.op)
                || (node.op == "rope" && node.ins.len() < 2)
        })
    })
}

/// Runs one call of `plan`. The sequences of `cx.seqs` hold consecutive rows from row 0, each on
/// its own cache slot; the steps of sequence-dependent rules run once per sequence (focused),
/// the others once over every row.
pub fn run(plan: &Plan, cx: &mut CubeRun<'_, '_>) -> Result<()> {
    if plan.steps.len() != plan.preps.len() {
        return Err(Error::Internal("cube run: steps and preps differ".into()));
    }
    let ld: &super::CubeLoader = cx.ld;
    let l = ld
        .eager
        .as_deref()
        .ok_or_else(|| Error::Unsupported("cube plan without the eager loader".into()))?;
    let g = cx.g;
    let ids = cx
        .vals
        .first()
        .and_then(Option::as_ref)
        .ok_or_else(|| Error::InvalidInput("cube run: no input ids".into()))?;
    let raw = ids
        .t
        .client
        .read_one(ids.t.handle.clone())
        .map_err(|e| Error::Internal(format!("cube run: reading the ids: {e:?}")))?;
    let n_ids = ids.t.meta.shape().num_elements();
    let tokens: Vec<konyok_tokenizer::TokenId> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .take(n_ids)
        .map(|b| i32::from_le_bytes(*b) as u32)
        .collect();
    let nt = cx
        .seqs
        .iter()
        .map(|s| s.rows.end)
        .max()
        .unwrap_or(tokens.len());
    if tokens.len() != nt {
        return Err(Error::InvalidInput(format!(
            "cube run: {} ids for {nt} rows",
            tokens.len()
        )));
    }
    let mut next = 0;
    let mut slots = std::collections::BTreeSet::new();
    for s in cx.seqs {
        if s.rows.start != next || s.slot >= cx.caches.len() || !slots.insert(s.slot) {
            return Err(Error::InvalidInput(format!(
                "cube run: sequence {s:?} (rows from {next}, {} caches, one sequence per slot)",
                cx.caches.len()
            )));
        }
        next = s.rows.end;
    }
    let mut e = Eager::new(l.ops, l.kctx, l.device.clone(), g.vals.len());
    e.out_rows = if plan.class.chain {
        (0..nt).collect()
    } else {
        cx.seqs
            .iter()
            .filter(|s| !s.rows.is_empty())
            .map(|s| s.rows.end - 1)
            .collect()
    };
    e.vals[0] = Some(Dyn::Ids(tokens));
    bind_media(&mut e, ld, g)?;
    let dev = match l.device.as_dispatch() {
        burn::backend::DispatchDevice::Cube(d) => d.clone(),
        _ => return Err(Error::Unsupported("cube run: not a CubeCL device".into())),
    };
    let p0 = cx.seqs.first().map_or(0, |s| s.pos0);
    let end = cx
        .seqs
        .iter()
        .map(|s| s.pos0 + s.rows.len())
        .max()
        .unwrap_or(p0 + nt);
    let whole = StepCx {
        class: plan.class,
        nt,
        p0,
        max_t: nt,
        max_ctx: end.div_ceil(256).max(1) * 256,
        want: e.out_rows.iter().map(|&r| r as u32).collect(),
        sampling: RowChains::default(),
        drafts: false,
        fast: false,
        pipe: None,
        prefix: "",
    };
    let rows = value_rows(g, nt, e.out_rows.len());
    let mut enc = CubeEnc {
        plan,
        run: cx,
        e,
        dev,
        step: whole.clone(),
        whole,
        focus: None,
        cur: 0,
        psos: Vec::new(),
        regs: HashMap::new(),
        err: None,
        rows,
        scratch: HashMap::new(),
        wrote: BTreeMap::new(),
        st: States::default(),
        check: std::env::var("KONYOK_LAUNCH_CHECK").is_ok_and(|v| v == "1"),
    };
    for (i, (s, p)) in plan.steps.iter().zip(&plan.preps).enumerate() {
        enc.cur = i;
        if seq_dependent(g, s.kernel, &s.m) {
            per_seq(&mut enc, &mut |e| s.kernel.emit(&s.m, p, e))?;
        } else {
            s.kernel.emit(&s.m, p, &mut enc)?;
        }
        if let Some(e) = enc.err.take() {
            return Err(e);
        }
    }
    enc.finish_states()?;
    let CubeEnc { run, wrote, e, .. } = enc;
    let rule_logits = g.logits.is_some_and(|lv| wrote.contains_key(&(lv, 0)));
    for ((v, p), t) in wrote {
        if p == 0
            && let Some(slot) = run.vals.get_mut(v as usize)
        {
            *slot = Some(Val { t, form: Form::F32 });
        }
    }
    if let Some(lv) = g.logits
        && !rule_logits
    {
        let t = match e.vals.get(lv as usize).and_then(Option::as_ref) {
            Some(Dyn::A2(t)) => cube!(t.clone(), "logits")?,
            Some(Dyn::A3(t)) => cube!(t.clone(), "logits")?,
            _ => {
                return Err(Error::Internal(
                    "cube run: the logits were not written".into(),
                ));
            }
        };
        run.vals[lv as usize] = Some(Val { t, form: Form::F32 });
    }
    Ok(())
}
