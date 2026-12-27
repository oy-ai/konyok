// SPDX-License-Identifier: Apache-2.0

//! Task M4-E06 (S, design closed 12-11 by m4a): islands. A node no Cube rule covers runs its eager
//! Burn kernel (`k/<brick>.rs` `run`) inside the Cube call, on the call's eager state (M4-E05
//! keeps one `crate::eager::cx::Eager` per call, so island values never leave Burn unless a Cube
//! rule reads them). Its outputs are bound for this call (`Eager::vals`), never in the arena.
//!
//! Recipe (this file only, ~150 lines):
//! - `struct Island { inner: &'static dyn Kernel, id: &'static str, decl: &'static KernelDecl }`.
//!   `islands()` builds once (`static ISLANDS: OnceLock<Vec<Island>>`, then `&'static` refs into
//!   it) one `Island` per kernel `k` of `konyok_ir::KernelRegistry::all()` with `d = k.decl()`:
//!   `d.backend == Backend::Burn && !d.lifted && d.pat` is `Pat::Op { args, .. }` whose args are
//!   all non-`Op` (exactly `singles()` of `tests/island.rs`), in registry order. `id` =
//!   `Box::leak(format!("island.{}", k.id()))`; `decl` = `Box::leak(KernelDecl { pat: d.pat,
//!   backend: Backend::Cube, formats: d.formats, numerics: Numerics::Exact, rank: i32::MIN,
//!   lifted: false })`. `impl Plugin` (`id`) and `impl Kernel for Island`:
//!   - `decl` → `self.decl`; `lead` → `self.inner.lead(m)`;
//!   - `guard(m, cx)` → `self.inner.guard(m, &SelectCx { backend: Backend::Burn, ..*cx })`;
//!   - `prepare(m, ld)`: `ld.x` is the Cube planner's `CubeLoader` (`cube::plan`); downcast
//!     (`ld.x.downcast_mut::<super::CubeLoader>()`, else `Error::Internal`), take
//!     `eager.as_deref_mut()` (`None` → `Error::Unsupported("islands need the eager loader")`)
//!     and return `self.inner.prepare(m, &mut LoadCx { g: ld.g, x: eager })` unchanged (the
//!     `Prep` is the eager kernel's own);
//!   - `run` → `Err(Error::Internal("an island runs in a Cube plan only"))`;
//!   - `emit(m, _p, e)`: one `Launch { name: ISLAND.into(), pso: e.pso(ISLAND)?, bufs: the
//!     `BufRef`s of the matched node's inputs then outputs (`BufRef { id: BufId::Val(v, 0), off:
//!     0, len: 0 }`, len 0 = "the whole value"), writes: the output bits, params: empty,
//!     grid: [1, 1, 1], threads: 0 }` (`dry` records it with no dispatches; E05 recognises the
//!     name and calls [`run_step`] with the step it is emitting).
//! - [`run_step`]: `k.id().starts_with("island.")` else `Ok(false)`; find the `Island` by id in
//!   `ISLANDS`, `inner.run(m, p, cx)?`: `Ran::Done` → `Ok(true)`; `Ran::Declined` →
//!   `Err(Error::Internal("island {id}: the eager kernel declined"))` (the eager planner would
//!   re-tile; a Cube plan cannot).
//!

use crate::eager::cx::{Eager, node};
use crate::eager::vals::Dyn;
use konyok_core::{Error, GgmlType, Result, SharedBytes};
use konyok_ir::kernel::{
    Backend, BufId, BufRef, Encoder, KernelDecl, Launch, LoadCx, Numerics, Prep, Ran, RunCx,
    SelectCx,
};
use konyok_ir::ty::{HostState, HostVal, HostW, Node};
use konyok_ir::{BrickRegistry, Kernel, Match, NodeId, Pat};
use std::sync::{Mutex, OnceLock};

/// The launcher id of an island launch.
pub const ISLAND: &str = "burn.island";

/// The island id of the `ngram_rows` brick: host rows gathered from the mmap, 0 device bytes.
pub const NGRAM_ROWS: &str = "island.ngram_rows";

/// One island: an eager single-brick kernel seen as a Cube kernel (`Cube`, rank `i32::MIN`, so
/// every Cube rule outranks it). Its plan step runs `inner` on the call's eager state.
struct Island {
    inner: &'static dyn Kernel,
    id: &'static str,
    decl: &'static KernelDecl,
}

/// The islands of the process, built once (`islands()` hands out `&'static` refs into it).
static ISLANDS: OnceLock<Vec<Island>> = OnceLock::new();

/// `op(any, ..)` with every arg a non-`Op` pattern: a Burn kernel with no composite inside.
fn single(d: &KernelDecl) -> bool {
    d.backend == Backend::Burn
        && !d.lifted
        && matches!(d.pat, Pat::Op { args, .. } if args.iter().all(|a| !matches!(a, Pat::Op { .. })))
}

/// The islands, in `KernelRegistry::all()` order.
fn built() -> &'static [Island] {
    ISLANDS.get_or_init(|| {
        konyok_ir::KernelRegistry::all()
            .into_iter()
            .filter(|k| single(k.decl()))
            .map(|k| {
                let d = k.decl();
                Island {
                    inner: k,
                    id: Box::leak(format!("island.{}", k.id()).into_boxed_str()),
                    decl: Box::leak(Box::new(KernelDecl {
                        pat: d.pat,
                        backend: Backend::Cube,
                        formats: d.formats,
                        numerics: Numerics::Exact,
                        rank: i32::MIN,
                        lifted: false,
                    })),
                }
            })
            .collect()
    })
}

/// The island kernels (one per eager single-brick kernel).
pub fn islands() -> Vec<&'static dyn Kernel> {
    built().iter().map(|i| i as &dyn Kernel).collect()
}

impl konyok_core::Plugin for Island {
    fn id(&self) -> &'static str {
        self.id
    }
}

impl Kernel for Island {
    fn decl(&self) -> &'static KernelDecl {
        self.decl
    }

    fn guard(&self, m: &Match, cx: &SelectCx<'_>) -> bool {
        self.inner.guard(
            m,
            &SelectCx {
                backend: Backend::Burn,
                ..*cx
            },
        )
    }

    fn lead(&self, m: &Match) -> Option<NodeId> {
        self.inner.lead(m)
    }

    fn prepare(&self, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
        let g = ld.g;
        let cube = ld
            .x
            .downcast_mut::<super::CubeLoader>()
            .ok_or_else(|| Error::Internal("an island prepares through the Cube loader".into()))?;
        let eager = cube
            .eager
            .as_deref_mut()
            .ok_or_else(|| Error::Unsupported("islands need the eager loader".into()))?;
        self.inner.prepare(m, &mut LoadCx { g, x: eager })
    }

    fn run(&self, _m: &Match, _p: &Prep, _cx: &mut RunCx<'_, '_>) -> Result<Ran> {
        plan_only()
    }

    fn emit(&self, m: &Match, _p: &Prep, e: &mut dyn Encoder) -> Result<()> {
        emit_island(m, e)
    }
}

/// An island's `run` outside a Cube plan: islands run only through [`run_step`].
fn plan_only() -> Result<Ran> {
    Err(Error::Internal("an island runs in a Cube plan only".into()))
}

/// One island launch: the `burn.island` launcher over the matched node's input buffers; its
/// outputs stay in the call's `Eager::vals` (never in the arena), so no buffer is written.
fn emit_island(matched: &Match, enc: &mut dyn Encoder) -> Result<()> {
    let pipeline = enc.pso(ISLAND)?;
    let bufs = matched
        .vals
        .iter()
        .map(|&(_, val)| BufRef {
            id: BufId::Val(val, 0),
            off: 0,
            len: 0,
        })
        .collect();
    enc.launch(Launch {
        name: ISLAND.to_string(),
        pso: pipeline,
        bufs,
        writes: 0,
        params: Default::default(),
        grid: [1, 1, 1],
        threads: 0,
    });
    Ok(())
}

/// One weight of the `ngram_rows` island as host bytes: the source's file tensor, never uploaded.
struct HostTable {
    bytes: SharedBytes,
    ggml: GgmlType,
    shape: Vec<u64>,
}

impl HostTable {
    fn read(cube: &super::CubeLoader, weight: u32) -> Result<Option<Self>> {
        if !cube
            .r
            .weights
            .get(weight as usize)
            .is_some_and(|entry| entry.file.is_some())
        {
            return Ok(None);
        }
        let raw = cube.host_weight(weight)?;
        let ggml = raw
            .ggml_type
            .ok_or_else(|| Error::Internal(format!("ngram_rows: weight {weight} has no type")))?;
        Ok(Some(Self {
            bytes: raw.bytes,
            ggml,
            shape: raw.shape.iter().map(|&dim| dim as u64).collect(),
        }))
    }

    fn host(&self) -> HostW<'_> {
        HostW {
            shape: &self.shape,
            ggml: self.ggml,
            bytes: self.bytes.as_slice(),
        }
    }
}

/// The island's `Prep`: the table (and optional token map) as host bytes, and the `Rows` state.
struct NgramPrep {
    table: HostTable,
    map: Option<HostTable>,
    state: Mutex<HostState>,
}

fn slot_weight(node: &Node, slot: &str) -> Option<u32> {
    node.sig
        .weights
        .iter()
        .position(|weight| weight.slot == slot)
        .and_then(|pos| node.w.get(pos).copied().flatten())
}

/// The `ngram_rows` island of the Cube plan executor: the `n`-gram hashes of one call on the
/// host, the table rows gathered from the mmap of the source, only the gathered `T x R x d`
/// values uploaded; the rows are the registered `ngram_rows` brick's, bit for bit.
///
/// Replay (CUDA graphs, a wgpu software graph) refuses a capture that would include this step:
/// the step calls [`konyok_ops::graph::note_baked`], so such a recording is dropped cleanly.
#[derive(Debug)]
pub struct NgramRows;

/// The declaration of the `ngram_rows` island: the brick's pattern, `Cube`, rank `i32::MIN`, exact.
static NGRAM_KERNEL: KernelDecl = super::rules::decl(
    &super::rules::NGRAM_ROWS_PAT,
    i32::MIN,
    Numerics::Exact,
    Backend::Cube,
);

/// The registered `ngram_rows` island of [`konyok_ir::KernelRegistry`].
pub(crate) static NGRAM_ISLAND: NgramRows = NgramRows;
konyok_core::register!(konyok_ir::KernelRegistry, NGRAM_ISLAND);

impl konyok_core::Plugin for NgramRows {
    fn id(&self) -> &'static str {
        NGRAM_ROWS
    }
}

impl Kernel for NgramRows {
    fn decl(&self) -> &'static KernelDecl {
        &NGRAM_KERNEL
    }

    fn guard(&self, _matched: &Match, _ctx: &SelectCx<'_>) -> bool {
        true
    }

    fn prepare(&self, matched: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
        let node = node(load.g, matched.root)?;
        let cube = load.x.downcast_mut::<super::CubeLoader>().ok_or_else(|| {
            Error::Internal("the ngram_rows island prepares through the Cube loader".into())
        })?;
        let table = slot_weight(node, "table")
            .map(|weight| HostTable::read(cube, weight))
            .transpose()?
            .flatten()
            .ok_or_else(|| Error::Internal(format!("ngram_rows: no table on {:?}", node.name)))?;
        let map = slot_weight(node, "map")
            .map(|weight| HostTable::read(cube, weight))
            .transpose()?
            .flatten();
        Ok(Prep(Box::new(NgramPrep {
            table,
            map,
            state: Mutex::new(HostState::default()),
        })))
    }

    fn run(&self, _matched: &Match, _prep: &Prep, _ctx: &mut RunCx<'_, '_>) -> Result<Ran> {
        plan_only()
    }

    fn emit(&self, matched: &Match, _prep: &Prep, enc: &mut dyn Encoder) -> Result<()> {
        emit_island(matched, enc)
    }
}

/// Runs the `ngram_rows` island step: the call's ids (host, in the eager state), the rows
/// gathered from the mmap, the output uploaded as the node's value; the `Rows` state is
/// truncated to each sequence's `pos0` (a rewound cache), extended by the eval.
fn ngram_rows_step(matched: &Match, prep: &Prep, ctx: &mut RunCx<'_, '_>) -> Result<()> {
    let node = node(ctx.g, matched.root)?;
    let prep = prep
        .0
        .downcast_ref::<NgramPrep>()
        .ok_or_else(|| Error::Internal("ngram_rows: the prep is not the island's".into()))?;
    let eager = ctx
        .x
        .downcast_mut::<Eager>()
        .ok_or_else(|| Error::Internal("ngram_rows: no eager state".into()))?;
    let Some(ids_val) = node.ins.first().copied() else {
        return Err(Error::Internal(format!(
            "ngram_rows: node {:?} has no ids",
            node.name
        )));
    };
    let Some(ids) = eager.vals.get(ids_val as usize).and_then(Option::as_ref) else {
        return Err(Error::Internal(format!(
            "ngram_rows: value {ids_val} not written"
        )));
    };
    let tokens = ids.ids()?.to_vec();
    let ins = [HostVal::U32 {
        shape: vec![tokens.len()],
        data: tokens,
    }];
    let weights = [
        Some(prep.table.host()),
        prep.map.as_ref().map(HostTable::host),
    ];
    let mut state = prep
        .state
        .lock()
        .map_err(|_| Error::Internal("ngram_rows: the row state is poisoned".into()))?;
    for seq in ctx.seqs {
        if state.per_seq.len() <= seq.slot {
            state.per_seq.resize_with(seq.slot + 1, Vec::new);
        }
        state.per_seq[seq.slot].truncate(seq.pos0);
    }
    konyok_ops::graph::note_baked("the n-gram rows");
    let outs = BrickRegistry::require("ngram_rows")?.eval(
        &node.attrs,
        &ins,
        &weights,
        Some(&mut state),
        ctx.seqs,
    )?;
    let [out] = outs.as_slice() else {
        return Err(Error::Internal(
            "ngram_rows: the brick returned no rows".into(),
        ));
    };
    let Some(out_val) = node.outs.first().copied() else {
        return Err(Error::Internal(format!(
            "ngram_rows: node {:?} has no output",
            node.name
        )));
    };
    let Some(slot) = eager.vals.get_mut(out_val as usize) else {
        return Err(Error::Internal(format!(
            "ngram_rows: value {out_val} out of range"
        )));
    };
    *slot = Some(Dyn::from_host(out, &eager.device)?);
    Ok(())
}

/// Runs step kernel `k` if it is an island (`Ok(true)`), on the eager state in `cx.x`
/// (`crate::eager::cx::Eager`); `Ok(false)`: not an island.
pub fn run_step(k: &dyn Kernel, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<bool> {
    let id = k.id();
    if !id.starts_with("island.") {
        return Ok(false);
    }
    if id == NGRAM_ROWS {
        ngram_rows_step(m, p, cx)?;
        return Ok(true);
    }
    let Some(is) = built().iter().find(|i| i.id == id) else {
        return Err(Error::Internal(format!("island {id}: not built")));
    };
    match is.inner.run(m, p, cx)? {
        Ran::Done => Ok(true),
        Ran::Declined => Err(Error::Internal(format!(
            "island {id}: the eager kernel declined"
        ))),
    }
}
