// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). A kernel is one way to compute a pattern of
//! bricks; the planner tiles the graph with kernels per [`CallClass`].

use crate::class::CallClass;
use crate::pat::{Match, Pat};
use crate::ty::{Graph, NodeId, SeqRows, ValId};
use konyok_core::{Error, Plugin, Result, declare_registry};
use konyok_graph::{ActivationTap, DeviceSampling, SequenceCache};
use smallvec::SmallVec;
use std::any::Any;
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    /// burn tensors (eager executor: flex, cube-cpu, wgpu).
    Burn,
    Cube,
    Metal,
    Cuda,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Numerics {
    /// The documented order (`exact` preset).
    Exact,
    /// Inside the quality gate.
    Fast,
}

/// What a kernel declares (`#[kernel(..)]` generates it).
#[derive(Debug, Clone, Copy)]
pub struct KernelDecl {
    pub pat: &'static Pat,
    pub backend: Backend,
    /// Accepted weight formats (konyok-quant ids); empty = any.
    pub formats: &'static [&'static str],
    pub numerics: Numerics,
    /// Higher wins in tiling and static selection.
    pub rank: i32,
    /// A composite moved unchanged from a plugin (counted; M4 exits at zero).
    pub lifted: bool,
}

/// What selection sees.
#[derive(Debug, Clone, Copy)]
pub struct SelectCx<'a> {
    pub g: &'a Graph,
    pub class: CallClass,
    pub numerics: Numerics,
    pub backend: Backend,
    /// M4-C0r: the facts of the device the plan runs on, as a Cube rule's `guard` reads them
    /// (`None`: a plan that does not look at them: the Metal plan executor, eager, the tests).
    pub caps: Option<&'a konyok_backend::devcaps::DevCaps>,
}

/// A kernel's load-time state.
pub struct Prep(pub Box<dyn Any + Send + Sync>);

impl std::fmt::Debug for Prep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Prep")
    }
}

/// The result of an eager run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ran {
    Done,
    /// Not this call: the planner excludes the kernel for the call class and tiles again.
    Declined,
}

/// Load context of the eager executor (D3, konyok-exec `eager/cx.rs`, gives `x` its type).
pub struct LoadCx<'a> {
    pub g: &'a Graph,
    pub x: &'a mut dyn Any,
}

/// Run context of the eager executor (D3, konyok-exec `eager/cx.rs`, gives `x` its type). The
/// borrowed per-call state (caches, tap) is here because `x` must be `'static`.
pub struct RunCx<'a, 'b> {
    pub g: &'a Graph,
    pub seqs: &'a [SeqRows],
    /// `caches[seq.slot]` belongs to `seqs[i]` (a verify chain: every slot is 0).
    pub caches: &'a mut [&'b mut dyn SequenceCache],
    pub tap: Option<&'a mut dyn ActivationTap>,
    pub x: &'a mut dyn Any,
}

impl std::fmt::Debug for LoadCx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LoadCx")
    }
}

impl std::fmt::Debug for RunCx<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RunCx")
    }
}

/// A compiled pipeline of the plan executor (an index into its pipeline table).
pub type PsoId = u32;

/// The per-call host buffers of the plan executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Io {
    Tokens,
    Uniforms,
    Drafts,
    Kept,
    Chosen,
}

/// What a buffer reference names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufId {
    /// A value's part: 0, except `sel` (0 ids, 1 weights) and `idx` (0 picks, 1 counts).
    Val(ValId, u8),
    /// A weight (the plan's weight table).
    W(u32),
    /// A state's part.
    State(u32, u8),
    /// A scratch buffer (the plan's scratch table).
    Scratch(u32),
    Io(Io),
}

/// A byte range of a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufRef {
    pub id: BufId,
    pub off: u64,
    pub len: u64,
}

impl BufRef {
    /// The sub-range `[off, off + len)` of this range; panics outside it (Metal does no bounds
    /// checking, the sizes derive from model metadata).
    pub fn at(&self, off: u64, len: u64) -> BufRef {
        assert!(
            off.checked_add(len).is_some_and(|e| e <= self.len),
            "BufRef::at {off}+{len} > {}",
            self.len
        );
        BufRef {
            id: self.id,
            off: self.off + off,
            len,
        }
    }
}

/// One device launch of a plan (`Enc::dispatch`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub name: String,
    pub pso: PsoId,
    pub bufs: SmallVec<[BufRef; 12]>,
    /// Bit `i` set: `bufs[i]` is written.
    pub writes: u32,
    pub params: SmallVec<[u64; 16]>,
    pub grid: [u32; 3],
    pub threads: u32,
}

/// One pipelined decode step (`GraphStep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pipe {
    pub k: usize,
    pub slot: usize,
    pub wait: u64,
    pub signal: u64,
}

/// How the rows of a call choose their tokens: each with the sampling chain of its request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RowChains {
    /// None: every row is greedy. One: every row has it. Several: one per row of the call.
    chains: SmallVec<[Option<DeviceSampling>; 1]>,
}

/// Neighbouring wanted rows with one chain ([`RowChains::runs`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PickRun {
    /// Index of the first row among the wanted ones.
    pub first: usize,
    pub count: usize,
    /// `None`: the plain greedy pick.
    pub chain: Option<DeviceSampling>,
}

impl PickRun {
    /// The chain when the rows draw, `None` when they take the maximum.
    pub fn sampled(&self) -> Option<DeviceSampling> {
        self.chain.filter(|chain| !chain.greedy())
    }
}

impl RowChains {
    /// One chain per row of the call.
    pub fn per_row(rows: impl IntoIterator<Item = Option<DeviceSampling>>) -> RowChains {
        let mut chains: SmallVec<_> = rows.into_iter().map(needed).collect();
        if chains.windows(2).all(|pair| pair[0] == pair[1]) {
            chains.truncate(1);
        }
        RowChains { chains }
    }
    /// The chain of `row` of the call.
    pub fn of(&self, row: usize) -> Option<DeviceSampling> {
        match self.chains.as_slice() {
            [every] => *every,
            rows => rows.get(row).copied().flatten(),
        }
    }
    /// The chains of a sequence's own `rows` of the call.
    pub fn narrowed(&self, rows: Range<usize>) -> RowChains {
        if self.chains.len() < 2 {
            return self.clone();
        }
        RowChains::per_row(rows.map(|row| self.of(row)))
    }
    /// The wanted rows in order, cut where the chain changes.
    pub fn runs(&self, want: &[u32]) -> Vec<PickRun> {
        let mut runs: Vec<PickRun> = Vec::new();
        for (index, &row) in want.iter().enumerate() {
            let chain = self.of(row as usize);
            match runs.last_mut() {
                Some(run) if run.chain == chain => run.count += 1,
                _ => runs.push(PickRun {
                    first: index,
                    count: 1,
                    chain,
                }),
            }
        }
        runs
    }
}

impl From<Option<DeviceSampling>> for RowChains {
    fn from(every: Option<DeviceSampling>) -> RowChains {
        RowChains::per_row([every])
    }
}

/// `chain` unless it is the plain greedy pick.
fn needed(chain: Option<DeviceSampling>) -> Option<DeviceSampling> {
    chain.filter(|chain| !chain.greedy() || chain.has_ban())
}

/// What the plan executor is encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct StepCx {
    pub class: CallClass,
    /// Rows of this call.
    pub nt: usize,
    /// Position of the first row.
    pub p0: usize,
    pub max_t: usize,
    pub max_ctx: usize,
    /// Rows whose logits are wanted.
    pub want: SmallVec<[u32; 8]>,
    pub sampling: RowChains,
    pub drafts: bool,
    /// Every request of the call takes rounded products (`konyok_graph::VerifyCall::fast`).
    pub fast: bool,
    pub pipe: Option<Pipe>,
    /// Kernel-name prefix of the family.
    pub prefix: &'static str,
}

/// Where the KV rows of one attention layer live this call (konyok M4 G8c, [`Encoder::kv_geometry`]):
/// what a launcher that stores or reads the cache in place takes as args. Pools are
/// `[pages, n_head_kv, page_tokens, head_dim]` (`konyok_graph::PagedView`); a contiguous cache is one
/// page of its capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvGeom {
    /// Tokens per page (a contiguous cache: its capacity, which grows between calls).
    pub page_tokens: u32,
    /// Tokens stored before this step's rows (the sequence's `p0` when the cache is in step).
    pub len: u32,
    /// Entries of the block table that cover the stored rows and this step's (`ceil((len + nt) /
    /// page_tokens)`).
    pub max_pages: u32,
    /// The pool page and the row in it of this step's first new token.
    pub page: u32,
    pub row: u32,
    /// The pools hold f16 (else f32).
    pub half: bool,
    /// The layer keeps a device block table (state part 2 is it; else uploaded per call).
    pub device_table: bool,
}

/// What a host island sees.
pub trait HostIo {
    fn bytes(&mut self, b: BufRef) -> &mut [u8];
    fn history(&self) -> &[u32];
}

/// A host island of a step.
pub type HostJob = Box<dyn FnOnce(&mut dyn HostIo) -> Result<()> + Send>;

/// The plan executor's command sink.
pub trait Encoder {
    fn step(&self) -> &StepCx;
    /// An entry of the load-time library, or the `#[cube]` kernel registered under that name.
    fn pso(&mut self, entry: &str) -> Result<PsoId>;
    /// Its own source, cached by entry.
    fn pso_src(&mut self, entry: &str, src: &str) -> Result<PsoId>;
    /// Whether the launches from here on may round, in a call that may ([`StepCx::fast`] of
    /// [`Encoder::step`] says both). Default: no-op (an encoder whose steps never round).
    fn allow_rounding(&mut self, _allowed: bool) {}
    /// A 0 in `grid` = no launch (`Enc::dispatch`).
    fn launch(&mut self, l: Launch);
    /// Host bytes into a shared buffer at encode time.
    fn write(&mut self, to: BufRef, bytes: &[u8]) -> Result<()>;
    fn commit(&mut self);
    fn barrier(&mut self);
    fn wait(&mut self, ev: u8, v: u64);
    fn signal(&mut self, ev: u8, v: u64);
    /// Host island: commit, run (behind event `wait` when pipelined).
    fn host(&mut self, job: HostJob) -> Result<()>;
    /// Host work on what the call starts with: once the call's inputs ([`BufId::Io`]) are written
    /// and before the device begins it, so of a call encoded ahead when it is started, not now.
    /// `job` sees the buffers `uses` as they resolve now ([`Encoder::focus`]), reads nothing that
    /// the device writes in this call, and has no [`HostIo::history`]. Default: a host island.
    fn at_start(&mut self, _uses: &[BufRef], job: HostJob) -> Result<()> {
        self.host(job)
    }
    /// Per-call registers, zero at call start (`xa_key`, `flip`).
    fn regs(&mut self, key: &'static str) -> &mut [u64; 6];
    /// Tests: emit this fragment only.
    fn only(&self) -> Option<&str> {
        None
    }
    /// Tests (oracle b of one fragment, [`Encoder::only`]): while `on`, launches are dropped; the
    /// fragments before the selected one run muted for their register effects (FIX-qfrag-replay).
    /// Default: no-op (a device encoder is never muted).
    fn mute(&mut self, _on: bool) {}
    fn tap(&mut self, base: &str, layer: i32, b: BufRef, ne0: usize, rows: usize) -> Result<()>;
    /// The KV geometry of state `s` (a `Kv` state of the graph, as in [`BufId::State`]) for the
    /// focused sequence ([`Encoder::focus`]; one sequence: the call's) and this step's rows: room
    /// for them is made (reserved) before the answer, so `page` / `row` / `max_pages` hold for a
    /// rule that stores the rows itself. The executor answers from the cache, a dry encoder from
    /// its fixture. Default: `Unsupported` (an encoder without caches).
    fn kv_geometry(&mut self, s: u32) -> Result<KvGeom> {
        Err(Error::Unsupported(format!(
            "encoder: no KV geometry (state {s})"
        )))
    }
    /// The token history of the focused sequence ([`Encoder::focus`]; unfocused: the call's
    /// first) as known at encode time: the tokens before the call's rows, then the rows' own.
    /// A rule that needs the rows' own tokens reads them on the device (an encoder may run ahead
    /// of the host's choice of them). Default: empty (no history known).
    fn history(&self) -> &[u32] {
        &[]
    }
    /// The sequences of this call in row order (continuous batching, ).
    /// Empty: one sequence, rows `0..nt` at `p0` (every call of a single-sequence executor).
    fn seqs(&self) -> &[SeqRows] {
        &[]
    }
    /// Focus sequence `i` of [`Encoder::seqs`] (`None`: the whole call again). While focused,
    /// [`Encoder::step`] reports that sequence's rows (`nt`) and first position (`p0`); a
    /// [`BufId::Val`] reference of a launch, `write`, `tap` or host island addresses the
    /// sequence's first row (offset by its row start times the value part's bytes per row); a
    /// [`BufId::State`] reference names the sequence's slot ([`SeqRows::slot`]); [`Encoder::regs`]
    /// are the slot's (a register that outlives the call, such as a conv ping-pong, is per
    /// sequence); and [`HostIo::history`] is its token history. Scratch is not shifted: the scratch of a
    /// sequence-dependent kernel lives inside its focused launches (the encoder is serial, or
    /// orders the focused runs with barriers). Default: one sequence, nothing to focus.
    fn focus(&mut self, i: Option<usize>) -> Result<()> {
        if i.is_none_or(|i| i == 0 && self.seqs().len() <= 1) {
            Ok(())
        } else {
            Err(Error::Unsupported(
                "encoder: several sequences in one call".into(),
            ))
        }
    }
    /// BAT-10: the bytes from where `b` (a [`BufId::State`] reference) binds unfocused to where
    /// it binds for the focused sequence's slot, both in the same buffer, so one launch over
    /// several sequences can address each slot's state from the unfocused binding. `None`: not
    /// known (other buffers, or an encoder without slots); the caller runs per sequence.
    fn state_delta(&mut self, _b: BufRef) -> Option<u64> {
        None
    }
}

/// Emits `f` once per sequence of the call, focused ([`Encoder::focus`]), then unfocuses. One
/// sequence: `f` once, unfocused, so a single-sequence launch list does not change. The emit of
/// every kernel whose pattern holds a sequence-dependent brick (one with state, or one that reads
/// the step position: `kv_append`, `attend`, `short_conv`, `gdn`, `index`, `kv_compress`,
/// `ngram_rows`, `ngram_gate` with a conv, `rope` without `pos`) wraps its launches in it;
/// row-parallel kernels run once over all rows ( §2).
pub fn per_seq(
    e: &mut dyn Encoder,
    f: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
) -> Result<()> {
    let n = e.seqs().len();
    if n <= 1 {
        return f(e);
    }
    for i in 0..n {
        e.focus(Some(i))?;
        if let Err(err) = f(e) {
            let _ = e.focus(None);
            return Err(err);
        }
    }
    e.focus(None)
}

/// The speed of a pattern.
pub trait Kernel: Plugin {
    fn decl(&self) -> &'static KernelDecl;
    /// Caps, numerics profile, config, call class.
    fn guard(&self, m: &Match, cx: &SelectCx<'_>) -> bool;
    /// The linear that reads the pattern's input first.
    fn lead(&self, _m: &Match) -> Option<NodeId> {
        None
    }
    /// Whether one emit can hold the rows of several sequences ([`per_seq`]). A plan with a kernel
    /// that says no gets its slots' calls one after the other.
    fn many_seqs(&self) -> bool {
        true
    }
    /// The rows a call of several sequences may have here with each row computing what it computes
    /// alone. Default: 8, a decode call of one sequence.
    fn call_rows(&self) -> usize {
        8
    }
    /// Once, at load.
    fn prepare(&self, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep>;
    /// Eager executor.
    fn run(&self, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran>;
    /// Plan executor.
    fn emit(&self, m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()>;
}

declare_registry!(
    /// Every kernel (crate konyok-exec, `src/k/*.rs`, `src/f/*.rs`).
    pub KernelRegistry => dyn Kernel
);
