// SPDX-License-Identifier: Apache-2.0

//! The step scheduler (continuous batching) and its token-selection callback (ARCHITECTURE.md §8.3).
//!
//! Each [`Scheduler::step`]:
//! 1. admits queued requests into free slots (prompt-cache lookup first: a hit starts the slot at
//!    the restored position);
//! 2. plans the step with [`plan_step`]: one decode token per decoding slot first, then prefill
//!    chunks that end at fixed positions of their prompt (≤ `prefill_chunk` per slot,
//!    ≤ `step_tokens` in all) — an 8k-token prompt is a sequence of bounded steps;
//! 3. checks the KV pages the step needs; when the pool is short it evicts prompt-cache entries by
//!    the policy, and a slot that still does not fit **finishes with `length`** (never an allocator
//!    OOM, never a panic);
//! 4. runs [`CausalLm::forward`] inside [`konyok_core::guard::catch`]: once for all decode rows, then
//!    once per prefill chunk, because kernels choose their algorithm by the rows of a call and a
//!    sequence's bits must not depend on the others. If the decode batch fails (an `Err` or a
//!    caught panic), every cache is rolled back to its snapshot and each sequence is re-run alone:
//!    the failing one becomes an `Err` event for that slot only (its slot is dropped), the others
//!    continue;
//! 5. hands each finished prefill / decode token's logits to the slot's [`TokenSelector`] (L5),
//!    also inside `catch`.
//!
//! A slot holds its request's lease handle (the runtime's model lease) for as long as it is active,
//! so a model is never evicted under a running stream; the lease is dropped with the slot.
//! Recurrent-state checkpoints for the prompt cache are taken every
//! [`checkpoint_every`](crate::PromptCacheConfig::checkpoint_every) prefill tokens, at the end of
//! the prompt and when the request finishes; the finished sequence is inserted into the prompt
//! cache.

use crate::device::{Hooks, Job, Live, RowStep, Run};
use crate::draft_share::{Ask, DraftShare, DraftShares, Sureness};
use crate::dstep::{self, SlotView};
use crate::fair_reading::FairReading;
use crate::keys::Key;
use crate::memory::{Hold, MemoryReservation};
use crate::paged::{PagedConfig, PagedKvStore, StoreUsage};
use crate::persist::{
    DiskOpts, DiskRef, DiskTier, Fetched, Occasion, Persisted, Stored, probe_states,
};
use crate::prompt::{PromptCache, PromptCacheConfig, PromptCacheStats};
use crate::seq::{PagedSequenceCache, StateCheckpoint};
use crate::slots::{SlotConfig, SlotId, SlotState};
use crate::spec::DeviceStream;
pub use crate::spec::{Drafter, SpecConfig, SpecGate, SpecSlot};
use burn::tensor::{Device, Tensor};
use konyok_core::{Bytes, Error, ErrorKind, Result, guard};
pub use konyok_graph::DeviceSampling;
use konyok_graph::adapter::AdapterHook;
use konyok_graph::cache::{CacheLayout, SequenceCache};
use konyok_graph::model::{
    CausalLm, DeviceDecode, DraftSrc, ForwardBatch, ForwardCtx, MediaSpan, ResumeCounters,
    SectionLayout, SeqChunk, VerifyCall,
};
use konyok_graph::schedule::LayerSchedule;
use konyok_tokenizer::TokenId;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

mod pause;
use pause::{Place, catch_up};

/// What the selector decided for one sequence after a step.
#[derive(Debug, Clone, PartialEq)]
pub enum SelectOutcome {
    /// Append this token and continue.
    Token { id: TokenId, logprob: Option<f32> },
    /// Append this token and stop (stop sequence, EOS, grammar accept, max tokens).
    Last { id: TokenId, logprob: Option<f32> },
    /// Stop without appending.
    Stop,
}

/// Chooses the next token from logits. Implemented by L5 (`konyok-decode`'s sampler chain + constraints).
pub trait TokenSelector: Send {
    /// `logits`: `[1, vocab]` on the model's device (on-device sampling may avoid the host copy).
    fn select(&mut self, slot: SlotId, logits: Tensor<2>) -> Result<SelectOutcome>;

    /// The same choice from a row already on the host (a speculative verify reads all its rows
    /// back at once). `None`: not supported, the scheduler hands over device rows instead.
    fn select_host(&mut self, slot: SlotId, logits: &[f32]) -> Option<Result<SelectOutcome>> {
        let _ = (slot, logits);
        None
    }

    /// The selection as a model may run it on its own device (see
    /// [`konyok_graph::DeviceSampling`]); `None`: it needs the logits (grammar, penalties, logprobs,
    /// another stage order).
    fn device_sampling(&self) -> Option<konyok_graph::DeviceSampling> {
        None
    }

    /// The next uniform draw of the selector's random stream (one per device-sampled token).
    fn uniform(&mut self) -> f64 {
        0.5
    }

    /// Whether the next choice is the first maximum of the raw scores and [`accept_chosen`] books
    /// it. The scheduler may then pick the token of a whole group of decoding rows at once (one
    /// read of their scores) instead of asking every selector in turn.
    fn picks_argmax(&self) -> bool {
        false
    }

    /// Book a token the model chose under [`TokenSelector::device_sampling`].
    fn accept_chosen(&mut self, slot: SlotId, id: TokenId) -> Result<SelectOutcome> {
        let _ = (slot, id);
        Err(Error::Unsupported("this selector needs the logits".into()))
    }
}

/// What [`Scheduler::after_forward`](Scheduler::after_forward) runs the selection on, instead of
/// the raw `[1, vocab]` row: the decoding rows of a step may be read back together, so the choice
/// arrives pre-made.
enum Choice {
    /// The row as today; the selector picks from it.
    Row(Tensor<2>),
    /// The row and its scores on the host (one read for the whole group): the selector picks from
    /// the host scores ([`TokenSelector::select_host`]), falling back to the row.
    Host(Tensor<2>, Vec<f32>),
    /// The token the group's pick chose for this row; [`TokenSelector::accept_chosen`] books it.
    Chosen(TokenId),
}

/// The decoding rows' results as what each row's selection runs on. Rows whose selector picks the
/// plain maximum ([`TokenSelector::picks_argmax`]) are concatenated and read once
/// ([`konyok_ops::tensor::argmax_rows`], the first maximum of every row): `Some(id)` becomes
/// [`Choice::Chosen`], `None` (a row of only NaN scores) stays [`Choice::Row`], so the request
/// gets today's error. The other rows are concatenated and read back once
/// ([`konyok_ops::tensor::to_host`]), cut into rows ([`Choice::Host`]). Only `Ok` rows take part,
/// and only when a group has at least two rows. Each group runs inside [`guard::catch`]: a fault
/// of the shared read leaves its rows as [`Choice::Row`], so it does not end a request that could
/// go on alone.
fn grouped_choices(
    rows: &[(Planned, Active)],
    results: Vec<Result<Tensor<2>>>,
) -> Vec<Result<Choice>> {
    let mut greedy: Vec<usize> = Vec::new();
    let mut host: Vec<usize> = Vec::new();
    for (index, (row, result)) in rows.iter().zip(results.iter()).enumerate() {
        if result.is_ok() {
            if row.1.selector.picks_argmax() {
                greedy.push(index);
            } else {
                host.push(index);
            }
        }
    }
    let mut picked: BTreeMap<usize, Choice> = BTreeMap::new();
    if greedy.len() >= 2 {
        let group: Vec<Tensor<2>> = greedy
            .iter()
            .filter_map(|&index| results[index].as_ref().ok().cloned())
            .collect();
        if let Ok(ids) = guard::catch("grouped greedy pick", || {
            konyok_ops::tensor::argmax_rows(Tensor::cat(group, 0))
        }) {
            for (position, &index) in greedy.iter().enumerate() {
                if let Some(id) = ids[position] {
                    picked.insert(index, Choice::Chosen(id));
                }
            }
        }
    }
    if host.len() >= 2 {
        let group: Vec<Tensor<2>> = host
            .iter()
            .filter_map(|&index| results[index].as_ref().ok().cloned())
            .collect();
        let read = guard::catch("grouped row read", || {
            let all = Tensor::cat(group, 0);
            let vocab = all.dims()[1];
            konyok_ops::tensor::to_host(all).map(|scores| (vocab, scores))
        });
        if let Ok((vocab, scores)) = read {
            for (position, &index) in host.iter().enumerate() {
                if let Some(row) = results[index].as_ref().ok().cloned() {
                    let scores = scores[position * vocab..(position + 1) * vocab].to_vec();
                    picked.insert(index, Choice::Host(row, scores));
                }
            }
        }
    }
    results
        .into_iter()
        .enumerate()
        .map(|(index, result)| match picked.remove(&index) {
            Some(choice) => Ok(choice),
            None => result.map(Choice::Row),
        })
        .collect()
}

/// One planned piece of work for a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Planned {
    pub slot: SlotId,
    /// Tokens of this slot in the step (1 for decode).
    pub n_tokens: usize,
    pub is_prefill: bool,
}

/// Pending work of one slot, as the planner sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pending {
    pub slot: SlotId,
    /// Prompt tokens not yet processed (0 = decoding).
    pub prefill_left: usize,
    /// Prompt tokens already processed.
    pub prefill_done: usize,
}

/// Plan one step: every decoding slot gets 1 token first (latency), then the prefilling slots get
/// their next chunk in slot order. A chunk ends at the next multiple of `prefill_chunk` (at most
/// `step_tokens`) or at the end of its prompt, whatever else the step holds: where a prompt is cut
/// changes its bits. The first chunk always runs, another one when it fits into `step_tokens` with
/// the chunks before it. Pure and deterministic.
pub fn plan_step(cfg: &SlotConfig, pending: &[Pending]) -> Vec<Planned> {
    let mut out: Vec<Planned> = pending
        .iter()
        .filter(|p| p.prefill_left == 0)
        .map(|p| Planned {
            slot: p.slot,
            n_tokens: 1,
            is_prefill: false,
        })
        .collect();
    let chunk = cfg.prefill_chunk.min(cfg.step_tokens).max(1);
    let mut prefilled = 0;
    for p in pending.iter().filter(|p| p.prefill_left > 0) {
        let tokens = p.prefill_left.min(chunk - p.prefill_done % chunk);
        if prefilled > 0 && prefilled + tokens > cfg.step_tokens {
            continue;
        }
        out.push(Planned {
            slot: p.slot,
            n_tokens: tokens,
            is_prefill: true,
        });
        prefilled += tokens;
    }
    out
}

/// The runtime's hold on a model (`konyok_runtime` lease), kept by the slot while it is active.
pub type LeaseHandle = Box<dyn Any + Send>;

/// One generation request.
pub struct SeqRequest {
    /// Caller's id, echoed in every [`Event`].
    pub id: u64,
    pub prompt: Vec<TokenId>,
    /// Generated tokens at most (`0` finishes immediately with `length`).
    pub max_tokens: usize,
    pub selector: Box<dyn TokenSelector>,
    /// Per-request adapter (LoRA).
    pub adapter: Option<Arc<dyn AdapterHook>>,
    pub lease: Option<LeaseHandle>,
    /// Look up and feed the prompt cache.
    pub use_prompt_cache: bool,
    /// The request takes rounded products for speed ([`VerifyCall::fast`]).
    pub fast: bool,
    /// Speculative decoding's drafter for this request (`None`: plain decode). Used only when
    /// [`SchedulerConfig::speculative`] is enabled, the request has no adapter and the model has
    /// a verify path.
    pub drafter: Option<Box<dyn Drafter>>,
    /// Speculation on a device model's own sequence ([`crate::device::Hooks::stream`]): the
    /// request's rounds run alone with it while it is the only decoding request; beside others
    /// its rows share their calls without drafts.
    pub stream: Option<Box<dyn DeviceStream>>,
    /// The images of `prompt`, in order (their rows are `media.n_tokens` placeholders at `at`).
    pub media: Vec<konyok_graph::MediaSpan>,
}

impl fmt::Debug for SeqRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SeqRequest")
            .field("id", &self.id)
            .field("prompt_tokens", &self.prompt.len())
            .field("max_tokens", &self.max_tokens)
            .field("adapter", &self.adapter.is_some())
            .field("lease", &self.lease.is_some())
            .field("use_prompt_cache", &self.use_prompt_cache)
            .field("fast", &self.fast)
            .field("drafter", &self.drafter.is_some())
            .field("stream", &self.stream.is_some())
            .field("media", &self.media.len())
            .finish()
    }
}

/// Why a sequence ended (OpenAI `finish_reason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The selector stopped (EOS, stop sequence, grammar accept).
    Stop,
    /// `max_tokens`, the context size, or the KV pool ran out.
    Length,
}

/// Per-request accounting.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeqStats {
    pub prompt_tokens: usize,
    /// Prompt tokens restored from the prompt cache (not re-processed).
    pub cached_tokens: usize,
    /// The checkpoint position a hybrid restore used.
    pub restored_checkpoint: Option<usize>,
    pub generated: usize,
    /// Steps this request took part in.
    pub steps: usize,
    /// Ended because the KV pool could not hold the next tokens.
    pub kv_exhausted: bool,
    /// Speculative verifies run, draft tokens proposed and accepted.
    #[serde(default)]
    pub spec_verifies: usize,
    #[serde(default)]
    pub spec_drafted: usize,
    #[serde(default)]
    pub spec_accepted: usize,
}

/// What happened to a request in a step.
#[derive(Debug)]
pub enum Event {
    Token {
        request: u64,
        slot: SlotId,
        id: TokenId,
        logprob: Option<f32>,
    },
    Finished {
        request: u64,
        slot: SlotId,
        reason: FinishReason,
        stats: SeqStats,
    },
    /// The request failed (model error, caught panic, selector error); its slot is free again.
    Failed {
        request: u64,
        slot: SlotId,
        error: Error,
    },
}

impl Event {
    pub fn request(&self) -> u64 {
        match self {
            Event::Token { request, .. }
            | Event::Finished { request, .. }
            | Event::Failed { request, .. } => *request,
        }
    }
}

/// One step's plan and results.
#[derive(Debug)]
pub struct StepReport {
    /// Step number (from 1).
    pub step: u64,
    /// What ran (after page checks), in batch order.
    pub planned: Vec<Planned>,
    pub events: Vec<Event>,
    /// The batched forward failed and the sequences were re-run one by one.
    pub isolated: bool,
    /// A request's panic took the model's device with it (its message): every request of the
    /// scheduler has failed, and the model must be loaded again before it can serve.
    pub device_lost: Option<String>,
}

/// Told when a state has arrived that [`Scheduler::waits_for_files`] waited for.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

/// A state read from the files for a request that waits for it.
struct Fetch {
    request: u64,
    file: Arc<DiskRef>,
    /// `None`: it has arrived, or the read failed.
    from: Option<mpsc::Receiver<Fetched>>,
}

impl Fetch {
    /// `None` when there is no thread for it.
    fn start(
        request: u64,
        file: Arc<DiskRef>,
        hold: Option<Arc<Hold>>,
        layout: Vec<SectionLayout>,
        wake: Option<Wake>,
    ) -> Option<Fetch> {
        let (to, from) = mpsc::channel();
        let source = file.clone();
        let read = move || {
            let start = Instant::now();
            let snap = guard::catch("prompt cache read", || source.read(&layout));
            if let Ok(snap) = &snap {
                tracing::info!(
                    positions = snap.hi,
                    bytes = snap.bytes(),
                    seconds = start.elapsed().as_secs_f64(),
                    "prompt cache: read a snapshot"
                );
            }
            let _ = to.send(Fetched {
                snap: snap.map(Arc::new).map_err(Arc::new),
                hold,
            });
            if let Some(wake) = wake {
                wake();
            }
        };
        std::thread::Builder::new()
            .name("konyok-pcache-read".into())
            .spawn(read)
            .ok()?;
        Some(Fetch {
            request,
            file,
            from: Some(from),
        })
    }

    /// Whether the state is there; `wait`: until it is.
    fn arrived(&mut self, wait: bool) -> bool {
        let Some(from) = &self.from else {
            return true;
        };
        let fetched = if wait {
            from.recv().ok()
        } else {
            match from.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return false,
                fetched => fetched.ok(),
            }
        };
        self.file.keep(fetched);
        self.from = None;
        true
    }
}

/// Scheduler settings of a model entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SchedulerConfig {
    pub slots: SlotConfig,
    /// Tokens per sequence at most.
    pub n_ctx: usize,
    pub page_tokens: usize,
    /// Pages per KV slot; `None` = `n_slots × ceil(n_ctx / page_tokens) + prompt_cache_pages`.
    pub kv_pages: Option<usize>,
    /// Extra pages the prompt cache may keep pinned (default sizing only).
    pub prompt_cache_pages: usize,
    /// Requests waiting for a slot at most (`Busy` beyond).
    pub max_queue: usize,
    pub prompt_cache: PromptCacheConfig,
    /// Owner prefix of reservations (`"<owner>/kv"`, `"<owner>/prompt_cache"`).
    pub owner: String,
    /// Speculative decoding (n-gram drafts, adaptive per request).
    pub speculative: SpecConfig,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        SchedulerConfig {
            slots: SlotConfig::default(),
            n_ctx: 4096,
            page_tokens: 256,
            kv_pages: None,
            prompt_cache_pages: 64,
            max_queue: 64,
            prompt_cache: PromptCacheConfig::default(),
            owner: "model".into(),
            speculative: SpecConfig::default(),
        }
    }
}

/// One active slot of a status snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotStatus {
    pub slot: SlotId,
    pub request: Option<u64>,
    pub state: SlotState,
    pub n_past: usize,
}

/// `/status` view of a scheduler.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerStatus {
    pub steps: u64,
    pub queued: usize,
    pub slots: Vec<SlotStatus>,
    pub kv: StoreUsage,
    pub prompt_cache: PromptCacheStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
}

/// The prompt-cache key of a prompt with images: every image row's placeholder is replaced by an
/// id from the image's key and the row (above the vocabulary, `0x8000_0000..`), so a cached prefix
/// is reused only over the same images.
fn keyed(tokens: &[TokenId], media: &[MediaSpan]) -> Vec<TokenId> {
    let mut out = tokens.to_vec();
    for m in media {
        for r in 0..m.media.n_tokens {
            if let Some(t) = out.get_mut(m.at + r) {
                let h = (m.media.key ^ (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0xFF51_AFD7_ED55_8CCD);
                *t = 0x8000_0000 | ((h >> 33) as TokenId & 0x7FFF_FFFF);
            }
        }
    }
    out
}

/// Decoding rows one call holds in exact mode. The quantised kernels switch from the per-row GEMV
/// to the product for many rows at `GEMV_MAX_TOKENS` (`konyok-quant`, 8 rows), which rounds
/// differently, so an exact request keeps the bits of a run alone only when no call holds more
/// decoding rows than this.
const EXACT_ROWS: usize = 8;

struct Active {
    request: u64,
    prompt: Vec<TokenId>,
    max_tokens: usize,
    selector: Box<dyn TokenSelector>,
    adapter: Option<Arc<dyn AdapterHook>>,
    _lease: Option<LeaseHandle>,
    use_prompt_cache: bool,
    /// Whether the request takes rounded products ([`SeqRequest::fast`]).
    fast: bool,
    cache: PagedSequenceCache,
    phase: Phase,
    /// Prompt tokens in the cache.
    prompt_done: usize,
    /// The last selected token, fed in the next decode step.
    pending: Option<TokenId>,
    generated: Vec<TokenId>,
    checkpoints: Vec<StateCheckpoint>,
    last_checkpoint: usize,
    stats: SeqStats,
    spec: Option<SpecSlot>,
    /// The images of `prompt` (rows `at .. at + n_tokens`), in order.
    media: Vec<MediaSpan>,
}

impl Active {
    fn state(&self) -> SlotState {
        match self.phase {
            Phase::Prefill => SlotState::Prefill {
                done: self.prompt_done,
                total: self.prompt.len(),
            },
            Phase::Decode => SlotState::Decode,
        }
    }

    /// A prefill of `n` tokens from `prompt_done`, made to keep every image run whole (an image is
    /// never split across forward calls): cut at the start of a run it would enter, or extended to
    /// the end of the run it starts on.
    fn whole_runs(&self, n: usize) -> usize {
        let s = self.prompt_done;
        let mut e = s + n;
        for m in &self.media {
            let (a, b) = (m.at, m.at + m.media.n_tokens);
            if a <= s && s < b {
                e = e.max(b);
            } else if s < a && a < e && e < b {
                e = a;
            }
        }
        e.min(self.prompt.len()) - s
    }

    /// The spans that start before the end of this chunk.
    fn chunk_media(&self, p: &Planned) -> Vec<MediaSpan> {
        let end = self.cache.n_past() + p.n_tokens;
        self.media.iter().filter(|m| m.at < end).cloned().collect()
    }

    fn chunk_tokens(&self, p: &Planned) -> Vec<TokenId> {
        if p.is_prefill {
            self.prompt[self.prompt_done..self.prompt_done + p.n_tokens].to_vec()
        } else {
            self.pending.into_iter().collect()
        }
    }
}

/// The drafts of one shared row.
#[derive(Debug, Clone, Default)]
struct RowDrafts {
    /// Every token its source made, and how sure it is of each (empty: it does not say).
    made: Vec<TokenId>,
    sure: Vec<f32>,
    /// Those the call checks, the first of `made`.
    checked: Vec<TokenId>,
}

impl RowDrafts {
    /// Tells `sureness` what became of the drafts, the first `kept` of which were kept: the one behind
    /// the last kept or checked shows by the token `chosen` in its place.
    fn judge(&self, kept: usize, chosen: &[TokenId], sureness: &mut Sureness) {
        let seen = self.made.iter().zip(&self.sure).zip(chosen).enumerate();
        for (depth, ((draft, &sure), token)) in seen.take(kept + 1) {
            let unchecked = depth == self.checked.len();
            sureness.record(sure, depth < kept || (unchecked && draft == token));
        }
    }
}

/// The drafts of a shared call's `rows`, and what each row asked for: as many as `share` gives it of
/// the `most` rows of the call. A source that fails gives none. While no draft pays the requests' draft
/// state is not kept.
fn row_drafts(
    device: &mut dyn DeviceDecode,
    rows: &mut [DevRow],
    share: &mut DraftShare,
    most: usize,
) -> Result<(Vec<Ask>, Vec<RowDrafts>)> {
    let mut want: Vec<Option<(DraftSrc, usize)>> = Vec::with_capacity(rows.len());
    for r in rows.iter_mut() {
        let plan = match r.1.req.stream.as_mut() {
            Some(s) if r.1.drafts && !r.1.run.needs_logits() => {
                device.select(r.0)?;
                let room = r.1.run.room(device.pos());
                s.row_plan(room)
                    .map(|(src, k)| (src, device.shared_drafts(k)))
                    .map(|(src, k)| (src, k.min(device.verify_cap(1 + k).saturating_sub(1))))
                    .filter(|p| p.1 > 0)
            }
            _ => None,
        };
        want.push(plan);
    }
    let asks: Vec<Ask> = rows
        .iter()
        .zip(&want)
        .map(|(row, plan)| {
            let most = plan.map_or(0, |plan| plan.1);
            let stream = row.1.req.stream.as_ref().filter(|_| most > 0);
            Ask {
                most,
                chances: stream.and_then(|stream| stream.row_chances(most)),
            }
        })
        .collect();
    for (plan, given) in want.iter_mut().zip(share.grant(&asks, most)) {
        *plan = plan
            .map(|(source, _)| (source, given))
            .filter(|_| given > 0);
    }
    if share.rests() && want.iter().all(Option::is_none) {
        for (row, _) in rows.iter().zip(&asks).filter(|(_, ask)| ask.most > 0) {
            device.select(row.0)?;
            device.will_draft(false);
        }
    }
    let mut drafts: Vec<RowDrafts> = vec![Default::default(); rows.len()];
    let mut srcs: Vec<DraftSrc> = Vec::new();
    for p in want.iter().flatten() {
        if !srcs.contains(&p.0) {
            srcs.push(p.0);
        }
    }
    let nv = device.n_vocab();
    for src in srcs {
        let idx: Vec<usize> = (0..rows.len())
            .filter(|&j| want[j].is_some_and(|p| p.0 == src))
            .collect();
        let calls: Vec<(usize, TokenId, usize)> = idx
            .iter()
            .filter_map(|&j| want[j].map(|p| (rows[j].0, rows[j].2, p.1)))
            .collect();
        let draft_start = device.clock();
        if let Ok(got) = device.draft_many(src, &calls) {
            let given: Vec<usize> = calls.iter().map(|call| call.2).collect();
            share.drafted(
                &given,
                device.clock().duration_since(draft_start).as_secs_f64(),
            );
            for (&j, (mut made, mut sure)) in idx.iter().zip(got) {
                let known = made.iter().take_while(|&&token| (token as usize) < nv);
                made.truncate(known.count().min(want[j].map_or(0, |plan| plan.1)));
                sure.truncate(made.len());
                drafts[j] = RowDrafts {
                    made,
                    sure,
                    checked: Vec::new(),
                };
            }
        }
    }
    let made: Vec<std::result::Result<Vec<f32>, usize>> = drafts
        .iter()
        .zip(&asks)
        .map(|(row, ask)| {
            let rated = ask.chances.is_some() && row.sure.len() == row.made.len();
            if rated {
                Ok(row.sure.clone())
            } else {
                Err(row.made.len())
            }
        })
        .collect();
    for (row, count) in drafts.iter_mut().zip(share.choose(&made, most)) {
        row.checked = row.made[..count].to_vec();
    }
    Ok((asks, drafts))
}

/// The decode rows of a shared device call ([`Scheduler::device_rows`]): each `(slot, request,
/// next token, its uniforms)`. A request with a draft stream first asks for its drafts
/// ([`DeviceStream::row_plan`]: one [`DeviceDecode::draft_many`] per source), as many as `share` gives
/// it of the rows (`most` in all) the call has left ([`row_drafts`]), then every row verifies its
/// token and drafts in one [`DeviceDecode::verify_many`]; each request keeps its accepted drafts (the device is rewound past the rest) and the device's next choice: the
/// returned tokens, per row, with the logits of a row whose request chooses on the host
/// ([`Run::needs_logits`]). A row whose drafts the device has no room for runs without them. Greedy
/// rows give the tokens of plain rows.
fn shared_rows(
    device: &mut dyn DeviceDecode,
    rows: &mut [DevRow],
    share: &mut DraftShare,
    most: usize,
) -> Result<Vec<RanRow>> {
    let draft_start = device.clock();
    let (asks, mut drafts) = row_drafts(device, rows, share, most)?;
    let draft_seconds = device.clock().duration_since(draft_start).as_secs_f64();
    let mut tokens: Vec<Vec<TokenId>> = Vec::with_capacity(rows.len());
    let mut first_pos: Vec<usize> = Vec::with_capacity(rows.len());
    for (r, d) in rows.iter_mut().zip(&mut drafts) {
        device.select(r.0)?;
        let pos = device.pos();
        let count = d.checked.len();
        if count > 0 && !matches!(device.claim(pos + 1 + count), Ok(true)) {
            d.checked.clear();
        }
        let mut t = vec![r.2];
        t.extend_from_slice(&d.checked);
        if !r.3.is_empty() && !d.checked.is_empty() {
            let selector = &mut r.1.req.selector;
            r.3 = (0..t.len())
                .flat_map(|_| [selector.uniform() as f32, selector.uniform() as f32])
                .collect();
        }
        first_pos.push(pos);
        tokens.push(t);
    }
    let calls: Vec<VerifyCall<'_>> = rows
        .iter()
        .zip(&tokens)
        .zip(&drafts)
        .map(|((r, t), d)| VerifyCall {
            slot: r.0,
            toks: t,
            drafts: !r.3.is_empty() && !d.checked.is_empty(),
            uni: r.3.as_slice(),
            fast: r.1.req.fast,
            logits: r.1.run.needs_logits(),
        })
        .collect();
    let verify_start = device.clock();
    let out = device.verify_many(&calls)?;
    let verify_seconds = device.clock().duration_since(verify_start).as_secs_f64();
    let verified: usize = tokens.iter().map(Vec::len).sum();
    if rows.iter().any(|row| row.1.drafts) {
        share.calls.record(verified, verify_seconds);
    }
    if out.len() != calls.len()
        || out
            .iter()
            .zip(&tokens)
            .any(|(v, t)| v.chosen.len() < t.len())
        || calls
            .iter()
            .zip(&out)
            .any(|(c, v)| c.logits && v.logits.is_empty())
    {
        return Err(Error::Internal(format!(
            "verify_many: {} rows, {} results",
            calls.len(),
            out.len()
        )));
    }
    let mut res = Vec::with_capacity(rows.len());
    let (mut promised, mut kept) = (0.0, 0);
    for ((((r, d), v), p), ask) in rows
        .iter_mut()
        .zip(&drafts)
        .zip(out)
        .zip(first_pos)
        .zip(&asks)
    {
        let k = d.checked.len();
        let a = if r.3.is_empty() {
            d.checked
                .iter()
                .zip(&v.chosen)
                .take_while(|(x, y)| x == y)
                .count()
        } else {
            v.kept.iter().take(k).take_while(|&&x| x).count()
        };
        if let Some(chances) = &ask.chances {
            let unchecked = k == 0 && d.made.first().is_some_and(|draft| *draft == v.chosen[0]);
            let judged = k.max(d.made.len().min(1));
            promised += chances.iter().take(judged).sum::<f64>();
            kept += a + usize::from(unchecked);
        }
        d.judge(a, &v.chosen, &mut share.sureness);
        if a < k {
            device.select(r.0)?;
            device.truncate(p + 1 + a);
        }
        let mut o = d.checked[..a].to_vec();
        o.push(v.chosen[a]);
        if let Some(s) = r.1.req.stream.as_mut()
            && !r.1.run.needs_logits()
        {
            s.row_done(&d.made, &d.checked, &v.chosen, a, verify_seconds, &o);
        }
        res.push((o, v.logits));
    }
    share.judge(promised, kept);
    let made: usize = drafts.iter().map(|row| row.made.len()).sum();
    let told = |ask: &Ask| ask.most == 0 || ask.chances.is_some();
    if asks.iter().all(told) && asks.iter().any(|ask| ask.most > 0) {
        let tokens = res.iter().map(|(tokens, _): &RanRow| tokens.len()).sum();
        let seconds = draft_seconds + verify_seconds;
        share.outcomes.record(rows.len(), made > 0, tokens, seconds);
    }
    tracing::debug!(
        target: "konyok::drafts",
        requests = rows.len(),
        made,
        checked = verified - rows.len(),
        kept = res.iter().map(|(tokens, _): &RanRow| tokens.len() - 1).sum::<usize>(),
        draft_seconds,
        verify_seconds,
    );
    Ok(res)
}

/// The device behind `dev`; a panic of an earlier request left it unusable (its lock is poisoned,
/// and what the panic interrupted may be gone).
fn lock_device(
    dev: &Mutex<Box<dyn DeviceDecode>>,
) -> Result<std::sync::MutexGuard<'_, Box<dyn DeviceDecode>>> {
    dev.lock().map_err(|_| {
        Error::Internal("the model's device was lost to a panic in another request".into())
    })
}

/// Queue the sequence `live` of device slot `slot` for its file ([`DiskTier::persist_live`]);
/// `parked`: the snapshots all slots share.
fn persist_slot(
    tier: &DiskTier,
    dev: &Mutex<Box<dyn DeviceDecode>>,
    slot: usize,
    live: &mut Live,
    parked: &mut DeviceCache,
    occasion: Occasion,
) -> Persisted {
    live.cache.swap_store(parked);
    let result = guard::catch("prompt cache copy", || {
        let mut device = lock_device(dev)?;
        device.select(slot)?;
        Ok(tier.persist_live(device.as_mut(), &mut live.keys, &mut live.cache, occasion))
    });
    live.cache.swap_store(parked);
    result.unwrap_or(Persisted::Failed)
}

/// Empties device slot `slot` after its request's call failed: how far the call got is unknown
/// (a recurrent state may hold some of its rows), so no later request may resume from it. A call
/// refused for its input never ran: its slot keeps its sequence.
fn forget_slot(dev: &Mutex<Box<dyn DeviceDecode>>, slot: usize, live: &mut Live, why: ErrorKind) {
    if matches!(why, ErrorKind::InvalidInput | ErrorKind::Unsupported) {
        return;
    }
    live.keys.clear();
    if let Ok(mut device) = dev.lock()
        && device.select(slot).is_ok()
    {
        device.truncate(0);
    }
}

/// One step of device slot `slot`'s request ([`Run::step`] on the selected sequence); `cancel`:
/// the request stops there.
fn dev_round(
    dev: &Mutex<Box<dyn DeviceDecode>>,
    slot: usize,
    d: &mut DevSlot,
    live: &mut Live,
    events: &mut Vec<Event>,
    cancel: bool,
) -> Result<Option<FinishReason>> {
    let mut emit = |e: Event| events.push(e);
    guard::catch("device request", || {
        let mut device = lock_device(dev)?;
        device.select(slot)?;
        let h = Hooks {
            media: &[],
            selector: d.req.selector.as_mut(),
            stream: match d.req.stream.as_mut() {
                Some(s) => Some(&mut **s),
                None => None,
            },
            cancelled: &|| cancel,
            emit: &mut emit,
        };
        d.run.step(device.as_mut(), None, live, h)
    })
}

/// The continuous-batching scheduler of one loaded causal LM.
pub struct Scheduler {
    cfg: SchedulerConfig,
    schedule: &'static dyn LayerSchedule,
    layout: CacheLayout,
    store: PagedKvStore,
    prompt: PromptCache,
    slots: Vec<Option<Active>>,
    queue: VecDeque<SeqRequest>,
    steps: u64,
    /// [`CausalLm::lost_work`] after the last step.
    lost_work: u64,
    /// The model has no verify path: plain decode only.
    no_verify: bool,
    /// A device model's sequences' keys and prompt caches, per device slot
    /// ([`CausalLm::device`]).
    device: Vec<Live>,
    /// The snapshots of the device slots' sequences, shared by the slots: a conversation comes
    /// back on any of them.
    parked: DeviceCache,
    /// The files behind `parked`.
    disk: Option<DiskTier>,
    /// The state the next request goes on from, on its way from the files.
    fetch: Option<Fetch>,
    wake: Option<Wake>,
    /// Device slots whose request ended and whose sequence has not been offered to the files.
    due: VecDeque<usize>,
    /// Whether a turn ended since [`Scheduler::persist_due`] last found nothing to write.
    turn_ended: bool,
    /// What the device could not keep, as it last said ([`DeviceDecode::resume_counters`]).
    resume: ResumeCounters,
    /// The step each device slot last ended a request at.
    ended: Vec<u64>,
    /// The request on each device slot (BAT-05); sized by [`DeviceDecode::slots`] at the first
    /// device step.
    dslots: Vec<Option<DevSlot>>,
    /// Requests started on the device slots so far.
    turns: u64,
    /// A request ended since a paused one last found no room.
    freed: bool,
    /// The device slot whose prefill chunk ran last ([`dstep::plan`]'s turns).
    last_prefill: Option<usize>,
    /// What running answers are owed for the prompt chunks between their steps.
    fair: FairReading,
    /// The device's prefill chunk.
    dchunk: usize,
    /// Rows of one device decode call at most ([`DeviceDecode::call_rows`]).
    call_rows: usize,
    /// What the shared decode calls so far taught about giving their rows to drafts.
    draft_shares: DraftShares,
    /// The device slot whose rows alone the last device call ran: a draft source that reads the
    /// device's last call drafts for no other.
    last_ran: Option<usize>,
}

/// The snapshots of device sequences.
type DeviceCache = crate::snap::PromptCache<Key, Stored>;

/// A decode row of a shared device call: its slot, the slot's request, the token to run and its
/// uniforms.
type DevRow = (usize, DevSlot, TokenId, Vec<f32>);

/// What a [`DevRow`] gave: its tokens and, for a request that chooses on the host, its logits.
type RanRow = (Vec<TokenId>, Vec<f32>);

/// A request on a device slot.
struct DevSlot {
    req: SeqRequest,
    run: Run,
    /// Its place in the order requests started in.
    turn: u64,
    /// Where its sequence is.
    place: Place,
    /// Steps it took part in.
    steps: usize,
    /// The client went away: the request ends quietly at the next step.
    cancelled: bool,
    /// Its stream drafts now ([`Scheduler::switch_drafts`]).
    drafts: bool,
}

impl DevSlot {
    /// What the step policy sees: a request that runs its positions again takes the turns of a
    /// prompt.
    fn phase(&self) -> dstep::Phase {
        match self.place.behind() {
            Some(left) => dstep::Phase::Prefill { left },
            None => self.run.phase(),
        }
    }

    /// Whether the next step may take positions the slot has not claimed yet: a prompt has all
    /// of its own from the start.
    fn needs_room(&self) -> bool {
        self.place.away().is_none() && self.phase() == dstep::Phase::Decode
    }

    /// The request's last event: finished with `r`'s reason, or failed with its error.
    fn end(&self, slot: SlotId, r: Result<FinishReason>, events: &mut Vec<Event>) {
        events.push(match r {
            Ok(reason) => {
                let mut stats = self.run.stats().clone();
                stats.steps = self.steps;
                if let Some(s) = &self.req.stream {
                    [stats.spec_verifies, stats.spec_drafted, stats.spec_accepted] = s.counts();
                    tracing::info!(
                        request = ?self.req.id,
                        generated = stats.generated,
                        verifies = stats.spec_verifies,
                        drafted = stats.spec_drafted,
                        accepted = stats.spec_accepted,
                        missed = s.missed().unwrap_or(""),
                        "device speculation"
                    );
                }
                Event::Finished {
                    request: self.req.id,
                    slot,
                    reason,
                    stats,
                }
            }
            Err(error) => Event::Failed {
                request: self.req.id,
                slot,
                error,
            },
        });
    }
}

impl fmt::Debug for Scheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scheduler")
            .field("schedule", &self.schedule.id())
            .field("steps", &self.steps)
            .field("queued", &self.queue.len())
            .field("store", &self.store)
            .finish()
    }
}

impl Scheduler {
    /// Build the scheduler for `lm` under `schedule`: the cache layout comes from the model, the
    /// KV pool is reserved through `mem` now (admission control at load).
    pub fn new(
        lm: &dyn CausalLm,
        schedule: &'static dyn LayerSchedule,
        cfg: SchedulerConfig,
        device: &Device,
        mem: Arc<dyn MemoryReservation>,
    ) -> Result<Scheduler> {
        let s = &cfg.slots;
        if s.n_slots == 0 || s.step_tokens == 0 || s.prefill_chunk == 0 || cfg.n_ctx == 0 {
            return Err(Error::InvalidInput(format!(
                "scheduler: n_slots {}, step_tokens {}, prefill_chunk {}, n_ctx {} must be > 0",
                s.n_slots, s.step_tokens, s.prefill_chunk, cfg.n_ctx
            )));
        }
        cfg.speculative.validate()?;
        let layout = lm.cache_layout(schedule)?;
        let paged = match cfg.kv_pages {
            _ if lm.device().is_some() => PagedConfig {
                page_tokens: cfg.page_tokens,
                n_pages: 1,
            },
            Some(n_pages) => PagedConfig {
                page_tokens: cfg.page_tokens,
                n_pages,
            },
            None => PagedConfig::for_sequences(
                cfg.page_tokens,
                s.n_slots,
                cfg.n_ctx,
                cfg.prompt_cache_pages,
            )?,
        };
        let store = PagedKvStore::new(
            &layout,
            paged,
            device,
            mem.as_ref(),
            &format!("{}/kv", cfg.owner),
        )?;
        let owner = format!("{}/prompt_cache", cfg.owner);
        let parked = DeviceCache::new(cfg.prompt_cache.device).with_memory(mem.clone(), owner);
        let prompt = PromptCache::new(
            cfg.prompt_cache.clone(),
            &store,
            mem,
            &format!("{}/prompt_cache", cfg.owner),
        )?;
        let slots = (0..s.n_slots).map(|_| None).collect();
        Ok(Scheduler {
            cfg,
            schedule,
            layout,
            store,
            prompt,
            slots,
            queue: VecDeque::new(),
            steps: 0,
            lost_work: lm.lost_work(),
            no_verify: false,
            device: Vec::new(),
            parked,
            disk: None,
            fetch: None,
            wake: None,
            due: VecDeque::new(),
            turn_ended: false,
            resume: ResumeCounters::default(),
            ended: Vec::new(),
            dslots: Vec::new(),
            turns: 0,
            freed: false,
            last_prefill: None,
            fair: FairReading::default(),
            dchunk: 1,
            call_rows: 1,
            draft_shares: DraftShares::default(),
            last_ran: None,
        })
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn layout(&self) -> &CacheLayout {
        &self.layout
    }

    pub fn store(&self) -> &PagedKvStore {
        &self.store
    }

    pub fn prompt_cache(&self) -> &PromptCache {
        &self.prompt
    }

    pub fn prompt_cache_mut(&mut self) -> &mut PromptCache {
        &mut self.prompt
    }

    /// Requests waiting or running.
    pub fn in_flight(&self) -> usize {
        self.queue.len()
            + self.slots.iter().flatten().count()
            + self.dslots.iter().flatten().count()
    }

    pub fn is_idle(&self) -> bool {
        self.in_flight() == 0
    }

    pub fn status(&self) -> SchedulerStatus {
        SchedulerStatus {
            steps: self.steps,
            queued: self.queue.len(),
            slots: if self.dslots.is_empty() {
                self.slots
                    .iter()
                    .enumerate()
                    .map(|(i, a)| SlotStatus {
                        slot: SlotId(i as u32),
                        request: a.as_ref().map(|a| a.request),
                        state: a.as_ref().map_or(SlotState::Idle, Active::state),
                        n_past: a.as_ref().map_or(0, |a| a.cache.n_past()),
                    })
                    .collect()
            } else {
                self.dslots
                    .iter()
                    .enumerate()
                    .map(|(i, d)| SlotStatus {
                        slot: SlotId(i as u32),
                        request: d.as_ref().map(|d| d.req.id),
                        state: d.as_ref().map_or(SlotState::Idle, |d| match d.run.phase() {
                            _ if d.place.away().is_some() => SlotState::Paused,
                            dstep::Phase::Prefill { left } => SlotState::Prefill {
                                done: d.req.prompt.len().saturating_sub(left),
                                total: d.req.prompt.len(),
                            },
                            _ => SlotState::Decode,
                        }),
                        n_past: d
                            .as_ref()
                            .and_then(|d| d.place.away())
                            .unwrap_or_else(|| self.device.get(i).map_or(0, |l| l.keys.len())),
                    })
                    .collect()
            },
            kv: self.store.usage(),
            prompt_cache: if self.dslots.is_empty() {
                self.prompt.stats()
            } else {
                self.device_stats()
            },
        }
    }

    /// The prompt cache of a device model's sequences, as `/status` and `/metrics` show it.
    fn device_stats(&self) -> PromptCacheStats {
        let stats = self.parked.stats();
        let mut refused: BTreeMap<String, u64> = stats
            .refused
            .iter()
            .map(|(why, &count)| (why.name().to_string(), count))
            .collect();
        if self.resume.refused > 0 {
            refused.insert("checkpoint".into(), self.resume.refused);
        }
        let written = self
            .disk
            .as_ref()
            .map(|tier| tier.writer.stats())
            .unwrap_or_default();
        PromptCacheStats {
            disk_hits: stats.disk_hits,
            disk_entries: self.parked.disk_len(),
            disk_bytes: Bytes(self.parked.disk_bytes() as u64),
            disk_written: Bytes(written.bytes),
            disk_written_today: Bytes(written.today),
            disk_write_errors: written.errors,
            lookups: stats.lookups,
            hits: stats.hits,
            tokens_saved: stats.tokens_saved,
            inserts: stats.saved,
            evictions: stats.evicted + self.resume.dropped,
            checkpoints_taken: stats.saved,
            checkpoints_refused: refused.values().sum(),
            entries: self.parked.len(),
            checkpoint_bytes: Bytes(self.parked.bytes() as u64),
            refused,
        }
    }

    /// The disk tier of a device model's prompt cache, when its options ask for one. Without it
    /// (another process has the directory, the disk does not answer) the model runs all the same.
    fn open_disk(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>) {
        let Some(opts) = &self.cfg.prompt_cache.disk else {
            return;
        };
        let Ok((kernels, layout)) = dev
            .lock()
            .map(|device| (device.fixed_kernels(), device.snapshot_layout()))
        else {
            return;
        };
        let Some(device) = kernels else {
            tracing::warn!("a tuner picks this device's kernels: no prompt cache on disk");
            return;
        };
        let probe = guard::catch("prompt cache probe", || {
            probe_states(lock_device(dev)?.as_mut())
        });
        let probe = match probe {
            Ok(probe) => probe,
            Err(error) => {
                tracing::error!(%error, "the prompt cache stays off the disk");
                return;
            }
        };
        let opts = DiskOpts {
            identity: format!("{}; kernels for {device}; states {probe}", opts.identity),
            ..opts.clone()
        };
        match DiskTier::open(&opts, &mut self.parked, layout) {
            Ok(tier) => self.disk = Some(tier),
            Err(error) => tracing::error!(%error, "the prompt cache stays off the disk"),
        }
    }

    fn follow_files(&mut self) {
        if let Some(tier) = &self.disk {
            tier.settle(&mut self.parked);
        }
        let head = self.queue.front().map(|request| request.id);
        self.drop_fetch(|fetch| Some(fetch.request) != head);
    }

    /// Call `wake` when a state read ahead has arrived. Without one a step that has nothing else to do
    /// waits for it.
    pub fn on_files(&mut self, wake: Wake) {
        self.wake = Some(wake);
    }

    /// Whether a step has nothing to do before a state read ahead arrives ([`Scheduler::on_files`])
    /// or a request comes or goes.
    pub fn waits_for_files(&self) -> bool {
        self.fetch
            .as_ref()
            .is_some_and(|fetch| fetch.from.is_some())
            && self.dslots.iter().all(Option::is_none)
    }

    /// Give up the state read ahead when `is` holds for it, and its memory.
    fn drop_fetch(&mut self, is: impl Fn(&Fetch) -> bool) {
        if let Some(fetch) = self.fetch.take_if(|fetch| is(fetch)) {
            fetch.file.keep(None);
        }
    }

    /// `request` has its slot: the files of dropped conversations go, evicted ones get theirs, and
    /// the state read for it is on the device.
    fn files_after_start(&mut self, request: u64) {
        if let Some(tier) = &self.disk {
            tier.drain(&mut self.parked, None);
            tier.spill(&mut self.parked);
        }
        self.drop_fetch(|fetch| fetch.request == request);
    }

    /// Whether the queue's head waits for the files it goes on from. They are read on a thread of
    /// their own while the other slots go on; what is left for the request's start is the copy to
    /// the device. `slot`: where it will run.
    fn fetches_for_next(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>, slot: usize) -> bool {
        if let Some(fetch) = &mut self.fetch {
            let busy = self.dslots.iter().any(Option::is_some);
            return !fetch.arrived(!busy && self.wake.is_none());
        }
        let Some(request) = self.queue.front() else {
            return false;
        };
        if self.disk.is_none() || !request.use_prompt_cache || request.max_tokens == 0 {
            return false;
        }
        let keys: Vec<Key> = request
            .prompt
            .iter()
            .map(|&token| Key::Tok(token))
            .collect();
        let live = &self.device[slot];
        let Ok((whole, places, kept, layout)) = guard::catch("prompt cache lookup", || {
            let mut device = lock_device(dev)?;
            device.select(slot)?;
            Ok((
                device.snapshot_point().is_some(),
                (device.align().max(1), device.window()),
                DeviceCache::live_start(device.as_ref(), &live.keys, &keys),
                device.snapshot_layout(),
            ))
        }) else {
            return false;
        };
        let ahead = self.parked.file_ahead(&keys, whole, places, kept);
        let Some((Stored::Disk(file), bytes)) = ahead else {
            return false;
        };
        let (file, request) = (file.clone(), request.id);
        let Ok(hold) = self.parked.charge(bytes) else {
            return false;
        };
        self.fetch = Fetch::start(request, file, hold, layout, self.wake.clone());
        let wait = self.wake.is_none() && self.dslots.iter().all(Option::is_none);
        self.fetch
            .as_mut()
            .is_some_and(|fetch| !fetch.arrived(wait))
    }

    /// Queue one sequence of the device or one snapshot in memory that no file covers for its
    /// file; `false`: nothing is left to write, or it cannot be written now. The copy out of the
    /// device is made here, the file is another thread's work.
    fn persist_next(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>) -> bool {
        let Some(tier) = &self.disk else {
            return false;
        };
        tier.settle(&mut self.parked);
        let mut failed = false;
        for (index, live) in self.device.iter_mut().enumerate() {
            match persist_slot(tier, dev, index, live, &mut self.parked, Occasion::Leaving) {
                Persisted::Queued => return true,
                Persisted::Nothing => {}
                Persisted::Failed => failed = true,
            }
        }
        let queued = tier.persist_parked(&mut self.parked, Occasion::Leaving);
        if failed && !queued {
            tier.pause();
        }
        queued
    }

    /// A turn that ended goes to its file when it brought enough new positions
    /// ([`Occasion::TurnEnded`]), also while other requests run: the copy out of the
    /// device of one sequence per call, and only while nothing else is being written, so that the
    /// copies never pile up. `false`: there was none, or it has to wait.
    pub fn persist_ended(&mut self, lm: &dyn CausalLm) -> bool {
        lm.device().is_some_and(|dev| self.persist_due(dev))
    }

    fn persist_due(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>) -> bool {
        let Some(tier) = &self.disk else {
            self.due.clear();
            return false;
        };
        if !self.turn_ended || !tier.ready() {
            return false;
        }
        tier.settle(&mut self.parked);
        while let Some(slot) = self.due.pop_front() {
            let Some(live) = self
                .device
                .get_mut(slot)
                .filter(|_| self.dslots[slot].is_none())
            else {
                continue;
            };
            match persist_slot(tier, dev, slot, live, &mut self.parked, Occasion::TurnEnded) {
                Persisted::Queued => return true,
                Persisted::Nothing => {}
                Persisted::Failed => {
                    self.due.push_back(slot);
                    tier.pause();
                    return false;
                }
            }
        }
        self.turn_ended = tier.persist_parked(&mut self.parked, Occasion::TurnEnded);
        self.turn_ended
    }

    /// The model goes away: write every conversation no file covers, one after the other, and
    /// start no new one after `limit`. Returns when the files are written; how many there were.
    pub fn persist_all(&mut self, lm: &dyn CausalLm, limit: Duration) -> usize {
        let start = Instant::now();
        let mut count = 0;
        let (Some(tier), Some(dev)) = (&self.disk, lm.device()) else {
            return count;
        };
        tier.writer.wait();
        tier.resume();
        while start.elapsed() < limit && self.persist_next(dev) {
            count += 1;
            if let Some(tier) = &self.disk {
                tier.writer.wait();
            }
        }
        count
    }

    /// Drop every cached prefix (the OS is short of memory); how many there were. The sequences
    /// on the device's own slots stay, and so do the files.
    pub fn drop_prompt_cache(&mut self) -> usize {
        self.drop_fetch(|_| true);
        let count = self.prompt.len() + self.parked.drop_snapshots();
        self.prompt.clear();
        count
    }

    /// Queue a request. `Err` (nothing queued) for an empty prompt, a prompt longer than `n_ctx`,
    /// or a full queue (`Busy`).
    pub fn submit(&mut self, req: SeqRequest) -> Result<()> {
        if req.prompt.is_empty() {
            return Err(Error::InvalidInput("empty prompt".into()));
        }
        if req.prompt.len() > self.cfg.n_ctx {
            return Err(Error::InvalidInput(format!(
                "prompt of {} tokens exceeds the context size {}",
                req.prompt.len(),
                self.cfg.n_ctx
            )));
        }
        if self.queue.len() >= self.cfg.max_queue {
            return Err(Error::Busy(format!(
                "{} requests already queued",
                self.queue.len()
            )));
        }
        self.queue.push_back(req);
        Ok(())
    }

    /// Drop a queued or running request (client went away). Its slot, pages and lease are
    /// released; no event is emitted. `false` when the id is unknown.
    pub fn cancel(&mut self, request: u64) -> bool {
        if let Some(i) = self.queue.iter().position(|r| r.id == request) {
            self.queue.remove(i);
            self.drop_fetch(|fetch| fetch.request == request);
            return true;
        }
        for s in &mut self.slots {
            if s.as_ref().is_some_and(|a| a.request == request) {
                *s = None;
                return true;
            }
        }
        for d in self.dslots.iter_mut().flatten() {
            if d.req.id == request && !d.cancelled {
                d.cancelled = true;
                return true;
            }
        }
        false
    }

    /// Steps until nothing is queued or running, at most `max_steps`.
    pub fn run_until_idle(
        &mut self,
        lm: &dyn CausalLm,
        max_steps: usize,
    ) -> Result<Vec<StepReport>> {
        let mut out = Vec::new();
        while !self.is_idle() {
            if out.len() >= max_steps {
                return Err(Error::Timeout(format!(
                    "scheduler not idle after {max_steps} steps"
                )));
            }
            out.push(self.step(lm)?);
        }
        Ok(out)
    }

    fn admit(&mut self, events: &mut Vec<Event>) {
        for i in 0..self.slots.len() {
            if self.slots[i].is_some() {
                continue;
            }
            let Some(req) = self.queue.pop_front() else {
                return;
            };
            let slot = SlotId(i as u32);
            let mut stats = SeqStats {
                prompt_tokens: req.prompt.len(),
                ..Default::default()
            };
            let looked_up = if req.use_prompt_cache && self.prompt.config().enabled {
                self.prompt.lookup(
                    &keyed(&req.prompt, &req.media),
                    &self.store,
                    &self.layout,
                    self.cfg.n_ctx,
                )
            } else {
                Ok(None)
            };
            let looked_up = looked_up.map(|h| {
                h.filter(|hit| {
                    let r = hit.reused;
                    !req.media
                        .iter()
                        .any(|m| m.at < r && r < m.at + m.media.n_tokens)
                })
            });
            let cache = match looked_up {
                Ok(Some(hit)) => {
                    stats.cached_tokens = hit.reused;
                    stats.restored_checkpoint = hit.checkpoint;
                    Ok(hit.cache)
                }
                Ok(None) => PagedSequenceCache::new(&self.store, &self.layout, self.cfg.n_ctx),
                Err(e) => Err(e),
            };
            let cache = match cache {
                Ok(c) => c,
                Err(error) => {
                    events.push(Event::Failed {
                        request: req.id,
                        slot,
                        error,
                    });
                    continue;
                }
            };
            let done = cache.n_past();
            let spec = match req.drafter {
                Some(d)
                    if self.cfg.speculative.enabled && req.adapter.is_none() && !self.no_verify =>
                {
                    Some(SpecSlot {
                        drafter: d,
                        gate: SpecGate::new(self.cfg.speculative.clone()),
                        device: None,
                    })
                }
                _ => None,
            };
            let active = Active {
                request: req.id,
                prompt: req.prompt,
                max_tokens: req.max_tokens,
                selector: req.selector,
                adapter: req.adapter,
                _lease: req.lease,
                use_prompt_cache: req.use_prompt_cache,
                fast: req.fast,
                cache,
                phase: Phase::Prefill,
                prompt_done: done,
                pending: None,
                generated: Vec::new(),
                checkpoints: Vec::new(),
                last_checkpoint: done,
                stats,
                spec,
                media: req.media,
            };
            if active.max_tokens == 0 {
                self.finish(active, slot, FinishReason::Length, events);
            } else {
                self.slots[i] = Some(active);
            }
        }
    }

    fn pending(&self) -> Vec<Pending> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, a)| {
                a.as_ref().map(|a| Pending {
                    slot: SlotId(i as u32),
                    prefill_left: match a.phase {
                        Phase::Prefill => a.prompt.len() - a.prompt_done,
                        Phase::Decode => 0,
                    },
                    prefill_done: a.prompt_done,
                })
            })
            .collect()
    }

    /// Whether `need` fits `free` (per cache slot).
    fn fits(need: &[(usize, usize)], free: &[Option<usize>]) -> bool {
        need.iter()
            .all(|&(s, n)| free.get(s).copied().flatten().is_some_and(|f| f >= n))
    }

    /// Keep the planned items whose pages fit, evicting prompt-cache entries first; the others
    /// finish with `length`.
    fn admit_pages(&mut self, plan: Vec<Planned>, events: &mut Vec<Event>) -> Vec<Planned> {
        let mut kept = Vec::with_capacity(plan.len());
        let mut promised = vec![0usize; self.layout.n_slots()];
        for p in plan {
            let i = p.slot.0 as usize;
            while let Some(a) = self.slots[i].as_ref() {
                let need = a.cache.pages_needed(p.n_tokens);
                let free: Vec<Option<usize>> = self
                    .store
                    .free_pages()
                    .into_iter()
                    .zip(&promised)
                    .map(|(f, &u)| f.map(|f| f.saturating_sub(u)))
                    .collect();
                if Self::fits(&need, &free) {
                    for (s, n) in need {
                        promised[s] += n;
                    }
                    kept.push(p);
                    break;
                }
                if !self.prompt.evict_one() {
                    if let Some(mut a) = self.slots[i].take() {
                        a.stats.kv_exhausted = true;
                        self.finish(a, p.slot, FinishReason::Length, events);
                    }
                    break;
                }
            }
        }
        kept
    }

    /// A model with its own device sequences ([`CausalLm::device`], BAT-05): one request per
    /// device slot ([`DeviceDecode::slots`]), admitted FIFO; each step runs the decode rounds of
    /// every decoding slot, then one prefill chunk of one slot, as [`dstep::plan`] orders them
    /// (prompts take turns). A request makes the device calls of its solo run in order
    /// ([`crate::device::Run`]), so its tokens do not depend on the others; it emits its tokens,
    /// then `Finished` or `Failed`. One slot: requests run one after the other, as before.
    fn device_step(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>) -> StepReport {
        let mut events = Vec::new();
        let mut planned = Vec::new();
        if self.dslots.is_empty() {
            let (n, chunk, rows) = dev
                .lock()
                .map(|mut d| {
                    let (slots, chunk) = (d.slots().max(1), d.chunk().max(1));
                    (0..slots).for_each(|slot| d.set_idle(slot, true));
                    (slots, chunk, d.call_rows().max(1))
                })
                .unwrap_or((1, 1, 1));
            self.call_rows = rows;
            self.dslots = (0..n).map(|_| None).collect();
            self.ended = vec![0; n];
            self.parked.opts.share_prefix &= n == 1;
            self.open_disk(dev);
            self.dchunk = chunk;
        }
        while self.device.len() < self.dslots.len() {
            self.device.push(Live {
                keys: Vec::new(),
                cache: DeviceCache::new(self.parked.opts),
                disk: None,
            });
        }
        for i in 0..self.dslots.len() {
            if let Some(mut d) = self.dslots[i].take_if(|d| d.cancelled) {
                if !matches!(d.place, Place::Device) {
                    self.empty_slot(dev, i);
                    continue;
                }
                let _ = dev_round(dev, i, &mut d, &mut self.device[i], &mut Vec::new(), true);
                self.release(dev, i);
            }
        }
        self.persist_due(dev);
        self.follow_files();
        self.resume_paused(dev, &mut events);
        self.make_room(dev, &mut events);
        while self.may_start()
            && let Some(i) = self.slot_for_next(dev)
        {
            let i = self.start_from_others(dev, i);
            let room = self.room_for_next(dev, i);
            if matches!(room, Ok(false)) {
                break;
            }
            if dev.is_poisoned() {
                break;
            }
            let Some(mut req) = self.queue.pop_front() else {
                break;
            };
            let slot = SlotId(i as u32);
            if let Err(error) = room {
                forget_slot(dev, i, &mut self.device[i], error.kind());
                events.push(Event::Failed {
                    request: req.id,
                    slot,
                    error,
                });
                continue;
            }
            if req.max_tokens == 0 {
                planned.push(Planned {
                    slot,
                    n_tokens: req.prompt.len(),
                    is_prefill: true,
                });
                events.push(Event::Finished {
                    request: req.id,
                    slot,
                    reason: FinishReason::Length,
                    stats: SeqStats {
                        prompt_tokens: req.prompt.len(),
                        steps: 1,
                        ..SeqStats::default()
                    },
                });
                continue;
            }
            let live = &mut self.device[i];
            live.cache.swap_store(&mut self.parked);
            let r = guard::catch("device request", || {
                let mut d = lock_device(dev)?;
                d.select(i)?;
                let mut job = Job {
                    request: req.id,
                    slot,
                    prompt: &req.prompt,
                    media: &[],
                    max_tokens: req.max_tokens,
                    use_cache: req.use_prompt_cache,
                    selector: req.selector.as_mut(),
                    stream: None,
                    cancelled: &|| false,
                    emit: &mut |_| {},
                };
                let run = Run::start(d.as_mut(), None, live, &mut job)?;
                d.will_draft(false);
                Ok(run)
            });
            live.cache.swap_store(&mut self.parked);
            self.files_after_start(req.id);
            match r {
                Ok(run) => {
                    self.turns += 1;
                    self.dslots[i] = Some(DevSlot {
                        req,
                        run,
                        turn: self.turns,
                        place: Place::Device,
                        steps: 0,
                        cancelled: false,
                        drafts: false,
                    });
                }
                Err(error) => {
                    forget_slot(dev, i, &mut self.device[i], error.kind());
                    self.release(dev, i);
                    events.push(Event::Failed {
                        request: req.id,
                        slot,
                        error,
                    });
                }
            }
        }
        self.switch_drafts(dev);
        let views: Vec<SlotView> = self
            .dslots
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                let d = d.as_ref().filter(|d| d.place.away().is_none());
                d.map(|d| SlotView {
                    slot: i,
                    phase: d.phase(),
                    want: 0,
                })
            })
            .collect();
        let plan = dstep::plan(&views, self.call_rows, self.last_prefill).unwrap_or_default();
        let mut order: Vec<usize> = Vec::new();
        let writing = Instant::now();
        for call in &plan.calls {
            let slots: Vec<usize> = call.iter().map(|&(s, _)| s).collect();
            if self.dslots.len() > 1 {
                order.extend(self.device_rows(dev, &slots, &mut planned, &mut events));
            } else {
                order.extend(slots);
            }
        }
        let wrote = (!plan.calls.is_empty()).then(|| writing.elapsed());
        if let Some(p) = plan.prefill
            && self.fair.may_read(wrote)
        {
            order.push(p);
            self.last_prefill = Some(p);
        }
        for i in order {
            let Some(mut d) = self.dslots[i].take() else {
                continue;
            };
            let slot = SlotId(i as u32);
            d.steps += 1;
            let reading = matches!(d.phase(), dstep::Phase::Prefill { .. });
            let start = Instant::now();
            planned.push(match d.phase() {
                dstep::Phase::Prefill { left } => Planned {
                    slot,
                    n_tokens: left.min(self.dchunk),
                    is_prefill: true,
                },
                _ => Planned {
                    slot,
                    n_tokens: 1,
                    is_prefill: false,
                },
            });
            self.last_ran = Some(i);
            let live = &mut self.device[i];
            let r = if d.place.behind().is_some() {
                catch_up(dev, i, &mut d, live).map(|()| None)
            } else {
                dev_round(dev, i, &mut d, live, &mut events, false)
            };
            if reading {
                self.fair.read(start.elapsed());
            } else {
                self.fair.wrote(start.elapsed());
            }
            let end = match r {
                Ok(None) => {
                    self.dslots[i] = Some(d);
                    continue;
                }
                Ok(Some(reason)) => Ok(reason),
                Err(error) => Err(error),
            };
            if let Err(error) = &end {
                forget_slot(dev, i, &mut self.device[i], error.kind());
            }
            d.end(slot, end, &mut events);
            self.release(dev, i);
        }
        if let Ok(device) = dev.lock() {
            self.resume = device.resume_counters();
        }
        StepReport {
            step: self.steps,
            planned,
            events,
            isolated: false,
            device_lost: None,
        }
    }

    /// The device slot the queue's head runs on (`None`: nothing waits, or every slot is taken):
    /// the free one whose sequence it can go on from the furthest, else one that holds nothing,
    /// else the one whose last request ended first.
    fn slot_for_next(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>) -> Option<usize> {
        let prompt = &self.queue.front()?.prompt;
        let free: Vec<usize> = (0..self.dslots.len())
            .filter(|&i| self.dslots[i].is_none())
            .collect();
        if free.len() < 2 {
            return free.first().copied();
        }
        if let Ok(mut device) = dev.lock() {
            for &i in &free {
                if device.select(i).is_ok() {
                    self.device[i].keys.truncate(device.pos());
                }
            }
        }
        let keys: Vec<Key> = prompt.iter().map(|&token| Key::Tok(token)).collect();
        free.into_iter().min_by_key(|&i| {
            let live = &self.device[i];
            let shared = live.cache.live_shared(&live.keys, &keys);
            let ended = if live.keys.is_empty() {
                0
            } else {
                self.ended[i]
            };
            (std::cmp::Reverse(shared), ended)
        })
    }

    /// Before the queue's head runs on the free device slot `slot`: when another free slot holds more
    /// of the beginning of its prompt than `slot` and the snapshots do, that part is copied to the
    /// snapshots ([`PromptCache::lend`]). Slots with a request are left alone. The slot to run on:
    /// `slot`, or the other one when its copy is refused and the prompt loses nothing of what that
    /// sequence can go on from.
    ///
    /// [`PromptCache::lend`]: crate::snap::PromptCache::lend
    fn start_from_others(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>, slot: usize) -> usize {
        let opts = self.parked.opts;
        let Some(request) = self
            .queue
            .front()
            .filter(|r| r.use_prompt_cache && r.max_tokens > 0)
            .filter(|_| !opts.share_prefix && opts.slots > 0)
        else {
            return slot;
        };
        let keys: Vec<Key> = request
            .prompt
            .iter()
            .map(|&token| Key::Tok(token))
            .collect();
        let live = &self.device[slot];
        if live.cache.live_shared(&live.keys, &keys) > 0 {
            return slot;
        }
        let others: Vec<usize> = (0..self.dslots.len())
            .filter(|&i| i != slot && self.dslots[i].is_none())
            .collect();
        let chosen = guard::catch("device request", || {
            let mut device = lock_device(dev)?;
            device.select(slot)?;
            let here = DeviceCache::live_start(device.as_ref(), &self.device[slot].keys, &keys)
                .max(self.parked.stored_start(device.as_ref(), &keys));
            let mut best = (here + crate::snap::MIN_GAIN).max(opts.min_tokens.saturating_sub(1));
            let mut from = None;
            for other in others {
                device.select(other)?;
                let at = DeviceCache::live_start(device.as_ref(), &self.device[other].keys, &keys);
                if at > best {
                    (best, from) = (at, Some(other));
                }
            }
            let Some(from) = from else {
                return Ok(slot);
            };
            device.select(from)?;
            let live = &mut self.device[from];
            live.cache.swap_store(&mut self.parked);
            let lent = live.cache.lend(device.as_mut(), &live.keys, best);
            live.cache.swap_store(&mut self.parked);
            let all = device.snapshot_point() == Some(best);
            Ok(if lent || !all { slot } else { from })
        });
        chosen.unwrap_or(slot)
    }

    /// Whether device slot `slot` has room for the prompt of the queue's head and its first token
    /// ([`DeviceDecode::claim`]); the slot is then the request's. `false`: it waits until a running
    /// request ends, or for its state from the files.
    fn room_for_next(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>, slot: usize) -> Result<bool> {
        if self.fetches_for_next(dev, slot) {
            return Ok(false);
        }
        let Some(request) = self.queue.front().filter(|r| r.max_tokens > 0) else {
            return Ok(true);
        };
        guard::catch("device request", || {
            let mut device = lock_device(dev)?;
            device.select(slot)?;
            device.set_idle(slot, false);
            let room = device.claim(request.prompt.len() + 1);
            if !matches!(room, Ok(true)) {
                device.set_idle(slot, true);
            }
            room
        })
    }

    /// Device slot `slot` has no request any more: its sequence waits for the next turn of its
    /// conversation, and the device may drop it for another slot.
    fn release(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>, slot: usize) {
        self.ended[slot] = self.steps;
        self.freed = true;
        self.turn_ended = true;
        if let Some(tier) = &self.disk {
            tier.resume();
        }
        if !self.due.contains(&slot) {
            self.due.push_back(slot);
        }
        if let Ok(mut device) = dev.lock() {
            device.set_idle(slot, true);
        }
    }

    /// The device was lost to a panic: ends every request still here (the running ones failed,
    /// the queued ones never started: `Busy`, worth a retry) and forgets the slots.
    fn device_gone(&mut self, report: &mut StepReport) {
        let cause = report
            .events
            .iter()
            .find_map(|event| match event {
                Event::Failed { error, .. } => Some(error.to_string()),
                _ => None,
            })
            .unwrap_or_else(|| "a cancelled request panicked".into());
        for (index, active) in self.dslots.drain(..).enumerate() {
            if let Some(active) = active.filter(|active| !active.cancelled) {
                let error = Error::Internal(format!("the model's device was lost: {cause}"));
                active.end(SlotId(index as u32), Err(error), &mut report.events);
            }
        }
        for request in self.queue.drain(..) {
            report.events.push(Event::Failed {
                request: request.id,
                slot: SlotId(0),
                error: Error::Busy("the model is being loaded again; retry".into()),
            });
        }
        self.device.clear();
        self.due.clear();
        self.last_prefill = None;
        report.device_lost = Some(cause);
    }

    /// BAT-05: the decode rows of device slots `slots` as one call
    /// ([`DeviceDecode::verify_many`]): each request books what its last row chose and names
    /// the token it runs next ([`Run::book_row`]); then the call runs every row and each request
    /// takes its row's choice ([`Run::ran_row`]), or its logits to choose on here
    /// ([`Run::ran_logits`]). A request is the same alone or with others: its rows are one-row
    /// calls either way. The slots whose next round is not one device row (a request alone with
    /// its draft stream) are returned, for their own round.
    fn device_rows(
        &mut self,
        dev: &Mutex<Box<dyn DeviceDecode>>,
        slots: &[usize],
        planned: &mut Vec<Planned>,
        events: &mut Vec<Event>,
    ) -> Vec<usize> {
        self.dslots
            .par_iter_mut()
            .enumerate()
            .filter(|(i, _)| slots.contains(i))
            .filter_map(|(_, d)| d.as_mut())
            .for_each(|d| d.run.choose(d.req.selector.as_mut()));
        let mut own = Vec::new();
        let mut rows: Vec<DevRow> = Vec::new();
        for &i in slots {
            let Some(mut d) = self.dslots[i].take() else {
                continue;
            };
            let drafts = d.drafts && self.last_ran == Some(i) && !d.run.needs_logits();
            if !d.run.row_decode() || (slots.len() == 1 && drafts) {
                self.dslots[i] = Some(d);
                own.push(i);
                continue;
            }
            let slot = SlotId(i as u32);
            d.steps += 1;
            planned.push(Planned {
                slot,
                n_tokens: 1,
                is_prefill: false,
            });
            let live = &mut self.device[i];
            let r = guard::catch("device request", || {
                let mut device = lock_device(dev)?;
                device.select(i)?;
                let mut emit = |e: Event| events.push(e);
                let h = Hooks {
                    media: &[],
                    selector: d.req.selector.as_mut(),
                    stream: None,
                    cancelled: &|| false,
                    emit: &mut emit,
                };
                d.run.book_row(device.as_mut(), live, h)
            });
            match r {
                Ok(RowStep::Run { last, uniforms }) => rows.push((i, d, last, uniforms)),
                Ok(RowStep::End(reason)) => {
                    d.end(slot, Ok(reason), events);
                    self.release(dev, i);
                }
                Err(error) => {
                    forget_slot(dev, i, &mut self.device[i], error.kind());
                    d.end(slot, Err(error), events);
                    self.release(dev, i);
                }
            }
        }
        if rows.is_empty() {
            return own;
        }
        let r = guard::catch("device rows", || {
            let mut device = lock_device(dev)?;
            self.last_ran = (rows.len() == 1).then_some(rows[0].0);
            let rounded = rows.iter().all(|row| row.1.req.fast);
            shared_rows(
                device.as_mut(),
                &mut rows,
                self.draft_shares.of(rounded),
                self.call_rows,
            )
        });
        match r {
            Ok(out) => {
                for ((i, mut d, _, _), (tokens, logits)) in rows.into_iter().zip(out) {
                    if d.run.needs_logits() {
                        d.run.ran_logits(logits);
                    } else {
                        d.run.ran_rows(tokens);
                    }
                    self.dslots[i] = Some(d);
                }
            }
            Err(error) => {
                let (msg, kind) = (error.to_string(), error.kind());
                let mut first = Some(error);
                for (i, mut d, _, _) in rows {
                    if let Ok(mut device) = dev.lock()
                        && device.select(i).is_ok()
                    {
                        d.run.row_failed(device.as_mut(), &mut self.device[i]);
                    }
                    forget_slot(dev, i, &mut self.device[i], kind);
                    self.release(dev, i);
                    let error = first
                        .take()
                        .unwrap_or_else(|| Error::Internal(format!("a shared device call: {msg}")));
                    events.push(Event::Failed {
                        request: d.req.id,
                        slot: SlotId(i as u32),
                        error,
                    });
                }
            }
        }
        own
    }

    /// Requests start or stop drafting as the number of requests on the device asks
    /// ([`DeviceStream::drafts_among`]); the device keeps a draft source's state only for those that
    /// do.
    fn switch_drafts(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>) {
        let active = self.dslots.iter().flatten().count();
        for (i, slot) in self.dslots.iter_mut().enumerate() {
            let Some(d) = slot.as_mut().filter(|d| d.place.away().is_none()) else {
                continue;
            };
            let stream = d.req.stream.as_ref();
            let drafts = stream.is_some_and(|stream| stream.drafts_among(active));
            if d.drafts != drafts
                && let Ok(mut device) = dev.lock()
                && device.select(i).is_ok()
            {
                device.will_draft(drafts);
                d.drafts = drafts;
            }
        }
    }

    /// Run one step. `Err` only for a broken scheduler invariant; request-level failures are
    /// [`Event::Failed`].
    pub fn step(&mut self, lm: &dyn CausalLm) -> Result<StepReport> {
        self.steps += 1;
        if let Some(dev) = lm.device() {
            let mut report = self.device_step(dev);
            if dev.is_poisoned() {
                self.device_gone(&mut report);
            }
            return Ok(report);
        }
        let mut report = self.batched_step(lm)?;
        let lost = lm.lost_work();
        if lost != std::mem::replace(&mut self.lost_work, lost) {
            self.work_lost(&mut report);
        }
        Ok(report)
    }

    /// The device lost work of this step or of one since the last: no cache can be trusted. Fails
    /// every request on a slot and the ones this step answered, and forgets the cached prefixes.
    /// Queued requests start afresh.
    fn work_lost(&mut self, report: &mut StepReport) {
        self.drop_prompt_cache();
        let mut failed: Vec<(u64, SlotId)> = Vec::new();
        report.events.retain(|event| {
            let (request, slot) = match event {
                Event::Failed { .. } => return true,
                Event::Token { request, slot, .. } | Event::Finished { request, slot, .. } => {
                    (*request, *slot)
                }
            };
            failed.push((request, slot));
            false
        });
        for (index, active) in self.slots.iter_mut().enumerate() {
            failed.extend(active.take().map(|a| (a.request, SlotId(index as u32))));
        }
        failed.sort_unstable_by_key(|(request, _)| *request);
        failed.dedup_by_key(|(request, _)| *request);
        failed.retain(|(request, _)| report.events.iter().all(|e| e.request() != *request));
        report
            .events
            .extend(failed.into_iter().map(|(request, slot)| Event::Failed {
                request,
                slot,
                error: Error::Internal("the device lost work of this request; try again".into()),
            }));
    }

    fn batched_step(&mut self, lm: &dyn CausalLm) -> Result<StepReport> {
        let mut events = Vec::new();
        self.admit(&mut events);
        let mut plan = plan_step(&self.cfg.slots, &self.pending());
        for p in plan.iter_mut().filter(|p| p.is_prefill) {
            if let Some(a) = self.slots[p.slot.0 as usize].as_ref() {
                p.n_tokens = a.whole_runs(p.n_tokens);
            }
        }
        plan.retain(|p| p.n_tokens > 0);
        let plan = self.admit_pages(plan, &mut events);
        let mut report = StepReport {
            step: self.steps,
            planned: plan.clone(),
            events: Vec::new(),
            isolated: false,
            device_lost: None,
        };
        if plan.is_empty() {
            report.events = events;
            return Ok(report);
        }
        if let [p] = plan[..]
            && !p.is_prefill
            && !self.no_verify
            && let Some(a) = self.slots[p.slot.0 as usize].take()
        {
            match self.spec_step(lm, p, a, &mut events) {
                None => {
                    report.events = events;
                    return Ok(report);
                }
                Some(a) => self.slots[p.slot.0 as usize] = Some(a),
            }
        }
        let mut work: Vec<(Planned, Active)> = Vec::with_capacity(plan.len());
        for p in &plan {
            match self.slots[p.slot.0 as usize].take() {
                Some(a) => work.push((*p, a)),
                None => {
                    return Err(Error::Internal(format!(
                        "planned slot {} is empty",
                        p.slot.0
                    )));
                }
            }
        }
        let decoding = work.iter().take_while(|(p, _)| !p.is_prefill).count();
        let (rows, chunks) = work.split_at_mut(decoding);
        let mut results = Vec::with_capacity(plan.len());
        if !rows.is_empty() && rows.iter().all(|(_, a)| a.fast) {
            results = self.forward_all(lm, rows, &mut report.isolated);
        } else {
            for chunk in rows.chunks_mut(EXACT_ROWS) {
                results.extend(self.forward_all(lm, chunk, &mut report.isolated));
            }
        }
        for chunk in chunks.chunks_mut(1) {
            results.extend(self.forward_all(lm, chunk, &mut report.isolated));
        }
        let choices = grouped_choices(rows, results);
        for ((p, mut a), res) in work.into_iter().zip(choices) {
            a.stats.steps += 1;
            match res {
                Ok(choice) => self.after_forward(p, a, choice, &mut events),
                Err(e) if e.kind() == ErrorKind::OutOfMemory => {
                    a.stats.kv_exhausted = true;
                    self.finish(a, p.slot, FinishReason::Length, &mut events);
                }
                Err(error) => events.push(Event::Failed {
                    request: a.request,
                    slot: p.slot,
                    error,
                }),
            }
        }
        report.events = events;
        Ok(report)
    }

    /// One forward of `work`, or one forward per sequence after a batch failure. One result per
    /// work item: the `[1, vocab]` logits of its last token.
    fn forward_all(
        &self,
        lm: &dyn CausalLm,
        work: &mut [(Planned, Active)],
        isolated: &mut bool,
    ) -> Vec<Result<Tensor<2>>> {
        let snaps: Vec<_> = work.iter().map(|(_, a)| a.cache.snapshot()).collect();
        let err = match self.forward_some(lm, work) {
            Ok(l) => return l.into_iter().map(Ok).collect(),
            Err(e) => e,
        };
        for ((_, a), s) in work.iter_mut().zip(&snaps) {
            a.cache.rollback(s);
        }
        if work.len() == 1 {
            return vec![Err(err)];
        }
        *isolated = true;
        let mut out = Vec::with_capacity(work.len());
        for (i, s) in snaps.iter().enumerate() {
            let r = self
                .forward_some(lm, &mut work[i..=i])
                .and_then(|mut l| l.pop().ok_or_else(|| Error::Internal("no logits".into())));
            if r.is_err() {
                work[i].1.cache.rollback(s);
            }
            out.push(r);
        }
        out
    }

    fn forward_some(
        &self,
        lm: &dyn CausalLm,
        work: &mut [(Planned, Active)],
    ) -> Result<Vec<Tensor<2>>> {
        let batch = ForwardBatch {
            seqs: work
                .iter()
                .map(|(p, a)| SeqChunk {
                    tokens: a.chunk_tokens(p),
                    pos0: a.cache.n_past(),
                    all_logits: false,
                    adapter: a.adapter.clone(),
                    media: a.chunk_media(p),
                })
                .collect(),
        };
        if let Some((p, _)) = work
            .iter()
            .zip(&batch.seqs)
            .find(|(_, s)| s.tokens.is_empty())
            .map(|(w, _)| w)
        {
            return Err(Error::Internal(format!(
                "slot {} planned with no tokens",
                p.slot.0
            )));
        }
        let expect: Vec<usize> = batch.seqs.iter().map(|s| s.pos0 + s.tokens.len()).collect();
        let schedule = self.schedule;
        let out = guard::catch("scheduler step", || {
            let mut caches: Vec<&mut dyn SequenceCache> = work
                .iter_mut()
                .map(|(_, a)| &mut a.cache as &mut dyn SequenceCache)
                .collect();
            let mut ctx = ForwardCtx {
                schedule,
                tap: None,
            };
            lm.forward(&batch, &mut caches, &mut ctx)
        })?;
        if out.logits.len() != work.len() {
            return Err(Error::Internal(format!(
                "model returned {} logits for {} sequences",
                out.logits.len(),
                work.len()
            )));
        }
        let mut res = Vec::with_capacity(work.len());
        for (((p, a), l), want) in work.iter().zip(out.logits).zip(expect) {
            if a.cache.n_past() != want {
                return Err(Error::Internal(format!(
                    "slot {}: cache at {} after the forward, expected {want}",
                    p.slot.0,
                    a.cache.n_past()
                )));
            }
            let [rows, vocab] = l.dims();
            if rows == 0 || vocab == 0 {
                return Err(Error::Internal(format!(
                    "slot {}: logits {:?}",
                    p.slot.0,
                    l.dims()
                )));
            }
            res.push(l.slice([rows - 1..rows, 0..vocab]));
        }
        Ok(res)
    }

    /// A speculative decode step of `a` (planned alone). `Some(a)` back: nothing was drafted (or
    /// the verify is unavailable), run the plain step; `None`: the step ran, events pushed.
    fn spec_step(
        &mut self,
        lm: &dyn CausalLm,
        p: Planned,
        mut a: Active,
        events: &mut Vec<Event>,
    ) -> Option<Active> {
        let generated = a.generated.len();
        let n_past = a.cache.n_past();
        let (Some(pending), Some(spec)) = (a.pending, a.spec.as_mut()) else {
            return Some(a);
        };
        if !spec.gate.open(generated) {
            return Some(a);
        }
        let mut k = spec
            .gate
            .config()
            .max_draft
            .min(a.max_tokens.saturating_sub(generated + 1))
            .min(self.cfg.n_ctx.saturating_sub(n_past + 1));
        while k > 0 && !Self::fits(&a.cache.pages_needed(k + 1), &self.store.free_pages()) {
            k -= 1;
        }
        if k == 0 {
            return Some(a);
        }
        let mut history = Vec::with_capacity(a.prompt.len() + generated);
        history.extend_from_slice(&a.prompt);
        history.extend_from_slice(&a.generated);
        let drafts = match guard::catch("drafter", || spec.drafter.propose(&history, k)) {
            Ok(mut d) => {
                d.truncate(k);
                d
            }
            Err(e) => {
                tracing::debug!(%e, "drafter failed; plain decode for this request");
                a.spec = None;
                return Some(a);
            }
        };
        if drafts.is_empty() {
            return Some(a);
        }
        let mut input = Vec::with_capacity(drafts.len() + 1);
        input.push(pending);
        input.extend_from_slice(&drafts);
        let snap = a.cache.snapshot();
        let schedule = self.schedule;
        let cache = &mut a.cache;
        let verified = guard::catch("speculative verify", || {
            let mut ctx = ForwardCtx {
                schedule,
                tap: None,
            };
            lm.forward_verify(&input, cache, &mut ctx)
        });
        let v = match verified {
            Ok(v) => v,
            Err(e) => {
                a.cache.rollback(&snap);
                if e.kind() == ErrorKind::Unsupported {
                    self.no_verify = true;
                } else {
                    tracing::warn!(%e, "speculative verify failed; plain decode for this request");
                }
                a.spec = None;
                return Some(a);
            }
        };
        a.stats.steps += 1;
        a.pending = None;
        let [rows, vocab] = v.logits.dims();
        let host: Option<Vec<f32>> = if rows == input.len() {
            v.logits
                .clone()
                .into_data()
                .try_into_vec_as::<f32>()
                .ok()
                .filter(|h| h.len() == rows * vocab)
        } else {
            None
        };
        if host.is_none() && rows != input.len() {
            a.cache.rollback(&snap);
            events.push(Event::Failed {
                request: a.request,
                slot: p.slot,
                error: Error::Internal(format!(
                    "verify returned {rows} rows for {} tokens",
                    input.len()
                )),
            });
            return None;
        }
        let slot = p.slot;
        let mut matched = 0;
        let mut kept = 0;
        let mut end: Option<FinishReason> = None;
        let mut emitted: Vec<(TokenId, Option<f32>)> = Vec::new();
        for j in 0..input.len() {
            kept = j + 1;
            let selector = &mut a.selector;
            let row_host = host.as_ref().map(|h| &h[j * vocab..(j + 1) * vocab]);
            let outcome = guard::catch("token selection", || {
                if let Some(r) = row_host
                    && let Some(o) = selector.select_host(slot, r)
                {
                    return o;
                }
                selector.select(slot, v.logits.clone().slice([j..j + 1, 0..vocab]))
            });
            let (id, logprob, last) = match outcome {
                Ok(SelectOutcome::Token { id, logprob }) => (id, logprob, false),
                Ok(SelectOutcome::Last { id, logprob }) => (id, logprob, true),
                Ok(SelectOutcome::Stop) => {
                    end = Some(FinishReason::Stop);
                    break;
                }
                Err(error) => {
                    a.cache.rollback(&snap);
                    for (id, logprob) in emitted {
                        events.push(Event::Token {
                            request: a.request,
                            slot,
                            id,
                            logprob,
                        });
                    }
                    events.push(Event::Failed {
                        request: a.request,
                        slot,
                        error,
                    });
                    return None;
                }
            };
            emitted.push((id, logprob));
            a.generated.push(id);
            let hit = j < drafts.len() && id == drafts[j];
            matched += usize::from(hit);
            if last {
                end = Some(FinishReason::Stop);
                break;
            }
            if a.generated.len() >= a.max_tokens || n_past + j + 2 > self.cfg.n_ctx {
                end = Some(FinishReason::Length);
                break;
            }
            if !hit {
                break;
            }
        }
        if let Some(spec) = a.spec.as_mut() {
            spec.drafter.accepted(matched);
            spec.gate.record(a.generated.len(), drafts.len(), matched);
            a.stats.spec_verifies = spec.gate.verifies;
            a.stats.spec_drafted = spec.gate.drafted;
            a.stats.spec_accepted = spec.gate.accepted;
        }
        a.stats.generated = a.generated.len();
        for &(id, logprob) in &emitted {
            events.push(Event::Token {
                request: a.request,
                slot,
                id,
                logprob,
            });
        }
        if let Err(error) = konyok_graph::model::rewind_verify(&mut a.cache, n_past, &v, kept) {
            a.cache.rollback(&snap);
            events.push(Event::Failed {
                request: a.request,
                slot,
                error,
            });
            return None;
        }
        match end {
            Some(reason) => self.finish(a, slot, reason, events),
            None => {
                a.pending = a.generated.last().copied();
                self.slots[slot.0 as usize] = Some(a);
            }
        }
        None
    }

    fn maybe_checkpoint(&mut self, a: &mut Active) {
        if !(a.use_prompt_cache && self.prompt.config().enabled && a.cache.has_recurrent()) {
            return;
        }
        let pos = a.cache.n_past();
        if pos == a.last_checkpoint {
            return;
        }
        if let Ok(Some(c)) = self.prompt.take_checkpoint(&a.cache) {
            a.checkpoints.push(c);
            a.last_checkpoint = pos;
        }
    }

    fn after_forward(
        &mut self,
        p: Planned,
        mut a: Active,
        choice: Choice,
        events: &mut Vec<Event>,
    ) {
        if p.is_prefill {
            a.prompt_done += p.n_tokens;
            if a.prompt_done < a.prompt.len() {
                let every = self.prompt.config().checkpoint_every;
                if every > 0 && a.prompt_done - a.last_checkpoint >= every {
                    self.maybe_checkpoint(&mut a);
                }
                self.slots[p.slot.0 as usize] = Some(a);
                return;
            }
            self.maybe_checkpoint(&mut a);
            a.phase = Phase::Decode;
        } else {
            a.pending = None;
        }
        let slot = p.slot;
        let selector = &mut a.selector;
        let outcome = guard::catch("token selection", || match choice {
            Choice::Row(logits) => selector.select(slot, logits),
            Choice::Host(row, scores) => {
                if let Some(outcome) = selector.select_host(slot, &scores) {
                    return outcome;
                }
                selector.select(slot, row)
            }
            Choice::Chosen(id) => selector.accept_chosen(slot, id),
        });
        let (id, logprob, last) = match outcome {
            Ok(SelectOutcome::Token { id, logprob }) => (id, logprob, false),
            Ok(SelectOutcome::Last { id, logprob }) => (id, logprob, true),
            Ok(SelectOutcome::Stop) => {
                self.finish(a, slot, FinishReason::Stop, events);
                return;
            }
            Err(error) => {
                events.push(Event::Failed {
                    request: a.request,
                    slot,
                    error,
                });
                return;
            }
        };
        events.push(Event::Token {
            request: a.request,
            slot,
            id,
            logprob,
        });
        a.generated.push(id);
        a.stats.generated = a.generated.len();
        if last {
            self.finish(a, slot, FinishReason::Stop, events);
        } else if a.generated.len() >= a.max_tokens || a.cache.n_past() + 1 > self.cfg.n_ctx {
            self.finish(a, slot, FinishReason::Length, events);
        } else {
            a.pending = Some(id);
            self.slots[slot.0 as usize] = Some(a);
        }
    }

    fn finish(
        &mut self,
        mut a: Active,
        slot: SlotId,
        reason: FinishReason,
        events: &mut Vec<Event>,
    ) {
        if a.use_prompt_cache && self.prompt.config().enabled && !a.stats.kv_exhausted {
            self.maybe_checkpoint(&mut a);
            let n = a.cache.n_past();
            let fed = n.saturating_sub(a.prompt.len()).min(a.generated.len());
            let mut tokens = keyed(&a.prompt[..n.min(a.prompt.len())], &a.media);
            tokens.extend_from_slice(&a.generated[..fed]);
            let checkpoints = std::mem::take(&mut a.checkpoints);
            let _ = self.prompt.insert(&tokens, &a.cache, checkpoints);
        }
        events.push(Event::Finished {
            request: a.request,
            slot,
            reason,
            stats: a.stats.clone(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pending(slot: u32, prefill_left: usize, prefill_done: usize) -> Pending {
        Pending {
            slot: SlotId(slot),
            prefill_left,
            prefill_done,
        }
    }

    fn planned(step_tokens: usize, slots: &[Pending]) -> Vec<(u32, usize, bool)> {
        let settings = SlotConfig {
            n_slots: slots.len(),
            step_tokens,
            prefill_chunk: 5,
        };
        plan_step(&settings, slots)
            .iter()
            .map(|p| (p.slot.0, p.n_tokens, p.is_prefill))
            .collect()
    }

    #[test]
    fn decode_first_then_prefill_chunks() {
        let slots = [pending(0, 20, 0), pending(1, 0, 9), pending(2, 3, 0)];
        assert_eq!(
            planned(8, &slots),
            vec![(1, 1, false), (0, 5, true), (2, 3, true)]
        );
    }

    #[test]
    fn a_chunk_that_does_not_fit_waits_whole() {
        let slots = [pending(0, 20, 0), pending(1, 9, 0), pending(2, 2, 0)];
        assert_eq!(planned(7, &slots), vec![(0, 5, true), (2, 2, true)]);
    }

    #[test]
    fn a_chunk_ends_where_it_would_alone() {
        for decoding in 0..12 {
            for (done, tokens) in [(0, 5), (5, 5), (7, 3), (18, 2)] {
                let mut slots: Vec<Pending> = (0..decoding).map(|i| pending(i, 0, 4)).collect();
                slots.push(pending(decoding, 20 - done, done));
                assert_eq!(planned(8, &slots).pop(), Some((decoding, tokens, true)));
            }
        }
    }
}
