// SPDX-License-Identifier: Apache-2.0

//! `konyok dump`: run a causal LM on a prompt file and write logits, greedy continuations and
//! activation taps in the konyok-testkit golden format (the dump-directory contract of
//! `konyok_testkit::golden`, the same files `tools/llamacpp-ref/konyok-dump` writes for llama.cpp-hh), so
//! `konyok-golden compare` judges L2/L3 with one code path. Owner: task bonsai.
//!
//! Semantics mirror `konyok-dump`: the prompt is decoded in one sequence in chunks of `--ubatch`
//! tokens (llama.cpp's ubatches: the attention path per chunk depends on its query count), logits
//! are kept for the first `--n-logits` and last `--n-tail` positions, greedy = argmax with the
//! lowest id on ties for `--n-greedy` steps without stopping at EOG, top-k per step sorted by value
//! then id, taps from the first chunk only (`--taps` base names or `name-layer`, the first
//! `--tap-rows` rows). `--prompt-cache-probe` additionally measures a prompt-cache hit through the
//! L4 scheduler (`prompt_cache.json` + `prompt_cache_detail.json`, see [`probe`]).
//!
//! Under `GgmlCpu` the oracle's thread count matters for split-KV decode (> 256 cached tokens):
//! set `KONYOK_GGML_THREADS` to the reference's `--threads` (4 for the L2 goldens); it is recorded in
//! the provenance.
//!
//! Exit code 3 (`Unsupported`) means the requested path does not exist (e.g. a backend without its
//! plugin); the L3 job-runner job treats it as "blocked".
//!
//! A device model (`CausalLm::device`, the plan executor's) runs each case through its
//! `DeviceDecode` sequence and writes the same files (M3 W5-11: those of the deepseek41 plugin's
//! `ds41-ref`). The device returns the logits of a call's last row only, so the head and tail
//! positions run as one-token prefills; taps are listed as skipped and the prompt-cache probe is
//! refused. `--prompts` may name a reference dump directory (ds41-ref's `--ref`): its token ids
//! are run, with no tokenizer in between. `KONYOK_HOST_DEVICE=1` drives a scheduler-driven model
//! through [`HostDevice`] (the device path on the CPU).

use burn::tensor::{Device, Tensor};
use konyok_backend::BackendCaps;
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{
    Event, PromptCacheConfig, Scheduler, SchedulerConfig, SelectOutcome, SeqRequest, SlotConfig,
    SlotId, TokenSelector, Unlimited,
};
use konyok_core::{DType, Error, Result};
use konyok_graph::{
    ActivationTap, CacheLayout, CausalLm, DeviceDecode, DeviceSampling, DraftSrc, ForwardBatch,
    ForwardCtx, LayerSchedule, LoadOptions, Model, PreparedModel, ScheduleRegistry, SeqChunk,
    SequenceCache, Snap, Verified, VerifyOutput,
};
use konyok_ops::NumericsProfile;
use konyok_testkit::golden::{
    self, BuildProvenance, CaseTiming, DumpCase, DumpIndex, GoldenHeader, GreedyRecord,
    PromptCacheProbe, Timing,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Arguments of `konyok dump` (see `main.rs` for the flags).
#[derive(Debug, Clone)]
pub struct DumpArgs {
    pub model: PathBuf,
    pub prompts: PathBuf,
    pub out: PathBuf,
    /// Device selector (`flex`, `cpu`, `cuda:0`, ...).
    pub device: String,
    /// `ggml_cpu` / `ggml_cuda` / `f32` / `torch_f32`; default by backend (CPU → GgmlCpu, CUDA →
    /// GgmlCuda, else F32).
    pub numerics: Option<String>,
    pub n_logits: usize,
    pub n_tail: usize,
    pub n_greedy: usize,
    pub top_k: usize,
    pub ubatch: usize,
    /// KV cells (llama.cpp `n_ctx`); default: longest prompt + greedy, rounded up to 256 (as konyok-dump).
    pub ctx: Option<usize>,
    pub only: Vec<String>,
    pub taps: Vec<String>,
    pub tap_rows: Option<usize>,
    pub prompt_cache_probe: bool,
    /// `family=kernel_id` pins (`qmatmul=qmatmul_reference`).
    pub kernel_force: Vec<String>,
    pub notes: Option<String>,
    /// `1` / `sync`: per-op profile of every case (see [`konyok_ops::profile`]); `None` keeps
    /// `KONYOK_PROFILE`.
    pub profile: Option<String>,
    /// `--trace DIR`: write `<id>.trace` (the kernel names of the prefill and of the decode steps, in dispatch
    /// order, run-length encoded; wgpu builds only, empty elsewhere) for `tools/gates/trace.sh`.
    pub trace: Option<PathBuf>,
}

/// Kernel names of one stamped pass, in dispatch order, run-length encoded (`name xN`).
fn trace_lines(class: &str, t: &konyok_backend::stamps::Trace) -> String {
    let mut out = format!("[{class}]\n");
    let mut runs: Vec<(&str, usize)> = Vec::new();
    for st in &t.stamps {
        match runs.last_mut() {
            Some((k, n)) if *k == st.kernel => *n += 1,
            _ => runs.push((st.kernel, 1)),
        }
    }
    for (k, n) in runs {
        out.push_str(&format!("{k} x{n}\n"));
    }
    out
}

/// Task M4-C3c (H, after M4-C3a; decided 12-11 by m4a): the `KONYOK_LAUNCH_TRACE=<dir>` launch
/// trace of `dump`. This function writes the records of one (case, class) as
/// `<dir>/<case>.<class>.jsonl`, one `serde_json` line per `Rec`, in order, creating `dir`; an
/// empty `recs` still writes an empty file. Wiring (same row): `let lt =
/// std::env::var_os("KONYOK_LAUNCH_TRACE").map(PathBuf::from)` once per run; per case, when `lt` is
/// set: `konyok_backend::ltrace::begin()` before each prefill chunk's `forward_one` and
/// `write_launch_trace(dir, &case.id, &format!("prefill{}", e - s), &ltrace::end())` after it
/// (class = `prefill<T>` of that call); `begin()` before the FIRST greedy decode step only and
/// `write_launch_trace(.., "decode", ..)` after it (one call per class file: the fixture layout
/// of `konyok-exec/tests/common/region.rs`). Not on the `dev` (DeviceDecode) path: refuse
/// `KONYOK_LAUNCH_TRACE` there with `Error::Unsupported`. Once per run with a CubeCL device:
/// `<dir>/caps.json` = `serde_json` of `konyok_backend::devcaps::dev_caps(&client, &backend_caps)`,
/// and `<dir>/mdf.txt` = the resolved MDF id (`tools/gates/ltrace.sh` builds `meta.json` from
/// them). Classes `verify` (T 4) and `two_seqs` are M4-C3f (spec / batch paths), not `dump`'s.
///
fn write_launch_trace(
    dir: &Path,
    case: &str,
    class: &str,
    recs: &[konyok_backend::ltrace::Rec],
) -> Result<PathBuf> {
    std::fs::create_dir_all(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
    let f = dir.join(format!("{case}.{class}.jsonl"));
    let mut text = String::new();
    for r in recs {
        let line = serde_json::to_string(r).map_err(|e| Error::Internal(e.to_string()))?;
        text.push_str(&line);
        text.push('\n');
    }
    std::fs::write(&f, text).map_err(|e| Error::io(f.display().to_string(), e))?;
    Ok(f)
}

/// `--numerics` of `dump` and `bench`. The kernel presets (`exact`, `fast`, `default`: config
/// `numerics`, docs/config.md) are a different knob and refused with a pointer to it.
pub(super) fn parse_numerics(s: &str) -> Result<NumericsProfile> {
    match s.to_ascii_lowercase().replace('-', "_").as_str() {
        "ggml_cpu" | "ggmlcpu" => Ok(NumericsProfile::GgmlCpu),
        "ggml_cuda" | "ggmlcuda" => Ok(NumericsProfile::GgmlCuda),
        "f32" => Ok(NumericsProfile::F32),
        "torch_f32" | "torchf32" => Ok(NumericsProfile::TorchF32),
        preset @ ("exact" | "fast" | "default") => Err(Error::InvalidInput(format!(
            "--numerics {preset:?} is a kernel preset, not a numerics profile: set it with \
             KONYOK__NUMERICS={preset} (config `numerics`); --numerics is one of ggml_cpu, \
             ggml_cuda, f32, torch_f32"
        ))),
        other => Err(Error::InvalidInput(format!(
            "--numerics {other:?}: one of ggml_cpu, ggml_cuda, f32, torch_f32"
        ))),
    }
}

/// The default profile of a backend when `--numerics` is absent. `oracle` (dump): the profile the
/// backend is judged against, llama.cpp-hh's summation order (`GgmlCuda` on CUDA). Else (bench):
/// the profile a default load serves (`LoadOptions::default`, the server's), `F32` on CUDA too, so
/// a default-flag bench measures what is served; `--numerics ggml_cuda` still benches the oracle.
pub(super) fn default_numerics(backend: &str, oracle: bool) -> NumericsProfile {
    match backend {
        "flex" | "cpu" => NumericsProfile::GgmlCpu,
        "cuda" if oracle => NumericsProfile::GgmlCuda,
        _ => NumericsProfile::F32,
    }
}

/// llama.cpp-hh's greedy pick: the first maximum (lowest id on ties).
pub fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// The `k` largest logits, by value then id (konyok-dump's `topk`).
pub fn top_k(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    let k = k.min(row.len());
    let cmp = |a: &usize, b: &usize| {
        row[*b]
            .partial_cmp(&row[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    };
    if k < idx.len() {
        idx.select_nth_unstable_by(k, cmp);
        idx.truncate(k);
    }
    idx.sort_by(cmp);
    idx.into_iter().map(|i| (i as u32, row[i])).collect()
}

fn host(t: Tensor<2>) -> Result<Vec<f32>> {
    konyok_ops::tensor::to_host(t)
}

/// One cache tensor of [`cache_state`]: name, shape, f32 values.
type StateTensor = (String, Vec<usize>, Vec<f32>);

/// The sequence cache as host tensors when `KONYOK_DUMP_STATE=1` (see [`collect_state`]); empty
/// when the knob is off or the model runs without a host cache. A failed read is logged and
/// yields what was read before it.
fn cache_state<C: SequenceCache + ?Sized>(cache: Option<&mut C>) -> Vec<StateTensor> {
    let Some(cache) = cache.filter(|_| crate::knobs::bench::get().dump_state) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Err(e) = collect_state(cache, &mut out) {
        tracing::warn!(error = %e, "dump state: cache read failed");
    }
    out
}

/// Every cache slot of `cache` as host f32: KV slots as `kv_k-<slot>` / `kv_v-<slot>`
/// (`[n_head_kv, len, head_dim]`, as [`KvLayer::view`](konyok_graph::cache::KvLayer) returns
/// them), recurrent slots as `gdn_conv-<slot>` (2-D) and `gdn_ssm-<slot>` (3-D), appended to
/// `out`. Slots are walked until the cache has neither kind at an index; a slot whose view fails
/// (a storage type without a host view) is skipped with a warning.
fn collect_state<C: SequenceCache + ?Sized>(
    cache: &mut C,
    out: &mut Vec<StateTensor>,
) -> Result<()> {
    fn host_cube(t: Tensor<3>) -> Result<(Vec<usize>, Vec<f32>)> {
        let shape = t.dims().to_vec();
        Ok((shape, konyok_ops::tensor::to_host(t)?))
    }
    for slot in 0.. {
        if cache.kv(slot).is_ok() {
            match cache.kv(slot)?.view() {
                Ok((k, v)) => {
                    let (key_shape, key_data) = host_cube(k)?;
                    let (value_shape, value_data) = host_cube(v)?;
                    out.push((format!("kv_k-{slot}"), key_shape, key_data));
                    out.push((format!("kv_v-{slot}"), value_shape, value_data));
                }
                Err(e) => tracing::warn!(slot, error = %e, "dump state: KV view unavailable"),
            }
        } else if cache.state(slot).is_ok() {
            match cache.state(slot)?.get() {
                Ok(Some((conv, ssm))) => {
                    let conv_shape = conv.dims().to_vec();
                    out.push((
                        format!("gdn_conv-{slot}"),
                        conv_shape,
                        konyok_ops::tensor::to_host(conv)?,
                    ));
                    let (state_shape, state_data) = host_cube(ssm)?;
                    out.push((format!("gdn_ssm-{slot}"), state_shape, state_data));
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(slot, error = %e, "dump state: recurrent state unavailable")
                }
            }
        } else {
            break;
        }
    }
    Ok(())
}

/// The tap and state tensors of one case as golden-file items: kind (`tap.<name>` /
/// `state.<name>`), shape, values.
fn golden_tensors<'a>(
    taps: &'a BTreeMap<String, (usize, usize, Vec<f32>)>,
    state: &'a [StateTensor],
) -> impl Iterator<Item = (String, Vec<usize>, &'a Vec<f32>)> {
    let taps = taps
        .iter()
        .map(|(tap_name, (r, w, data))| (format!("tap.{tap_name}"), vec![*r, *w], data));
    let states = state
        .iter()
        .map(|(state_name, shape, data)| (format!("state.{state_name}"), shape.clone(), data));
    taps.chain(states)
}

/// Collects taps whose base name (or full `name-layer`) is wanted, first `rows` rows.
struct TapSink {
    wanted: BTreeSet<String>,
    rows: usize,
    data: BTreeMap<String, (usize, usize, Vec<f32>)>,
}

impl ActivationTap for TapSink {
    fn tap(&mut self, name: &str, layer: Option<usize>, t: &Tensor<2>) -> Result<()> {
        let full = match layer {
            Some(l) => format!("{name}-{l}"),
            None => name.to_string(),
        };
        if !(self.wanted.contains(name) || self.wanted.contains(&full))
            || self.data.contains_key(&full)
        {
            return Ok(());
        }
        let [n, w] = t.dims();
        let r = n.min(self.rows);
        if r == 0 {
            return Ok(());
        }
        let v = host(t.clone().narrow(0, 0, r))?;
        self.data.insert(full, (r, w, v));
        Ok(())
    }
}

/// The sequence caches `bench` and `dump` decode into: contiguous (the default), or with
/// `KONYOK_BENCH_CACHE=paged` the paged store the server's scheduler uses (`KONYOK_BENCH_PAGE_TOKENS`
/// tokens per page, default 256 = `SchedulerConfig`'s), one pool sized for one sequence of
/// `n_ctx` tokens.
pub(crate) struct Caches {
    layout: konyok_graph::cache::CacheLayout,
    n_ctx: usize,
    store: Option<konyok_cache::PagedKvStore>,
}

impl Caches {
    pub(crate) fn new(
        layout: konyok_graph::cache::CacheLayout,
        n_ctx: usize,
        device: &Device,
    ) -> Result<Caches> {
        let store = match crate::knobs::bench::get().cache.as_deref() {
            Some("paged") => {
                let pt = crate::knobs::bench::get().page_tokens;
                let cfg = konyok_cache::PagedConfig::for_sequences(pt, 1, n_ctx, 1)?;
                Some(konyok_cache::PagedKvStore::new(
                    &layout, cfg, device, &Unlimited, "bench/kv",
                )?)
            }
            Some("contiguous") | None => None,
            Some(other) => {
                return Err(Error::InvalidInput(format!(
                    "KONYOK_BENCH_CACHE={other:?}: expected paged or contiguous"
                )));
            }
        };
        Ok(Caches {
            layout,
            n_ctx,
            store,
        })
    }

    /// `"paged"` or `"contiguous"`.
    pub(crate) fn kind(&self) -> &'static str {
        if self.store.is_some() {
            "paged"
        } else {
            "contiguous"
        }
    }

    /// An empty sequence.
    pub(crate) fn make(&self) -> Result<Box<dyn SequenceCache>> {
        Ok(match &self.store {
            Some(store) => Box::new(konyok_cache::PagedSequenceCache::new(
                store,
                &self.layout,
                self.n_ctx,
            )?),
            None => Box::new(ContiguousSequenceCache::new(&self.layout, self.n_ctx)),
        })
    }
}

pub(crate) fn forward_one(
    lm: &dyn CausalLm,
    schedule: &'static dyn LayerSchedule,
    cache: &mut dyn SequenceCache,
    tokens: &[u32],
    all_logits: bool,
    tap: Option<&mut dyn ActivationTap>,
) -> Result<Vec<f32>> {
    let batch = ForwardBatch {
        seqs: vec![SeqChunk {
            tokens: tokens.to_vec(),
            pos0: cache.n_past(),
            all_logits,
            adapter: None,
            media: Vec::new(),
        }],
    };
    let mut ctx = ForwardCtx { schedule, tap };
    let caches: &mut [&mut dyn SequenceCache] = &mut [cache];
    let mut out =
        konyok_core::guard::catch("dump forward", || lm.forward(&batch, caches, &mut ctx))?;
    let logits = out
        .logits
        .pop()
        .ok_or_else(|| Error::Internal("forward returned no logits".into()))?;
    host(logits)
}

/// [`forward_one`] for one token, greedy: the next token picked where the logits are
/// (`konyok_ops::tensor::argmax_rows`, the first maximum — what [`argmax`] picks on the host row).
pub(crate) fn forward_one_greedy(
    lm: &dyn CausalLm,
    schedule: &'static dyn LayerSchedule,
    cache: &mut dyn SequenceCache,
    token: u32,
) -> Result<u32> {
    let batch = ForwardBatch {
        seqs: vec![SeqChunk {
            tokens: vec![token],
            pos0: cache.n_past(),
            all_logits: false,
            adapter: None,
            media: Vec::new(),
        }],
    };
    let mut ctx = ForwardCtx {
        schedule,
        tap: None,
    };
    let caches: &mut [&mut dyn SequenceCache] = &mut [cache];
    let mut out =
        konyok_core::guard::catch("greedy forward", || lm.forward(&batch, caches, &mut ctx))?;
    let logits = out
        .logits
        .pop()
        .ok_or_else(|| Error::Internal("forward returned no logits".into()))?;
    let [rows, _] = logits.dims();
    let last = logits.narrow(0, rows.saturating_sub(1), 1);
    Ok(konyok_ops::tensor::argmax_rows(last)?
        .first()
        .copied()
        .flatten()
        .unwrap_or(0))
}

fn write_json(path: &Path, v: &impl serde::Serialize) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(v).map_err(|e| Error::Internal(e.to_string()))?;
    std::fs::write(path, bytes).map_err(|e| Error::io(path.display().to_string(), e))
}

/// `KONYOK_HOST_DEVICE=1`: `dump`, `bench` and `spec` drive a scheduler-driven model through
/// [`HostDevice`], so their device paths run on any backend.
pub(crate) fn host_device() -> bool {
    crate::knobs::bench::get().host_device
}

/// A scheduler-driven [`CausalLm`] as a one-sequence [`DeviceDecode`]: the forward over a
/// contiguous cache, every token picked on the host (greedy, the first maximum). Verify rows are
/// `forward_verify`'s; a truncate inside the last verify restores its recurrent state. No device
/// sampling, drafts, media rows or snapshots.
pub(crate) struct HostDevice<'a> {
    lm: &'a dyn CausalLm,
    schedule: &'static dyn LayerSchedule,
    layout: CacheLayout,
    n_ctx: usize,
    chunk: usize,
    n_vocab: usize,
    cache: ContiguousSequenceCache,
    chosen: u32,
    /// The last verify: its base position and output (its per-row recurrent states).
    verified: Option<(usize, VerifyOutput)>,
    /// A failed `truncate` (it cannot return one): reported by the next call.
    fault: Option<Error>,
}

impl<'a> HostDevice<'a> {
    pub(crate) fn new(
        lm: &'a dyn CausalLm,
        schedule: &'static dyn LayerSchedule,
        n_ctx: usize,
        chunk: usize,
        n_vocab: usize,
    ) -> Result<HostDevice<'a>> {
        let layout = lm.cache_layout(schedule)?;
        let cache = ContiguousSequenceCache::new(&layout, n_ctx);
        Ok(HostDevice {
            lm,
            schedule,
            layout,
            n_ctx,
            chunk: chunk.max(1),
            n_vocab,
            cache,
            chosen: 0,
            verified: None,
            fault: None,
        })
    }

    fn ok(&mut self) -> Result<()> {
        self.fault.take().map_or(Ok(()), Err)
    }

    fn greedy_only(what: &str, samp: bool) -> Result<()> {
        if samp {
            return Err(Error::Unsupported(format!(
                "host device: {what} with device sampling"
            )));
        }
        Ok(())
    }
}

impl DeviceDecode for HostDevice<'_> {
    fn pos(&self) -> usize {
        self.cache.n_past()
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn n_vocab(&self) -> usize {
        self.n_vocab
    }
    fn chunk(&self) -> usize {
        self.chunk
    }
    fn truncate(&mut self, pos: usize) {
        let r = match self.verified.take() {
            _ if pos == 0 => {
                self.cache = ContiguousSequenceCache::new(&self.layout, self.n_ctx);
                Ok(())
            }
            Some((base, out)) if pos > base && pos - base <= out.states.len() => {
                konyok_graph::rewind_verify(&mut self.cache, base, &out, pos - base)
            }
            _ => self.cache.truncate(pos),
        };
        if let Err(e) = r {
            self.fault.get_or_insert(e);
        }
    }
    fn prefill(
        &mut self,
        toks: &[u32],
        rows: Option<&konyok_media::Rows>,
        last: bool,
        samp: Option<DeviceSampling>,
        uni: &[f32],
    ) -> Result<Vec<f32>> {
        self.ok()?;
        Self::greedy_only("prefill", samp.is_some() || !uni.is_empty())?;
        if rows.is_some() {
            return Err(Error::Unsupported("host device: media rows".into()));
        }
        if toks.is_empty() {
            return Err(Error::InvalidInput(
                "host device: prefill of no tokens".into(),
            ));
        }
        self.verified = None;
        let row = forward_one(self.lm, self.schedule, &mut self.cache, toks, false, None)?;
        if !last {
            return Ok(Vec::new());
        }
        self.chosen = argmax(&row);
        Ok(row)
    }
    fn chosen(&self) -> u32 {
        self.chosen
    }
    fn stretch(&mut self, last: u32, n: usize, uni: &[f32]) -> Result<Vec<u32>> {
        self.ok()?;
        Self::greedy_only("stretch", !uni.is_empty())?;
        self.verified = None;
        let mut out = Vec::with_capacity(n);
        let mut t = last;
        for _ in 0..n {
            t = forward_one_greedy(self.lm, self.schedule, &mut self.cache, t)?;
            out.push(t);
        }
        self.chosen = t;
        Ok(out)
    }
    fn verify(&mut self, toks: &[u32], drafts: bool, uni: &[f32]) -> Result<Verified> {
        self.ok()?;
        Self::greedy_only("verify", drafts || !uni.is_empty())?;
        let base = self.cache.n_past();
        let mut ctx = ForwardCtx {
            schedule: self.schedule,
            tap: None,
        };
        let out = konyok_core::guard::catch("host verify", || {
            self.lm.forward_verify(toks, &mut self.cache, &mut ctx)
        })?;
        let lg = host(out.logits.clone())?;
        let vocab = lg.len() / toks.len().max(1);
        let chosen: Vec<u32> = lg.chunks(vocab.max(1)).map(argmax).collect();
        self.chosen = chosen.last().copied().unwrap_or(0);
        self.verified = Some((base, out));
        Ok(Verified {
            chosen,
            kept: Vec::new(),
            logits: Vec::new(),
        })
    }
    fn verify_cap(&self, m: usize) -> usize {
        m.clamp(1, 8)
    }
    fn draft(&mut self, _src: DraftSrc, _last: u32, _n: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        Err(Error::Unsupported("host device: no drafter".into()))
    }
    fn align(&self) -> usize {
        1
    }
    fn window(&self) -> usize {
        0
    }
    fn export(&mut self, _lo: usize, _hi: usize) -> Result<Snap> {
        Err(Error::Unsupported("host device: snapshots".into()))
    }
    fn import(&mut self, _s: &Snap, _p: usize) -> Result<()> {
        Err(Error::Unsupported("host device: snapshots".into()))
    }
}

/// One prompt through a device sequence (from position 0): the logits rows of the head
/// (`< nh`), the tail (`>= n - nt`) and the last position, each one-token prefill (a device
/// returns the logits of a call's last row only), the positions between in chunks of `ubatch`
/// (at most the device's `chunk()`). Returns (head, tail, last row).
pub(super) fn device_prompt(
    dev: &mut dyn DeviceDecode,
    tk: &[u32],
    nh: usize,
    nt: usize,
    ubatch: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let n = tk.len();
    let step = ubatch.min(dev.chunk()).max(1);
    let (mut head, mut tail, mut last) = (Vec::new(), Vec::new(), Vec::new());
    dev.truncate(0);
    let next_row = (n - nt).min(n - 1);
    let mut s = 0;
    while s < n {
        if s < nh || s >= next_row {
            let row = dev.prefill(&tk[s..=s], None, true, None, &[])?;
            if s < nh {
                head.extend_from_slice(&row);
            }
            if s >= n - nt {
                tail.extend_from_slice(&row);
            }
            if s == n - 1 {
                last = row;
            }
            s += 1;
        } else {
            let e = (s + step).min(next_row);
            dev.prefill(&tk[s..e], None, false, None, &[])?;
            s = e;
        }
    }
    Ok((head, tail, last))
}

/// The prompts of a reference dump directory (ds41-ref's `--ref`, a llama.cpp `konyok-dump` output):
/// the case ids of its `index.json` and each `<id>.greedy.json`'s `prompt_tokens`.
fn ref_prompts(dir: &Path) -> Result<Vec<(golden::PromptCase, Vec<u32>)>> {
    let read = |p: PathBuf| -> Result<serde_json::Value> {
        let t = std::fs::read_to_string(&p).map_err(|e| Error::io(p.display().to_string(), e))?;
        serde_json::from_str(&t).map_err(|e| Error::InvalidInput(format!("{}: {e}", p.display())))
    };
    if !dir.join("index.json").is_file() {
        return Err(Error::InvalidInput(format!(
            "--prompts {}: a directory without a dump index.json",
            dir.display()
        )));
    }
    let idx = read(dir.join("index.json"))?;
    let mut out = Vec::new();
    for c in idx["cases"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
    {
        let id = c["id"].as_str().unwrap_or_default().to_string();
        let g = read(dir.join(format!("{id}.greedy.json")))?;
        let toks = g["prompt_tokens"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|v| v.as_u64().and_then(|t| u32::try_from(t).ok()))
            .collect::<Option<Vec<u32>>>()
            .ok_or_else(|| {
                Error::InvalidInput(format!("{}: {id}: bad prompt_tokens", dir.display()))
            })?;
        let case = golden::PromptCase {
            id,
            lang: String::new(),
            parse_special: false,
            source: Some(dir.display().to_string()),
            text: String::new(),
        };
        out.push((case, toks));
    }
    Ok(out)
}

/// Whether the per-kernel device-time observer was asked for (`--profile kernels` or
/// `KONYOK_PROFILE=kernels`). It is a measurement aid beside [`konyok_ops::profile`]: the op table says
/// *where* the forward spends time, this one names the kernels it spends it in.
fn kernels_wanted(profile: Option<&str>) -> bool {
    let mode = profile.map(str::to_string).or_else(|| {
        konyok_config::section::<konyok_config::fixed::Exec>()
            .profile
            .clone()
    });
    matches!(mode.as_deref(), Some("kernels"))
}

/// The `--kv-dtype` names: the element types the KV cache accepts.
pub(crate) fn parse_kv_dtype(name: &str) -> Result<DType> {
    match name.to_ascii_lowercase().as_str() {
        "f16" => Ok(DType::F16),
        "bf16" => Ok(DType::BF16),
        "f32" => Ok(DType::F32),
        other => Err(Error::InvalidInput(format!(
            "--kv-dtype {other:?}: one of f16, bf16, f32"
        ))),
    }
}

/// Refuses a KV type that the run would not use: a model with its own device executor takes none,
/// and the attention of the `ggml_cpu` profile rounds keys and values to F16 itself.
pub(crate) fn check_kv_used(
    lm: &dyn CausalLm,
    numerics: NumericsProfile,
    kv_dtype: DType,
) -> Result<()> {
    let why = if kv_dtype == DType::F16 {
        return Ok(());
    } else if lm.device().is_some() {
        "the device executor of this model does not take a KV type"
    } else if numerics == NumericsProfile::GgmlCpu {
        "the ggml_cpu profile computes attention with F16 keys and values (try --numerics f32)"
    } else {
        return Ok(());
    };
    Err(Error::Unsupported(format!(
        "--kv-dtype {kv_dtype:?}: {why}"
    )))
}

/// Settings of a dump beside [`DumpArgs`]; the default is what [`dump`] runs with
/// when it gets none.
#[derive(Debug, Clone)]
pub struct DumpSettings {
    /// Element type of the KV cache.
    pub kv_dtype: DType,
    /// Reads special-token text as plain characters in the cases whose `parse_special` is false,
    /// as llama.cpp's `konyok-dump` does. Without it such text is parsed in every case, which the
    /// recorded dumps of the gate prompts rely on.
    pub honor_parse_special: bool,
}

impl Default for DumpSettings {
    fn default() -> DumpSettings {
        DumpSettings {
            kv_dtype: DType::F16,
            honor_parse_special: false,
        }
    }
}

/// The tokens of every case, from the tokenizer of the model file.
fn tokenize(
    prepared: &PreparedModel,
    cases: &[golden::PromptCase],
    honor_parse_special: bool,
) -> Result<Vec<Vec<u32>>> {
    let tokenizer = konyok_tokenizer::tokenizer_for(prepared.source().as_ref())?;
    cases
        .iter()
        .map(|case| {
            if honor_parse_special && !case.parse_special {
                tokenizer.encode_plain(&case.text, true)
            } else {
                tokenizer.encode(&case.text, true)
            }
        })
        .collect()
}

/// What [`dump`] runs: its arguments, alone (with the default settings) or with settings.
#[derive(Debug, Clone)]
pub struct DumpRun<'a> {
    pub args: &'a DumpArgs,
    pub settings: DumpSettings,
}

impl<'a> From<&'a DumpArgs> for DumpRun<'a> {
    fn from(args: &'a DumpArgs) -> DumpRun<'a> {
        DumpRun {
            args,
            settings: DumpSettings::default(),
        }
    }
}

impl<'a> From<(&'a DumpArgs, DumpSettings)> for DumpRun<'a> {
    fn from((args, settings): (&'a DumpArgs, DumpSettings)) -> DumpRun<'a> {
        DumpRun { args, settings }
    }
}

/// Run the dump; returns a JSON summary (also printed by the CLI).
pub fn dump<'a>(run: impl Into<DumpRun<'a>>) -> Result<serde_json::Value> {
    let DumpRun { args, settings } = run.into();
    let kv_dtype = settings.kv_dtype;
    if let Some(p) = &args.profile {
        konyok_ops::profile::set_mode(p);
    }
    let kernel_watch = if kernels_wanted(args.profile.as_deref()) {
        konyok_backend::kernels::watch()
    } else {
        None
    };
    let lt = std::env::var_os("KONYOK_LAUNCH_TRACE").map(PathBuf::from);
    if args.n_greedy == 0 && args.n_logits == 0 && args.n_tail == 0 {
        return Err(Error::InvalidInput(
            "nothing to dump (--n-logits, --n-tail and --n-greedy are 0)".into(),
        ));
    }
    if args.ubatch == 0 {
        return Err(Error::InvalidInput("--ubatch must be > 0".into()));
    }
    let spec: konyok_backend::DeviceSpec = args.device.parse()?;
    let numerics = match &args.numerics {
        Some(s) => parse_numerics(s)?,
        None => default_numerics(&spec.backend, true),
    };
    let ref_dir = args.prompts.is_dir();
    let mut cases: Vec<(golden::PromptCase, Vec<u32>)> = if ref_dir {
        ref_prompts(&args.prompts)?
    } else {
        let cs = golden::read_prompts(&args.prompts)?;
        cs.into_iter().map(|c| (c, Vec::new())).collect()
    };
    cases.retain(|(c, _)| args.only.is_empty() || args.only.contains(&c.id));
    let (cases, mut toks): (Vec<golden::PromptCase>, Vec<Vec<u32>>) = cases.into_iter().unzip();
    if cases.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{}: no prompts (after --only)",
            args.prompts.display()
        )));
    }
    let mut kernel_force = BTreeMap::new();
    for kv in &args.kernel_force {
        let (k, v) = kv.split_once('=').ok_or_else(|| {
            Error::InvalidInput(format!("--kernel-force {kv:?}: expected family=kernel_id"))
        })?;
        kernel_force.insert(k.to_string(), v.to_string());
    }

    let t_load = Instant::now();
    let prepared = PreparedModel::open(&args.model)?;
    if !ref_dir {
        toks = tokenize(&prepared, &cases, settings.honor_parse_special)?;
    }
    let mut n_max = 1usize;
    for (c, t) in cases.iter().zip(&toks) {
        if t.is_empty() {
            return Err(Error::InvalidInput(format!(
                "prompt {} tokenises to nothing",
                c.id
            )));
        }
        n_max = n_max.max(t.len() + args.n_greedy);
    }
    let n_ctx = args.ctx.unwrap_or(n_max.div_ceil(256) * 256);
    if n_ctx < n_max {
        return Err(Error::InvalidInput(format!(
            "--ctx {n_ctx} < longest prompt + greedy {n_max}"
        )));
    }
    let (device, caps): (Device, BackendCaps) = konyok_backend::open_with_caps(&spec)?;
    let opts = LoadOptions {
        n_ctx,
        kv_dtype,
        numerics,
        kernel_force,
        extra: serde_json::Value::Null,
    };
    let mut weights = super::guard::admit(
        "dump/weights",
        &args.device,
        prepared.estimate_bytes(&opts)?,
    )?;
    let model: Box<dyn Model> = prepared.load(device.clone(), caps, &opts)?;
    weights.materialize();
    if let Some(dir) = &lt {
        std::fs::create_dir_all(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
        if let Some(dc) = konyok_backend::devcaps::of_device(&device, &caps) {
            let f = dir.join("caps.json");
            let text =
                serde_json::to_string_pretty(&dc).map_err(|e| Error::Internal(e.to_string()))?;
            std::fs::write(&f, text).map_err(|e| Error::io(f.display().to_string(), e))?;
        }
        let arch = model.info().arch.clone();
        let mdf = if konyok_mdf::MdfRegistry::require(&arch).is_ok() {
            arch
        } else {
            String::new()
        };
        let f = dir.join("mdf.txt");
        std::fs::write(&f, mdf).map_err(|e| Error::io(f.display().to_string(), e))?;
    }
    let lm = model.as_causal_lm().ok_or_else(|| {
        Error::Unsupported(format!(
            "{}: {} is not a causal LM",
            args.model.display(),
            model.info().arch
        ))
    })?;
    check_kv_used(lm, numerics, kv_dtype)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let sha = model.info().weights_sha256.clone().unwrap_or_default();
    let schedule = ScheduleRegistry::require("sequential")?;
    let threads = konyok_attn::ggml_cpu::ggml_threads();
    let build = provenance(&spec, numerics, kv_dtype, caps, args, threads, n_ctx);
    let reference = format!("konyok@{}", env!("CARGO_PKG_VERSION"));
    let notes = args.notes.clone().unwrap_or_else(|| {
        format!(
            "NumericsProfile {numerics:?} on {} (konyok dump), {kv_dtype:?} KV, prompt decoded in one \
             sequence in ubatches of {}, logits per prompt position, greedy = argmax lowest id, \
             no stop at EOG",
            args.device, args.ubatch
        )
    });
    std::fs::create_dir_all(&args.out).map_err(|e| Error::io(args.out.display().to_string(), e))?;

    let mut index = DumpIndex {
        reference: reference.clone(),
        model_sha256: sha.clone(),
        build: build.clone(),
        n_vocab: model.info().vocab_size.unwrap_or(0),
        cases: Vec::new(),
    };
    let mut timing = Timing {
        reference: reference.clone(),
        build: Some(build.clone()),
        cases: Vec::new(),
    };
    let n_vocab = model.info().vocab_size.unwrap_or(0);
    if let Some(t) = toks
        .iter()
        .flatten()
        .find(|&&t| n_vocab > 0 && t as usize >= n_vocab)
    {
        return Err(Error::InvalidInput(format!(
            "prompt token {t} >= the model's vocabulary {n_vocab}"
        )));
    }
    let mut guard = match lm.device() {
        Some(m) => Some(
            m.lock()
                .map_err(|_| Error::Internal("device lock poisoned".into()))?,
        ),
        None => None,
    };
    let mut host_dev = if guard.is_none() && host_device() {
        Some(HostDevice::new(lm, schedule, n_ctx, args.ubatch, n_vocab)?)
    } else {
        None
    };
    let mut dev: Option<&mut dyn DeviceDecode> = match (&mut guard, &mut host_dev) {
        (Some(g), _) => Some(&mut ***g),
        (None, Some(h)) => Some(h),
        (None, None) => None,
    };
    if lt.is_some() && dev.is_some() {
        return Err(Error::Unsupported(
            "KONYOK_LAUNCH_TRACE: the device (DeviceDecode) path does not record launches".into(),
        ));
    }
    if let Some(d) = dev.as_deref_mut() {
        if args.prompt_cache_probe {
            return Err(Error::Unsupported(
                "--prompt-cache-probe: a device model's prompt cache is the scheduler's device \
                 path; it is not probed"
                    .into(),
            ));
        }
        if d.n_ctx() < n_max {
            return Err(Error::InvalidInput(format!(
                "the device holds {} positions < longest prompt + greedy {n_max}",
                d.n_ctx()
            )));
        }
    }
    let caches = match &dev {
        Some(_) => None,
        None => {
            let layout = lm.cache_layout(schedule)?;
            let kv = super::guard::admit(
                "dump/kv",
                &args.device,
                super::guard::cache_bytes(&layout, n_ctx),
            )?;
            Some((kv, Caches::new(layout, n_ctx, &device)?))
        }
    };
    for (case, tk) in cases.iter().zip(&toks) {
        let n = tk.len();
        let nh = args.n_logits.min(n);
        let nt = args.n_tail.min(n);
        let mut cache = match &caches {
            Some((_, c)) => Some(c.make()?),
            None => None,
        };
        let mut sink = TapSink {
            wanted: args.taps.iter().cloned().collect(),
            rows: args.tap_rows.unwrap_or(args.n_logits),
            data: BTreeMap::new(),
        };
        let mut head = Vec::new();
        let mut tail = Vec::new();
        let mut last = Vec::new();
        let mut vocab = 0usize;
        let tracing = args.trace.is_some() && konyok_backend::stamps::begin();
        let t0 = Instant::now();
        let mut s = 0;
        if let Some(d) = dev.as_deref_mut() {
            (head, tail, last) = device_prompt(d, tk, nh, nt, args.ubatch)?;
            vocab = last.len();
            s = n;
        }
        while let (true, Some(cache)) = (s < n, cache.as_deref_mut()) {
            let e = n.min(s + args.ubatch);
            let all = s < nh || e > n - nt;
            let tap: Option<&mut dyn ActivationTap> = if s == 0 && !sink.wanted.is_empty() {
                Some(&mut sink)
            } else {
                None
            };
            if lt.is_some() {
                konyok_backend::ltrace::begin();
            }
            let lg = forward_one(lm, schedule, cache, &tk[s..e], all, tap)?;
            if let Some(dir) = &lt {
                let recs = konyok_backend::ltrace::end();
                write_launch_trace(dir, &case.id, &format!("prefill{}", e - s), &recs)?;
            }
            let rows = if all { e - s } else { 1 };
            vocab = lg.len() / rows;
            for r in 0..rows {
                let pos = if all { s + r } else { e - 1 };
                let row = &lg[r * vocab..(r + 1) * vocab];
                if pos < nh {
                    head.extend_from_slice(row);
                }
                if pos >= n - nt {
                    tail.extend_from_slice(row);
                }
                if pos == n - 1 {
                    last = row.to_vec();
                }
            }
            s = e;
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let state = cache_state(cache.as_deref_mut());
        let mut trace_txt = String::new();
        if tracing {
            trace_txt += &trace_lines("prefill", &konyok_backend::stamps::end(&device));
            konyok_backend::stamps::begin();
        }
        let mut gen_tokens = Vec::with_capacity(args.n_greedy);
        let mut tops = Vec::with_capacity(args.n_greedy);
        let mut cur = last;
        let t1 = Instant::now();
        for g in 0..args.n_greedy {
            let t = argmax(&cur);
            gen_tokens.push(t);
            tops.push(top_k(&cur, args.top_k));
            if g + 1 == args.n_greedy {
                break;
            }
            if g == 0 && lt.is_some() {
                konyok_backend::ltrace::begin();
            }
            cur = match (dev.as_deref_mut(), cache.as_deref_mut()) {
                (Some(d), _) => d.prefill(&[t], None, true, None, &[])?,
                (None, Some(c)) => forward_one(lm, schedule, c, &[t], false, None)?,
                (None, None) => return Err(Error::Internal("dump: no sequence".into())),
            };
            if g == 0
                && let Some(dir) = &lt
            {
                let recs = konyok_backend::ltrace::end();
                write_launch_trace(dir, &case.id, "decode", &recs)?;
            }
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1e3;
        if let Some(dir) = &args.trace {
            if tracing {
                trace_txt += &trace_lines("decode", &konyok_backend::stamps::end(&device));
            }
            std::fs::create_dir_all(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
            let f = dir.join(format!("{}.trace", case.id));
            std::fs::write(&f, trace_txt).map_err(|e| Error::io(f.display().to_string(), e))?;
        }
        let header = |kind: &str, shape: Vec<usize>| GoldenHeader {
            reference: reference.clone(),
            model_sha256: sha.clone(),
            case: format!("{}/{kind}", case.id),
            tokens: tk.clone(),
            shape,
            notes: notes.clone(),
            build: Some(build.clone()),
            first_position: None,
        };
        let mut files = Vec::new();
        let stem = |s: &str| args.out.join(s);
        if nh > 0 {
            let name = format!("{}.logits", case.id);
            golden::write(&stem(&name), &header("logits", vec![nh, vocab]), &head)?;
            files.push(name);
        }
        if nt > 0 {
            let name = format!("{}.logits_tail", case.id);
            let mut h = header("logits_tail", vec![nt, vocab]);
            h.first_position = Some(n - nt);
            golden::write(&stem(&name), &h, &tail)?;
            files.push(name);
        }
        for (kind, shape, data) in golden_tensors(&sink.data, &state) {
            let name = format!("{}.{kind}", case.id);
            golden::write(&stem(&name), &header(&kind, shape), data)?;
            files.push(name);
        }
        let tps = if args.n_greedy > 1 {
            (args.n_greedy - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let rec = GreedyRecord {
            reference: reference.clone(),
            model_sha256: sha.clone(),
            case: format!("{}/greedy", case.id),
            prompt_tokens: tk.clone(),
            tokens: gen_tokens,
            stop_at_eog: false,
            top: tops,
            notes: notes.clone(),
            build: Some(build.clone()),
        };
        write_json(&stem(&format!("{}.greedy.json", case.id)), &rec)?;
        files.push(format!("{}.greedy", case.id));
        index.cases.push(DumpCase {
            id: case.id.clone(),
            n_prompt: n,
            files,
            taps_skipped: if dev.is_some() {
                args.taps.clone()
            } else {
                Vec::new()
            },
        });
        timing.cases.push(CaseTiming {
            id: case.id.clone(),
            prompt_tokens: n,
            prefill_ms,
            decode_steps: args.n_greedy.saturating_sub(1),
            decode_ms,
            decode_tps: tps,
        });
        tracing::info!(
            case = %case.id,
            prompt_tokens = n,
            prefill_ms = format!("{prefill_ms:.0}"),
            decode_tps = format!("{tps:.2}"),
            "dumped"
        );
        write_json(&args.out.join("index.json"), &index)?;
        write_json(&args.out.join("timing.json"), &timing)?;
        let prof = konyok_ops::profile::report_and_reset();
        if !prof.is_empty() {
            eprintln!("--- profile: {case_id} ---\n{prof}", case_id = case.id);
        }
        if kernel_watch.is_some() {
            let table = konyok_backend::kernels::report_and_reset();
            if !table.is_empty() {
                eprintln!("--- kernels: {case_id} ---\n{table}", case_id = case.id);
            }
        }
    }
    let mut summary = serde_json::json!({
        "out": args.out,
        "cases": index.cases.len(),
        "numerics": format!("{numerics:?}"),
        "device": args.device,
        "n_ctx": n_ctx,
        "load_ms": load_ms,
        "path": if dev.is_some() { "device" } else { "forward" },
        "timing": timing.cases,
        "kernels": kernels_of(model.as_ref()),
    });
    if args.prompt_cache_probe {
        let (p, detail) = probe(lm, schedule, &device, &cases[0], &toks[0], n_ctx, args)?;
        write_json(&args.out.join("prompt_cache.json"), &p)?;
        write_json(&args.out.join("prompt_cache_detail.json"), &detail)?;
        summary["prompt_cache"] =
            serde_json::to_value(&p).map_err(|e| Error::Internal(e.to_string()))?;
    }
    Ok(summary)
}

fn kernels_of(model: &dyn Model) -> serde_json::Value {
    let mut ks = BTreeSet::new();
    if let Some(s) = model.as_linear_sites() {
        s.visit_linears(&mut |l| {
            ks.insert(konyok_core::Plugin::id(l.kernel()));
        });
    }
    serde_json::json!({ "qmatmul": ks })
}

fn provenance(
    spec: &konyok_backend::DeviceSpec,
    numerics: NumericsProfile,
    kv_dtype: DType,
    caps: BackendCaps,
    args: &DumpArgs,
    threads: usize,
    n_ctx: usize,
) -> BuildProvenance {
    let mut extra = BTreeMap::new();
    extra.insert("caps".into(), serde_json::json!(format!("{caps:?}")));
    extra.insert(
        "rayon_threads".into(),
        serde_json::json!(konyok_config::foreign("RAYON_NUM_THREADS")),
    );
    extra.insert(
        "kernel_force".into(),
        serde_json::json!(args.kernel_force.clone()),
    );
    extra.insert(
        "prefill_gemm".into(),
        serde_json::json!(super::prefill_gemm::current()),
    );
    BuildProvenance {
        engine: "konyok".into(),
        tag: env!("CARGO_PKG_VERSION").into(),
        revision: option_env!("KONYOK_ENGINE_REVISION")
            .unwrap_or("unknown")
            .into(),
        variant: spec.backend.clone(),
        backend: spec.backend.clone(),
        numerics_profile: format!("{numerics:?}"),
        march: std::env::consts::ARCH.into(),
        ggml_cpu_cflags: String::new(),
        llamafile: serde_json::json!(false),
        flash_attn: Some(true),
        type_k: format!("{kv_dtype:?}").to_ascii_lowercase(),
        type_v: format!("{kv_dtype:?}").to_ascii_lowercase(),
        threads: Some(threads as u32),
        n_batch: Some(args.ubatch as u32),
        n_ubatch: Some(args.ubatch as u32),
        n_ctx: Some(n_ctx as u32),
        n_gpu_layers: None,
        extra,
    }
}

type Record = Arc<Mutex<(Option<Instant>, Vec<f32>, Vec<u32>)>>;

/// A greedy selector recording the time and logits of its first pick and every token.
struct Recorder {
    shared: Record,
}

impl TokenSelector for Recorder {
    fn select(&mut self, _slot: SlotId, logits: Tensor<2>) -> Result<SelectOutcome> {
        let row = host(logits)?;
        let id = argmax(&row);
        let mut g = self
            .shared
            .lock()
            .map_err(|_| Error::Internal("recorder lock poisoned".into()))?;
        if g.0.is_none() {
            g.0 = Some(Instant::now());
            g.1 = row;
        }
        g.2.push(id);
        Ok(SelectOutcome::Token { id, logprob: None })
    }
}

struct RunResult {
    ttft_ms: f64,
    first_logits: Vec<f32>,
    tokens: Vec<u32>,
    cached_tokens: usize,
}

fn run_request(
    sched: &mut Scheduler,
    lm: &dyn CausalLm,
    id: u64,
    prompt: &[u32],
    max_tokens: usize,
) -> Result<RunResult> {
    let shared: Record = Arc::new(Mutex::new((None, Vec::new(), Vec::new())));
    let t0 = Instant::now();
    sched.submit(SeqRequest {
        id,
        prompt: prompt.to_vec(),
        max_tokens,
        selector: Box::new(Recorder {
            shared: shared.clone(),
        }),
        adapter: None,
        lease: None,
        use_prompt_cache: true,
        fast: false,
        drafter: None,
        stream: None,
        media: Vec::new(),
    })?;
    let mut cached = 0;
    let mut failed = None;
    for rep in sched.run_until_idle(lm, 1_000_000)? {
        for ev in rep.events {
            match ev {
                Event::Finished { stats, .. } => cached = stats.cached_tokens,
                Event::Failed { error, .. } => failed = Some(error),
                Event::Token { .. } => {}
            }
        }
    }
    if let Some(e) = failed {
        return Err(e);
    }
    let g = shared
        .lock()
        .map_err(|_| Error::Internal("recorder lock poisoned".into()))?;
    let ttft_ms = g.0.map_or(f64::NAN, |t| (t - t0).as_secs_f64() * 1e3);
    Ok(RunResult {
        ttft_ms,
        first_logits: g.1.clone(),
        tokens: g.2.clone(),
        cached_tokens: cached,
    })
}

/// The prompt-cache probe (L3 "a prompt-cache hit works and is measured"), through the L4
/// [`Scheduler`] and its prompt cache — the serving path, not a dump-only shortcut:
/// 1. turn 1: the case's prompt `P`, 8 greedy tokens `G` (the finished sequence and its
///    end-of-request recurrent checkpoint enter the prompt cache);
/// 2. turn 2 `Q = P + G + "\n\nAnd then?"` (a follow-up turn), **warm** on the turn-1 scheduler:
///    `reused_tokens` = the prefix restored (KV pages shared, GDN state from the exact checkpoint),
///    TTFT = submit → first selected token;
/// 3. **cold** = `Q` on a scheduler without a prompt cache: its TTFT is the baseline;
/// 4. **replay** = the warm run's computation done from scratch over a plain contiguous cache, along
///    the *same chunk path* (turn 1's prompt chunks and decode steps up to the restore point, then
///    `Q`'s remaining chunks). Reuse is correct when it changes nothing against the replay, so
///    `max_abs_logit_warm_vs_cold` / `greedy_identical` compare warm with the replay (first generated
///    position; the continuation). The one-shot cold run differs from both by the chunking alone
///    (another flash-attention / matmul path, ~0.1 logits after 64 layers, as in llama.cpp itself):
///    reported in `prompt_cache_detail.json`, not in the gate.
pub fn probe(
    lm: &dyn CausalLm,
    schedule: &'static dyn LayerSchedule,
    device: &Device,
    case: &golden::PromptCase,
    prompt: &[u32],
    n_ctx: usize,
    args: &DumpArgs,
) -> Result<(PromptCacheProbe, serde_json::Value)> {
    let mut follow = lm.tokenizer().encode("\n\nAnd then?", false)?;
    let n_gen = args.n_greedy.clamp(1, 32);
    let turn1_gen = 8;
    let ctx = n_ctx + turn1_gen + follow.len() + n_gen;
    let cfg = |cache: bool| SchedulerConfig {
        slots: SlotConfig {
            n_slots: 1,
            step_tokens: args.ubatch,
            prefill_chunk: args.ubatch,
        },
        n_ctx: ctx,
        page_tokens: 16,
        prompt_cache_pages: 4,
        prompt_cache: PromptCacheConfig {
            enabled: cache,
            ..PromptCacheConfig::default()
        },
        owner: "dump".into(),
        ..SchedulerConfig::default()
    };
    let mem = Arc::new(Unlimited);
    let mut warm_s = Scheduler::new(lm, schedule, cfg(true), device, mem.clone())?;
    let turn1 = run_request(&mut warm_s, lm, 1, prompt, turn1_gen)?;
    let mut q = prompt.to_vec();
    q.extend_from_slice(&turn1.tokens);
    q.append(&mut follow);
    let warm = run_request(&mut warm_s, lm, 3, &q, n_gen)?;
    drop(warm_s);
    let mut cold_s = Scheduler::new(lm, schedule, cfg(false), device, mem)?;
    let cold = run_request(&mut cold_s, lm, 2, &q, n_gen)?;
    drop(cold_s);
    let r = warm.cached_tokens;
    let mut chunks: Vec<std::ops::Range<usize>> = Vec::new();
    let mut s = 0;
    while s < r.min(prompt.len()) {
        let e = (s + args.ubatch).min(prompt.len());
        chunks.push(s..e.min(r));
        s = e;
    }
    for p in prompt.len()..r {
        chunks.push(p..p + 1);
    }
    let mut s = r;
    while s < q.len() {
        let e = (s + args.ubatch).min(q.len());
        chunks.push(s..e);
        s = e;
    }
    let layout = lm.cache_layout(schedule)?;
    let mut cache = ContiguousSequenceCache::new(&layout, ctx);
    let mut row = Vec::new();
    for c in chunks {
        row = forward_one(lm, schedule, &mut cache, &q[c], false, None)?;
    }
    let first = row.clone();
    let mut replay_tokens = Vec::with_capacity(n_gen);
    for g in 0..n_gen {
        let t = argmax(&row);
        replay_tokens.push(t);
        if g + 1 < n_gen {
            row = forward_one(lm, schedule, &mut cache, &[t], false, None)?;
        }
    }
    let max_abs = |a: &[f32], b: &[f32]| {
        if a.len() != b.len() || a.is_empty() {
            return f32::INFINITY;
        }
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let detail = serde_json::json!({
        "case": case.id,
        "turn1_prompt_tokens": prompt.len(),
        "turn1_generated": turn1.tokens,
        "turn2_prompt_tokens": q.len(),
        "reused_tokens": r,
        "warm_vs_replay": {
            "max_abs_logit": max_abs(&warm.first_logits, &first),
            "greedy_identical": warm.tokens == replay_tokens,
        },
        "warm_vs_one_shot_cold": {
            "max_abs_logit": max_abs(&warm.first_logits, &cold.first_logits),
            "greedy_identical": warm.tokens == cold.tokens,
            "note": "the one-shot cold prefill takes other chunk boundaries (path difference, not reuse)",
        },
        "ttft_ms": { "cold_one_shot": cold.ttft_ms, "warm": warm.ttft_ms },
    });
    let probe = PromptCacheProbe {
        case: case.id.clone(),
        prompt_tokens: q.len(),
        reused_tokens: r,
        cold_ttft_ms: cold.ttft_ms,
        warm_ttft_ms: warm.ttft_ms,
        max_abs_logit_warm_vs_cold: max_abs(&warm.first_logits, &first),
        greedy_identical: warm.tokens == replay_tokens,
    };
    Ok((probe, detail))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CUDA dump keeps its `GgmlCuda` oracle, CUDA bench runs what a default load serves; the CPU
    /// backends and the other GPU backends are unchanged.
    #[test]
    fn cuda_default_numerics() {
        assert_eq!(default_numerics("cuda", true), NumericsProfile::GgmlCuda);
        assert_eq!(
            default_numerics("cuda", false),
            LoadOptions::default().numerics
        );
        assert_eq!(default_numerics("cuda", false), NumericsProfile::F32);
        for oracle in [true, false] {
            assert_eq!(default_numerics("flex", oracle), NumericsProfile::GgmlCpu);
            assert_eq!(default_numerics("cpu", oracle), NumericsProfile::GgmlCpu);
            assert_eq!(default_numerics("metal", oracle), NumericsProfile::F32);
            assert_eq!(default_numerics("vulkan", oracle), NumericsProfile::F32);
        }
    }

    /// `exact` / `fast` / `default` are kernel presets (`KONYOK__NUMERICS`), not profiles: refused
    /// with a pointer to the preset knob.
    #[test]
    fn preset_words_are_refused_with_a_hint() {
        for w in ["exact", "fast", "default"] {
            let e = parse_numerics(w).unwrap_err().to_string();
            assert!(e.contains("KONYOK__NUMERICS"), "{w}: {e}");
        }
        assert_eq!(
            parse_numerics("GGML-CUDA").unwrap(),
            NumericsProfile::GgmlCuda
        );
    }

    /// M4-C3c accept (m4a 12-11; never edit with the row).
    #[test]
    fn launch_trace_file() {
        use konyok_backend::ltrace::{Disp, Rec};
        let dir = std::env::temp_dir().join(format!("konyok-lt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let recs = vec![
            Rec {
                w: "ops.rms_norm".into(),
                a: vec![1, 2],
                d: vec![Disp {
                    name: "k".into(),
                    grid: [1, 1, 1],
                    sizes: vec![4],
                    info: vec![],
                }],
            },
            Rec {
                w: "q.pairs".into(),
                a: vec![],
                d: vec![],
            },
        ];
        let f = write_launch_trace(&dir, "c0", "decode", &recs).unwrap();
        assert_eq!(f, dir.join("c0.decode.jsonl"));
        let text = std::fs::read_to_string(&f).unwrap();
        let back: Vec<Rec> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(back, recs);
        let e = write_launch_trace(&dir, "c0", "prefill", &[]).unwrap();
        assert_eq!(std::fs::read_to_string(e).unwrap(), "");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn args(model: PathBuf, prompts: PathBuf, out: PathBuf) -> DumpArgs {
        DumpArgs {
            model,
            prompts,
            out,
            device: "flex".into(),
            numerics: None,
            n_logits: 8,
            n_tail: 4,
            n_greedy: 6,
            top_k: 3,
            ubatch: 16,
            ctx: None,
            only: Vec::new(),
            taps: vec!["l_out".into(), "result_norm".into()],
            tap_rows: Some(4),
            prompt_cache_probe: true,
            kernel_force: Vec::new(),
            notes: None,
            profile: None,
            trace: None,
        }
    }

    /// The dump of the tiny qwen35 model honours the golden-dir contract, reproduces itself and
    /// the prompt-cache probe hits through the scheduler without changing the result.
    #[test]
    fn dump_writes_the_golden_contract_and_the_probe_hits() {
        crate::cmd::plugins::linked_plugins();
        let dir = konyok_testkit::tiny::scratch_dir("dump");
        let model = konyok_testkit::tiny::qwen35::write(&dir, 5).unwrap();
        let prompts = dir.join("p.jsonl");
        std::fs::write(
            &prompts,
            "{\"id\": \"a\", \"text\": \"the hell in the end, the hello and the rest of it\"}\n\
             {\"id\": \"b\", \"text\": \"Привет мир\"}\n",
        )
        .unwrap();
        let run = |out: &str| {
            let a = args(model.clone(), prompts.clone(), dir.join(out));
            dump(&a).unwrap()
        };
        let summary = run("one");
        let d = golden::Dump::open(&dir.join("one")).unwrap();
        assert_eq!(d.index.cases.len(), 2);
        assert!(
            d.header_problems().unwrap().is_empty(),
            "{:?}",
            d.header_problems()
        );
        let (h, l) = d.logits("a").unwrap();
        assert_eq!(h.shape, vec![8, d.index.n_vocab]);
        assert_eq!(l.len(), 8 * d.index.n_vocab);
        let (ht, _) = d.logits_tail("a").unwrap();
        assert_eq!(ht.first_position, Some(h.tokens.len() - 4));
        let g = d.greedy("a").unwrap();
        assert_eq!(g.tokens.len(), 6);
        assert_eq!(g.top[0][0].0, g.tokens[0]);
        assert!(d.tap("a", "l_out-3").is_ok());
        assert!(d.tap("a", "result_norm").is_ok());
        run("two");
        let d2 = golden::Dump::open(&dir.join("two")).unwrap();
        assert_eq!(d2.logits("a").unwrap().1, l);
        assert_eq!(d2.greedy("a").unwrap().tokens, g.tokens);
        let probe = d.prompt_cache().unwrap();
        assert!(probe.reused_tokens > 0, "{probe:?}");
        assert!(probe.greedy_identical, "{probe:?}");
        assert_eq!(probe.max_abs_logit_warm_vs_cold, 0.0, "{probe:?}");
        assert!(dir.join("one/prompt_cache_detail.json").exists());
        assert!(summary["prompt_cache"]["reused_tokens"].as_u64().unwrap() > 0);
        let mut bad = args(model.clone(), prompts.clone(), dir.join("bad"));
        bad.only = vec!["nope".into()];
        assert!(dump(&bad).is_err());
        let mut bad = args(model, prompts, dir.join("bad"));
        bad.numerics = Some("fp7".into());
        assert!(dump(&bad).is_err());
        konyok_testkit::tiny::cleanup(&dir);
    }

    #[test]
    fn greedy_helpers_match_hh_dump() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(
            top_k(&[1.0, 3.0, 3.0, 2.0], 3),
            vec![(1, 3.0), (2, 3.0), (3, 2.0)]
        );
        assert_eq!(top_k(&[1.0], 4), vec![(0, 1.0)]);
    }
}
