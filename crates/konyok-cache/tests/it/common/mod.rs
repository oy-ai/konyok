// SPDX-License-Identifier: Apache-2.0

//! A fake hybrid causal LM for the cache and scheduler tests: KV attention layers, a recurrent
//! (GDN-like) layer and a stateless layer, run under the sequential or a looped schedule.
//!
//! Everything is computed on the host token by token in a fixed order, so the outputs are
//! bit-for-bit independent of how a sequence is chunked or batched: a chunked prefill, a prompt-
//! cache restore and a one-shot cold run must give identical logits. The model reads KV through
//! `pages()` when the cache offers it (and checks it against `view()`), otherwise through `view()`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    dead_code,
    clippy::needless_range_loop
)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_cache::{SelectOutcome, SlotId, TokenSelector};
use konyok_core::{DType, Error, Plugin, Result, register};
use konyok_graph::schedule::Step;
use konyok_graph::{
    CacheLayout, CausalLm, ForwardBatch, ForwardCtx, ForwardOutput, LayerCacheKind, LayerSchedule,
    PagedView, ScheduleRegistry, ScheduleRun, SeqChunk, SequenceCache, check_step,
};
use konyok_tokenizer::{SpecialTokens, TokenId, Tokenizer};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub const VOCAB: usize = 40;
/// A token that makes the model panic (never chosen by the greedy selector).
pub const POISON: TokenId = (VOCAB - 1) as TokenId;
pub const D: usize = 8;
pub const H_KV: usize = 2;
pub const HD: usize = 4;
pub const S: usize = 4;

pub fn dev() -> Device {
    konyok_backend::open(&"flex".parse().unwrap()).unwrap()
}

/// Layers `lo..=hi` run `times` times, each visit with its own cache slot.
#[derive(Debug)]
pub struct LoopedBand {
    lo: usize,
    hi: usize,
    times: usize,
}

pub const LOOPED: LoopedBand = LoopedBand {
    lo: 1,
    hi: 2,
    times: 2,
};

impl Plugin for LoopedBand {
    fn id(&self) -> &'static str {
        "test_cache_looped_band"
    }
}

impl LoopedBand {
    fn order(&self, n_layers: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.lo.min(n_layers)).collect();
        if self.hi < n_layers {
            for _ in 0..self.times {
                v.extend(self.lo..=self.hi);
            }
            v.extend(self.hi + 1..n_layers);
        }
        v
    }
}

struct LoopedRun {
    order: Vec<usize>,
    next: usize,
}

impl ScheduleRun for LoopedRun {
    fn next(&mut self, _hidden: &Tensor<2>) -> Result<Option<Step>> {
        let Some(&layer) = self.order.get(self.next) else {
            return Ok(None);
        };
        let s = Step {
            layer,
            cache_slot: self.next,
            active: None,
        };
        self.next += 1;
        Ok(Some(s))
    }
}

impl LayerSchedule for LoopedBand {
    fn slot_layers(&self, n_layers: usize) -> Vec<usize> {
        self.order(n_layers)
    }

    fn start(&self, n_layers: usize) -> Result<Box<dyn ScheduleRun>> {
        if n_layers == 0 {
            return Err(Error::InvalidInput("0 layers".into()));
        }
        Ok(Box::new(LoopedRun {
            order: self.order(n_layers),
            next: 0,
        }))
    }
}

register!(ScheduleRegistry, LOOPED);

pub fn looped() -> &'static dyn LayerSchedule {
    ScheduleRegistry::require("test_cache_looped_band").unwrap()
}

pub fn sequential() -> &'static dyn LayerSchedule {
    ScheduleRegistry::require("sequential").unwrap()
}

#[derive(Debug)]
pub struct FakeTok(SpecialTokens);

impl Tokenizer for FakeTok {
    fn encode(&self, text: &str, _: bool) -> Result<Vec<TokenId>> {
        Ok(text.bytes().map(|b| u32::from(b) % VOCAB as u32).collect())
    }
    fn decode(&self, ids: &[TokenId], _: bool) -> Result<String> {
        Ok(ids
            .iter()
            .map(|&i| char::from(b'a' + (i % 26) as u8))
            .collect())
    }
    fn token_bytes(&self, id: TokenId) -> Result<Vec<u8>> {
        Ok(vec![id as u8])
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn special(&self) -> &SpecialTokens {
        &self.0
    }
    fn chat_template(&self) -> Option<&str> {
        None
    }
}

fn w(seed: usize, i: usize, j: usize) -> f32 {
    let mut x = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((i as u64) << 32 | j as u64);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    ((x % 2001) as f32 / 1000.0 - 1.0) * 0.6
}

fn emb(tok: TokenId, j: usize) -> f32 {
    ((tok as f32) * 0.37 + (j as f32) * 1.3).sin()
}

/// The fake model: physical layers `kinds`.
pub struct FakeLm {
    pub kinds: Vec<LayerCacheKind>,
    tok: FakeTok,
    /// Forward calls (batches) seen.
    pub forwards: AtomicUsize,
    /// Largest batch (sequences) seen.
    pub max_batch: AtomicUsize,
    /// Forwards that ran a chunk of several tokens beside another sequence.
    pub mixed: AtomicUsize,
    /// Forwards that read KV through `pages()`.
    pub paged_reads: AtomicUsize,
    /// What [`CausalLm::lost_work`] says.
    pub lost: AtomicUsize,
}

impl FakeLm {
    /// Attention, recurrent, attention, stateless.
    pub fn hybrid() -> FakeLm {
        FakeLm::with_kinds(vec![kv(), rec(), kv(), LayerCacheKind::None])
    }

    /// Attention only (prompt-cache restores at any position).
    pub fn kv_only() -> FakeLm {
        FakeLm::with_kinds(vec![kv(), LayerCacheKind::None, kv()])
    }

    pub fn with_kinds(kinds: Vec<LayerCacheKind>) -> FakeLm {
        FakeLm {
            kinds,
            tok: FakeTok(SpecialTokens::default()),
            forwards: AtomicUsize::new(0),
            max_batch: AtomicUsize::new(0),
            mixed: AtomicUsize::new(0),
            paged_reads: AtomicUsize::new(0),
            lost: AtomicUsize::new(0),
        }
    }
}

pub fn kv() -> LayerCacheKind {
    LayerCacheKind::Kv {
        n_head_kv: H_KV,
        head_dim: HD,
        dtype: DType::F16,
        rotation: None,
    }
}

pub fn rec() -> LayerCacheKind {
    LayerCacheKind::Recurrent {
        conv_elems: D,
        state_elems: S * S,
    }
}

fn host<const N: usize>(t: Tensor<N>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

/// Gather `[H_KV, len, HD]` (flattened) from a paged view on the host.
fn gather_pages(pv: &PagedView) -> (Vec<f32>, Vec<f32>) {
    let [_, h, pt, d] = pv.k_pool.dims();
    let kp = host(pv.k_pool.clone());
    let vp = host(pv.v_pool.clone());
    let mut k = vec![0.0; h * pv.len * d];
    let mut v = vec![0.0; h * pv.len * d];
    for hh in 0..h {
        for t in 0..pv.len {
            let page = pv.block_table[t / pt] as usize;
            let row = t % pt;
            for x in 0..d {
                let src = ((page * h + hh) * pt + row) * d + x;
                k[(hh * pv.len + t) * d + x] = kp[src];
                v[(hh * pv.len + t) * d + x] = vp[src];
            }
        }
    }
    (k, v)
}

impl FakeLm {
    fn kv_layer(
        &self,
        layer: usize,
        slot: usize,
        hidden: &mut [Vec<f32>],
        pos0: usize,
        cache: &mut dyn SequenceCache,
        d: &Device,
    ) -> Result<()> {
        let t = hidden.len();
        let mut k = vec![0.0f32; H_KV * t * HD];
        let mut v = vec![0.0f32; H_KV * t * HD];
        for (i, hrow) in hidden.iter().enumerate() {
            for h in 0..H_KV {
                for x in 0..HD {
                    let (mut ks, mut vs) = (0.0f32, 0.0f32);
                    for j in 0..D {
                        ks += w(layer * 10 + 1, h * HD + x, j) * hrow[j];
                        vs += w(layer * 10 + 2, h * HD + x, j) * hrow[j];
                    }
                    k[(h * t + i) * HD + x] = ks;
                    v[(h * t + i) * HD + x] = vs;
                }
            }
        }
        let layer_cache = cache.kv(slot)?;
        layer_cache.append(
            Tensor::from_data(TensorData::new(k, [H_KV, t, HD]), d),
            Tensor::from_data(TensorData::new(v, [H_KV, t, HD]), d),
        )?;
        let len = layer_cache.len();
        if len != pos0 + t {
            return Err(Error::Internal(format!(
                "KV slot {slot} holds {len}, expected {}",
                pos0 + t
            )));
        }
        let (keys, vals) = match layer_cache.pages() {
            Some(pv) => {
                pv.validate(H_KV, HD)?;
                self.paged_reads.fetch_add(1, Ordering::Relaxed);
                let (pk, pvv) = gather_pages(&pv);
                let (vk, vv) = layer_cache.view()?;
                if host(vk) != pk || host(vv) != pvv {
                    return Err(Error::Internal("pages() and view() disagree".into()));
                }
                (pk, pvv)
            }
            None => {
                let (vk, vv) = layer_cache.view()?;
                (host(vk), host(vv))
            }
        };
        let scale = 1.0 / (HD as f32).sqrt();
        for (i, hrow) in hidden.iter_mut().enumerate() {
            let p = pos0 + i;
            let mut out = [0.0f32; H_KV * HD];
            for h in 0..H_KV {
                let mut q = [0.0f32; HD];
                for x in 0..HD {
                    for j in 0..D {
                        q[x] += w(layer * 10 + 3, h * HD + x, j) * hrow[j];
                    }
                }
                let mut scores = Vec::with_capacity(p + 1);
                let mut m = f32::NEG_INFINITY;
                for jj in 0..=p {
                    let mut s = 0.0f32;
                    for x in 0..HD {
                        s += q[x] * keys[(h * len + jj) * HD + x];
                    }
                    let s = s * scale;
                    m = m.max(s);
                    scores.push(s);
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    sum += *s;
                }
                for (jj, s) in scores.iter().enumerate() {
                    for x in 0..HD {
                        out[h * HD + x] += s / sum * vals[(h * len + jj) * HD + x];
                    }
                }
            }
            for j in 0..D {
                let mut o = 0.0f32;
                for (x, ov) in out.iter().enumerate() {
                    o += w(layer * 10 + 4, j, x) * ov;
                }
                hrow[j] += o;
            }
        }
        Ok(())
    }

    fn rec_layer(
        &self,
        layer: usize,
        slot: usize,
        hidden: &mut [Vec<f32>],
        cache: &mut dyn SequenceCache,
        d: &Device,
    ) -> Result<()> {
        let st = cache.state(slot)?;
        let (mut conv, mut s) = match st.get()? {
            Some((c, s)) => (host(c), host(s)),
            None => (vec![0.0; D], vec![0.0; S * S]),
        };
        for hrow in hidden.iter_mut() {
            for j in 0..D {
                conv[j] = 0.5 * conv[j] + hrow[j];
            }
            let k: Vec<f32> = (0..S).map(|i| conv[i].tanh()).collect();
            let v: Vec<f32> = (0..S).map(|i| conv[S + i] * w(layer, i, 0)).collect();
            for a in 0..S {
                for b in 0..S {
                    s[a * S + b] = 0.9 * s[a * S + b] + k[a] * v[b];
                }
            }
            for b in 0..S {
                let mut o = 0.0f32;
                for a in 0..S {
                    o += s[a * S + b] * k[a];
                }
                hrow[b] += o;
            }
        }
        st.set(
            Tensor::from_data(TensorData::new(conv, [1, D]), d),
            Tensor::from_data(TensorData::new(s, [1, S, S]), d),
        )
    }
}

impl CausalLm for FakeLm {
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        CacheLayout::for_schedule(&self.kinds, schedule)
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tok
    }

    fn lost_work(&self) -> u64 {
        self.lost.load(Ordering::Relaxed) as u64
    }

    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        self.forwards.fetch_add(1, Ordering::Relaxed);
        self.max_batch
            .fetch_max(batch.seqs.len(), Ordering::Relaxed);
        if batch.seqs.len() > 1 && batch.seqs.iter().any(|seq| seq.tokens.len() > 1) {
            self.mixed.fetch_add(1, Ordering::Relaxed);
        }
        if caches.len() != batch.seqs.len() {
            return Err(Error::Internal("caches/seqs".into()));
        }
        let d = dev();
        let n_layers = self.kinds.len();
        let slots = ctx.schedule.slot_layers(n_layers);
        let mut logits = Vec::new();
        for (seq, cache) in batch.seqs.iter().zip(caches.iter_mut()) {
            if seq.tokens.contains(&POISON) {
                panic!("poisoned token in the batch");
            }
            if seq.tokens.iter().any(|&t| t as usize >= VOCAB) {
                return Err(Error::InvalidInput("token out of range".into()));
            }
            if cache.n_past() != seq.pos0 {
                return Err(Error::Internal("pos0 != n_past".into()));
            }
            let t = seq.tokens.len();
            let mut hidden: Vec<Vec<f32>> = seq
                .tokens
                .iter()
                .map(|&tok| (0..D).map(|j| emb(tok, j)).collect())
                .collect();
            let probe = Tensor::<2>::zeros([t, D], &d);
            let mut run = ctx.schedule.start(n_layers)?;
            while let Some(step) = run.next(&probe)? {
                check_step(&step, &slots, t)?;
                match &self.kinds[step.layer] {
                    LayerCacheKind::Kv { .. } => self.kv_layer(
                        step.layer,
                        step.cache_slot,
                        &mut hidden,
                        seq.pos0,
                        &mut **cache,
                        &d,
                    )?,
                    LayerCacheKind::Recurrent { .. } => {
                        self.rec_layer(step.layer, step.cache_slot, &mut hidden, &mut **cache, &d)?
                    }
                    LayerCacheKind::Rows { .. } | LayerCacheKind::None => {
                        for h in hidden.iter_mut() {
                            for x in h.iter_mut() {
                                *x = x.tanh() * 1.5;
                            }
                        }
                    }
                }
            }
            cache.advance(t)?;
            let rows = if seq.all_logits { t } else { 1 };
            let mut out = Vec::with_capacity(rows * VOCAB);
            for h in &hidden[t - rows..] {
                for tok in 0..VOCAB {
                    let mut s = 0.0f32;
                    for j in 0..D {
                        s += h[j] * emb(tok as TokenId, j);
                    }
                    out.push(s * 3.0);
                }
            }
            logits.push(Tensor::from_data(TensorData::new(out, [rows, VOCAB]), &d));
        }
        Ok(ForwardOutput { logits })
    }
}

/// Greedy over every token but [`POISON`] (lowest id on ties); records the logits it saw.
pub struct Greedy {
    pub log: Arc<Mutex<Vec<Vec<f32>>>>,
    /// Panic when asked for the n-th token (selector failure isolation).
    pub panic_at: Option<usize>,
    /// Choose [`POISON`] as the n-th token: the decode row that takes it panics in the model.
    pub poison_at: Option<usize>,
}

impl Greedy {
    pub fn new() -> (Greedy, Arc<Mutex<Vec<Vec<f32>>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (
            Greedy {
                log: log.clone(),
                panic_at: None,
                poison_at: None,
            },
            log,
        )
    }
}

pub fn argmax(l: &[f32]) -> TokenId {
    let mut best = 0;
    for (i, &x) in l.iter().enumerate().take(VOCAB - 1) {
        if x > l[best] {
            best = i;
        }
    }
    best as TokenId
}

impl TokenSelector for Greedy {
    fn select(&mut self, _slot: SlotId, logits: Tensor<2>) -> Result<SelectOutcome> {
        let l = host(logits);
        let mut log = self.log.lock().unwrap();
        if self.panic_at == Some(log.len()) {
            panic!("selector failure");
        }
        let id = match self.poison_at {
            Some(at) if at == log.len() => POISON,
            _ => argmax(&l),
        };
        log.push(l);
        Ok(SelectOutcome::Token { id, logprob: None })
    }
}

/// A cold reference run without the scheduler: the prompt in chunks of `chunk` tokens (one
/// forward each), then `n` greedy tokens one by one. Returns (tokens, logits per generated token).
pub fn direct(
    lm: &FakeLm,
    schedule: &dyn LayerSchedule,
    cache: &mut dyn SequenceCache,
    prompt: &[TokenId],
    chunk: usize,
    n: usize,
) -> (Vec<TokenId>, Vec<Vec<f32>>) {
    let mut ctx = ForwardCtx {
        schedule,
        tap: None,
    };
    let mut last = None;
    for c in prompt.chunks(chunk) {
        let batch = ForwardBatch {
            seqs: vec![SeqChunk {
                tokens: c.to_vec(),
                pos0: cache.n_past(),
                all_logits: false,
                adapter: None,
                media: Vec::new(),
            }],
        };
        let mut out = lm.forward(&batch, &mut [&mut *cache], &mut ctx).unwrap();
        last = out.logits.pop();
    }
    let mut toks = Vec::new();
    let mut logs = Vec::new();
    let mut l = host(last.unwrap());
    for i in 0..n {
        let id = argmax(&l);
        toks.push(id);
        logs.push(l.clone());
        if i + 1 == n {
            break;
        }
        let batch = ForwardBatch {
            seqs: vec![SeqChunk {
                tokens: vec![id],
                pos0: cache.n_past(),
                all_logits: false,
                adapter: None,
                media: Vec::new(),
            }],
        };
        let mut out = lm.forward(&batch, &mut [&mut *cache], &mut ctx).unwrap();
        l = host(out.logits.pop().unwrap());
    }
    (toks, logs)
}

/// A deterministic prompt of `n` tokens (never [`POISON`]).
pub fn prompt(seed: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32)
        .map(|i| {
            (i.wrapping_mul(7).wrapping_add(seed.wrapping_mul(13)) ^ (i >> 3)) % (VOCAB as u32 - 1)
        })
        .collect()
}
