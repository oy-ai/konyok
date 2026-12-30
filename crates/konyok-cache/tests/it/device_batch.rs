// SPDX-License-Identifier: Apache-2.0

//! BAT-05: the scheduler of a device model with several sequences (slots): each step runs the
//! decode rounds of every decoding slot, then one prefill chunk ([`konyok_cache::dstep::plan`]);
//! every request gives its solo tokens; a one-slot device makes exactly the device calls of
//! `device::run` request after request; a cancelled request ends quietly and frees its slot.

use crate::common;

use crate::dev::Dev;
use burn::tensor::Tensor;
use common::{FakeLm, looped};
use konyok_cache::device::{Job, Live, run};
use konyok_cache::persist::DiskOpts;
use konyok_cache::snap::{CacheOpts, PromptCache};
use konyok_cache::{
    Event, FinishReason, MemoryReservation, PromptCacheConfig, Scheduler, SchedulerConfig,
    SelectOutcome, SeqRequest, SlotConfig, SlotId, SlotState, StepReport, TokenSelector, Unlimited,
};
use konyok_core::{Bytes, Error, Result};
use konyok_graph::{
    CacheLayout, CausalLm, DeviceDecode, DeviceSampling, DraftSrc, ForwardBatch, ForwardCtx,
    ForwardOutput, LayerSchedule, SectionLayout, SequenceCache, Snap, Verified, VerifyCall,
};
use konyok_tokenizer::{TokenId, Tokenizer};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Device calls: (slot, call, rows).
type Log = Arc<Mutex<Vec<(usize, &'static str, usize)>>>;

/// Several [`Dev`] sequences behind one device; every call is logged with its slot.
struct Slots {
    devs: Vec<Dev>,
    cur: usize,
    log: Log,
    /// The slots whose rows the last call ran: only they can draft.
    ran: Vec<usize>,
    /// The most drafts of a request in a shared call.
    shared_drafts: usize,
}

impl Slots {
    fn new(n: usize) -> (Slots, Log) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (
            Slots {
                devs: (0..n).map(|_| Dev::new()).collect(),
                cur: 0,
                log: log.clone(),
                ran: Vec::new(),
                shared_drafts: usize::MAX,
            },
            log,
        )
    }
    fn d(&mut self) -> &mut Dev {
        &mut self.devs[self.cur]
    }
    fn note(&self, what: &'static str, rows: usize) {
        self.log.lock().unwrap().push((self.cur, what, rows));
    }
}

impl DeviceDecode for Slots {
    fn pos(&self) -> usize {
        self.devs[self.cur].pos()
    }
    fn n_ctx(&self) -> usize {
        self.devs[self.cur].n_ctx()
    }
    fn n_vocab(&self) -> usize {
        self.devs[self.cur].n_vocab()
    }
    fn chunk(&self) -> usize {
        self.devs[self.cur].chunk()
    }
    fn truncate(&mut self, pos: usize) {
        self.d().truncate(pos)
    }
    fn prefill(
        &mut self,
        toks: &[TokenId],
        rows: Option<&konyok_media::Rows>,
        last: bool,
        samp: Option<DeviceSampling>,
        uni: &[f32],
    ) -> Result<Vec<f32>> {
        self.note("prefill", toks.len());
        self.ran = vec![self.cur];
        self.d().prefill(toks, rows, last, samp, uni)
    }
    fn chosen(&self) -> TokenId {
        self.devs[self.cur].chosen()
    }
    fn stretch(&mut self, last: TokenId, n: usize, uni: &[f32]) -> Result<Vec<TokenId>> {
        self.note("stretch", n);
        self.ran = vec![self.cur];
        self.d().stretch(last, n, uni)
    }
    fn verify(&mut self, toks: &[TokenId], drafts: bool, uni: &[f32]) -> Result<Verified> {
        self.ran = vec![self.cur];
        self.d().verify(toks, drafts, uni)
    }
    fn verify_cap(&self, m: usize) -> usize {
        self.devs[self.cur].verify_cap(m)
    }
    fn draft(
        &mut self,
        src: DraftSrc,
        last: TokenId,
        n: usize,
    ) -> Result<(Vec<TokenId>, Vec<f32>)> {
        if !self.ran.contains(&self.cur) {
            return Err(Error::InvalidInput("not the rows of the last call".into()));
        }
        self.note("draft", n);
        self.d().draft(src, last, n)
    }
    fn shared_drafts(&self, most: usize) -> usize {
        most.min(self.shared_drafts)
    }
    fn will_draft(&mut self, on: bool) {
        self.note("will_draft", usize::from(on));
    }
    fn align(&self) -> usize {
        self.devs[self.cur].align()
    }
    fn window(&self) -> usize {
        self.devs[self.cur].window()
    }
    fn export(&mut self, lo: usize, hi: usize) -> Result<Snap> {
        self.d().export(lo, hi)
    }
    fn import(&mut self, s: &Snap, p: usize) -> Result<()> {
        self.d().import(s, p)
    }
    fn resume_point(&self, shared: usize) -> usize {
        self.devs[self.cur].resume_point(shared)
    }
    fn snapshot_point(&self) -> Option<usize> {
        self.devs[self.cur].snapshot_point()
    }
    fn snapshot_bytes(&self, lo: usize, hi: usize) -> Option<usize> {
        self.devs[self.cur].snapshot_bytes(lo, hi)
    }
    fn snapshot_layout(&self) -> Vec<SectionLayout> {
        self.devs[self.cur].snapshot_layout()
    }
    fn fixed_kernels(&self) -> Option<String> {
        self.devs[self.cur].fixed_kernels()
    }
    /// Logged as one call of the first slot, `rows` = its slots.
    fn verify_many(&mut self, calls: &[VerifyCall<'_>]) -> Result<Vec<Verified>> {
        self.select(calls[0].slot)?;
        let rows: usize = calls.iter().map(|call| call.toks.len()).sum();
        assert!(rows <= self.call_rows(), "a call of {rows} rows");
        self.note("verify_many", calls.len());
        self.note("fast", calls.iter().filter(|call| call.fast).count());
        calls
            .iter()
            .map(|call| {
                self.select(call.slot)?;
                if call.logits {
                    let logits = self.d().prefill(call.toks, None, true, None, &[])?;
                    return Ok(Verified {
                        chosen: vec![0],
                        logits,
                        ..Verified::default()
                    });
                }
                self.verify(call.toks, call.drafts, call.uni)
            })
            .collect::<Result<_>>()
            .inspect(|_| self.ran = calls.iter().map(|call| call.slot).collect())
    }
    fn slots(&self) -> usize {
        self.devs.len()
    }
    fn call_rows(&self) -> usize {
        self.devs.len().max(8)
    }
    fn select(&mut self, slot: usize) -> Result<()> {
        if slot >= self.devs.len() {
            return Err(Error::InvalidInput(format!("slot {slot}")));
        }
        self.cur = slot;
        Ok(())
    }
}

/// A model whose requests run on its device.
struct DevLm {
    fake: FakeLm,
    dev: Mutex<Box<dyn DeviceDecode>>,
}

impl DevLm {
    fn new(dev: Box<dyn DeviceDecode>) -> DevLm {
        DevLm {
            fake: FakeLm::kv_only(),
            dev: Mutex::new(dev),
        }
    }
}

impl CausalLm for DevLm {
    fn device(&self) -> Option<&Mutex<Box<dyn DeviceDecode>>> {
        Some(&self.dev)
    }
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        self.fake.cache_layout(schedule)
    }
    fn tokenizer(&self) -> &dyn Tokenizer {
        self.fake.tokenizer()
    }
    fn forward(
        &self,
        _: &ForwardBatch,
        _: &mut [&mut dyn SequenceCache],
        _: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        Err(Error::Internal(
            "a device model has no batched forward".into(),
        ))
    }
}

/// Greedy on host logits, or greedy on the device.
struct Sel {
    device: bool,
}

impl TokenSelector for Sel {
    fn select(&mut self, _: SlotId, _: Tensor<2>) -> Result<SelectOutcome> {
        Err(Error::Internal("host rows only".into()))
    }
    fn select_host(&mut self, _: SlotId, logits: &[f32]) -> Option<Result<SelectOutcome>> {
        let id = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        Some(Ok(SelectOutcome::Token { id, logprob: None }))
    }
    fn device_sampling(&self) -> Option<DeviceSampling> {
        self.device.then_some(DeviceSampling {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            ban: [konyok_graph::NO_BAN; konyok_graph::BAN_MAX],
        })
    }
    fn accept_chosen(&mut self, _: SlotId, id: u32) -> Result<SelectOutcome> {
        Ok(SelectOutcome::Token { id, logprob: None })
    }
}

/// Takes the device's choice for its first `on_device` tokens, then chooses on its logits: the
/// token after the best one.
struct Switch {
    on_device: usize,
}

impl TokenSelector for Switch {
    fn select(&mut self, _: SlotId, _: Tensor<2>) -> Result<SelectOutcome> {
        Err(Error::Internal("host rows only".into()))
    }
    fn select_host(&mut self, slot: SlotId, logits: &[f32]) -> Option<Result<SelectOutcome>> {
        assert_eq!(self.on_device, 0, "logits before the switch");
        let best = Sel { device: false }.select_host(slot, logits);
        best.map(|chosen| match chosen? {
            SelectOutcome::Token { id, logprob } => Ok(SelectOutcome::Token {
                id: (id + 1) % crate::dev::VOCAB,
                logprob,
            }),
            other => Ok(other),
        })
    }
    fn device_sampling(&self) -> Option<DeviceSampling> {
        let device = self.on_device > 0;
        Sel { device }.device_sampling()
    }
    fn accept_chosen(&mut self, _: SlotId, id: u32) -> Result<SelectOutcome> {
        self.on_device -= 1;
        Ok(SelectOutcome::Token { id, logprob: None })
    }
}

/// The `count` tokens a [`Switch`] gives after `prompt`.
fn switched(prompt: &[u32], count: usize, on_device: usize) -> Vec<u32> {
    let mut device = Dev::new();
    for chunk in prompt.chunks(64) {
        device.prefill(chunk, None, false, None, &[]).unwrap();
    }
    (0..count)
        .map(|at| {
            let shift = u32::from(at >= on_device);
            let token = (device.chosen() + shift) % crate::dev::VOCAB;
            device.prefill(&[token], None, false, None, &[]).unwrap();
            token
        })
        .collect()
}

fn cfg() -> SchedulerConfig {
    SchedulerConfig {
        slots: SlotConfig {
            n_slots: 1,
            step_tokens: 64,
            prefill_chunk: 64,
        },
        n_ctx: 4096,
        page_tokens: 16,
        kv_pages: None,
        prompt_cache_pages: 0,
        max_queue: 16,
        prompt_cache: PromptCacheConfig {
            enabled: false,
            ..PromptCacheConfig::default()
        },
        owner: "devbatch".into(),
        speculative: Default::default(),
    }
}

fn req(id: u64, prompt: Vec<u32>, n: usize, device: bool) -> SeqRequest {
    SeqRequest {
        id,
        prompt,
        max_tokens: n,
        selector: Box::new(Sel { device }),
        adapter: None,
        lease: None,
        use_prompt_cache: true,
        fast: false,
        drafter: None,
        stream: None,
        media: Vec::new(),
    }
}

fn prompt(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (seed * 7919 + i * 31) % 50_000)
        .collect()
}

#[derive(Debug, Default)]
struct Outcome {
    tokens: Vec<u32>,
    finished: Option<(FinishReason, usize)>,
    failed: bool,
}

fn collect(reports: &[StepReport]) -> BTreeMap<u64, Outcome> {
    let mut out: BTreeMap<u64, Outcome> = BTreeMap::new();
    for r in reports {
        for e in &r.events {
            let o = out.entry(e.request()).or_default();
            match e {
                Event::Token { id, .. } => o.tokens.push(*id),
                Event::Finished { reason, stats, .. } => {
                    o.finished = Some((*reason, stats.generated))
                }
                Event::Failed { .. } => o.failed = true,
            }
        }
    }
    out
}

/// (prompt, max tokens, device-chosen)
fn work() -> Vec<(Vec<u32>, usize, bool)> {
    vec![
        (prompt(1, 17), 40, true),
        (prompt(2, 150), 9, false),
        (prompt(3, 300), 70, true),
        (prompt(4, 5), 3, false),
        (prompt(5, 90), 12, true),
        (prompt(6, 64), 33, false),
    ]
}

#[test]
fn slots_interleave_and_every_request_gets_its_solo_tokens() {
    let (slots, log) = Slots::new(3);
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    let w = work();
    for (i, (p, n, d)) in w.iter().enumerate() {
        sc.submit(req(i as u64, p.clone(), *n, *d)).unwrap();
    }
    let reports = sc.run_until_idle(&lm, 1000).unwrap();
    assert!(sc.is_idle());
    let out = collect(&reports);
    for (i, (p, n, _)) in w.iter().enumerate() {
        let o = &out[&(i as u64)];
        assert!(!o.failed, "request {i}");
        assert_eq!(o.tokens, Dev::greedy(p, *n), "request {i}");
        assert_eq!(o.finished, Some((FinishReason::Length, *n)), "request {i}");
    }
    let (mut together, mut busy) = (0, 0);
    for r in &reports {
        let f = r
            .planned
            .iter()
            .position(|p| p.is_prefill)
            .unwrap_or(r.planned.len());
        assert!(r.planned[f..].len() <= 1, "{:?}", r.planned);
        assert!(r.planned[f..].iter().all(|p| p.n_tokens <= 64));
        assert!(r.planned.iter().all(|p| (p.slot.0 as usize) < 3));
        let dec = r.planned[..f].len();
        if dec >= 2 {
            together += 1;
        }
        if dec >= 1 && f < r.planned.len() {
            busy += 1;
        }
    }
    assert!(together > 0, "no step decoded two slots");
    assert!(busy > 0, "no step decoded while a prompt was prefilled");
    let log = log.lock().unwrap();
    let pre: Vec<usize> = log
        .iter()
        .filter(|c| c.1 == "prefill" && c.2 > 1)
        .map(|c| c.0)
        .collect();
    assert!(pre.windows(2).any(|w| w[0] != w[1]), "{pre:?}");
}

#[test]
fn one_slot_makes_the_calls_of_device_run() {
    let w = work();
    let lm = DevLm::new(Box::new(Slots::new(1).0));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    for (i, (p, n, d)) in w.iter().enumerate() {
        sc.submit(req(i as u64, p.clone(), *n, *d)).unwrap();
    }
    let reports = sc.run_until_idle(&lm, 1000).unwrap();
    let out = collect(&reports);
    let mut solo = Dev::new();
    let mut live = Live {
        keys: Vec::new(),
        cache: PromptCache::new(CacheOpts::default()),
        disk: None,
    };
    for (i, (p, n, d)) in w.iter().enumerate() {
        let mut toks = Vec::new();
        let mut emit = |e: Event| {
            if let Event::Token { id, .. } = e {
                toks.push(id);
            }
        };
        let job = Job {
            request: i as u64,
            slot: SlotId(0),
            prompt: p,
            media: &[],
            max_tokens: *n,
            use_cache: true,
            selector: &mut Sel { device: *d },
            stream: None,
            cancelled: &|| false,
            emit: &mut emit,
        };
        run(&mut solo, None, &mut live, job).unwrap();
        assert_eq!(out[&(i as u64)].tokens, toks, "request {i}");
    }
    let order: Vec<u64> = reports
        .iter()
        .flat_map(|r| r.events.iter())
        .filter(|e| matches!(e, Event::Finished { .. }))
        .map(Event::request)
        .collect();
    assert_eq!(order, (0..w.len() as u64).collect::<Vec<_>>());
    let mut g = lm.dev.lock().unwrap();
    assert_eq!(g.pos(), solo.pos());
    let a = g.export(0, solo.pos()).unwrap();
    assert_eq!(a, solo.export(0, solo.pos()).unwrap(), "the same sequence");
}

#[test]
fn a_cancelled_request_ends_quietly_and_frees_its_slot() {
    let (slots, _) = Slots::new(2);
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    sc.submit(req(1, prompt(7, 40), 100_000, true)).unwrap();
    sc.submit(req(2, prompt(8, 200), 20, false)).unwrap();
    sc.submit(req(3, prompt(9, 10), 5, true)).unwrap();
    let mut reports = Vec::new();
    for _ in 0..3 {
        reports.push(sc.step(&lm).unwrap());
    }
    let st = sc.status();
    assert_eq!(st.slots.len(), 2);
    assert_eq!(st.slots[0].request, Some(1));
    assert_eq!(st.slots[0].state, SlotState::Decode);
    assert_eq!(st.slots[1].request, Some(2));
    assert_eq!(st.queued, 1);
    assert!(sc.cancel(1));
    reports.extend(sc.run_until_idle(&lm, 1000).unwrap());
    let out = collect(&reports);
    assert!(out[&1].finished.is_none() && !out[&1].failed, "quiet");
    assert!(!out[&1].tokens.is_empty());
    for (id, p, n) in [(2, prompt(8, 200), 20), (3, prompt(9, 10), 5)] {
        assert_eq!(out[&id].tokens, Dev::greedy(&p, n), "request {id}");
        assert_eq!(out[&id].finished, Some((FinishReason::Length, n)));
    }
    assert!(sc.is_idle());
    assert!(!sc.cancel(1));
}

/// Greedy drafts of `k` from the device's draft source, then one verify (`konyok_decode`'s stream
/// in miniature).
#[derive(Default)]
struct GreedyThreeDrafts {
    counts: [usize; 3],
    /// Drafts accepted in rows shared with other requests (all requests together).
    shared: Arc<Mutex<usize>>,
    /// Requests at once up to which it drafts (0: any number).
    requests: usize,
    /// The request says its chances.
    weighed: bool,
}

impl konyok_cache::DeviceStream for GreedyThreeDrafts {
    fn next(
        &mut self,
        dev: &mut dyn DeviceDecode,
        last: TokenId,
        room: usize,
        _uniform: &mut dyn FnMut() -> f32,
    ) -> Result<Vec<TokenId>> {
        let k = 3.min(room.max(1) - 1);
        let drafts = dev.draft(DraftSrc::Mtp, last, k)?.0;
        let first_pos = dev.pos();
        let mut chunk = vec![last];
        chunk.extend_from_slice(&drafts);
        let v = dev.verify(&chunk, false, &[])?;
        let a = drafts
            .iter()
            .zip(&v.chosen)
            .take_while(|(d, c)| d == c)
            .count();
        self.counts[0] += 1;
        self.counts[1] += drafts.len();
        self.counts[2] += a;
        dev.truncate(first_pos + 1 + a);
        let mut out = drafts[..a].to_vec();
        out.push(v.chosen[a]);
        Ok(out)
    }
    fn counts(&self) -> [usize; 3] {
        self.counts
    }
    fn drafts_among(&self, active: usize) -> bool {
        self.requests == 0 || active <= self.requests
    }
    fn row_plan(&mut self, room: usize) -> Option<(DraftSrc, usize)> {
        (room > 1).then(|| (DraftSrc::Mtp, 3.min(room - 1)))
    }
    fn row_chances(&self, most: usize) -> Option<Vec<f64>> {
        self.weighed.then(|| vec![0.5; most])
    }
    fn row_done(
        &mut self,
        full: &[TokenId],
        drafts: &[TokenId],
        _target: &[TokenId],
        accepted: usize,
        _verify_seconds: f64,
        out: &[TokenId],
    ) {
        assert_eq!(out.len(), accepted + 1);
        assert!(accepted <= drafts.len() && full.starts_with(drafts));
        self.counts[0] += 1;
        self.counts[1] += drafts.len();
        self.counts[2] += accepted;
        *self.shared.lock().unwrap() += accepted;
    }
}

#[test]
fn a_request_with_a_draft_stream_drafts_alone_and_in_rows_shared_with_others() {
    for slot_count in [1, 3] {
        let (slots, _log) = Slots::new(slot_count);
        let lm = DevLm::new(Box::new(slots));
        let mut sc =
            Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
        let w = work();
        let shared = Arc::new(Mutex::new(0));
        for (i, (p, n, d)) in w.iter().enumerate() {
            let mut r = req(i as u64, p.clone(), *n, *d);
            if *d {
                r.stream = Some(Box::new(GreedyThreeDrafts {
                    shared: shared.clone(),
                    ..GreedyThreeDrafts::default()
                }));
            }
            sc.submit(r).unwrap();
        }
        let reports = sc.run_until_idle(&lm, 1000).unwrap();
        let out = collect(&reports);
        for (i, (p, n, _)) in w.iter().enumerate() {
            let o = &out[&(i as u64)];
            assert!(!o.failed, "{slot_count} slots, request {i}");
            assert_eq!(
                o.tokens,
                Dev::greedy(p, *n),
                "{slot_count} slots, request {i}"
            );
        }
        let drafted: usize = reports
            .iter()
            .flat_map(|r| &r.events)
            .map(|e| match e {
                Event::Finished { stats, .. } => stats.spec_accepted,
                _ => 0,
            })
            .sum();
        assert!(drafted > 0, "{slot_count} slots: no draft accepted");
        assert_eq!(
            *shared.lock().unwrap() > 0,
            slot_count > 1,
            "{slot_count} slots"
        );
    }
}

/// Requests whose drafts are weighed by their times and confidences: whichever are made and checked,
/// the texts are the plain ones.
#[test]
fn weighed_drafts_leave_no_trace() {
    let (slots, _log) = Slots::new(6);
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    let prompt = |id: u32| -> Vec<u32> { (0..20 + 7 * id).map(|at| (at * 5 + id) % 90).collect() };
    for id in 0..6 {
        let mut request = req(u64::from(id), prompt(id), 400, true);
        request.stream = Some(Box::new(GreedyThreeDrafts {
            weighed: true,
            ..GreedyThreeDrafts::default()
        }));
        sc.submit(request).unwrap();
    }
    let out = collect(&sc.run_until_idle(&lm, 10_000).unwrap());
    for id in 0..6 {
        assert_eq!(
            out[&u64::from(id)].tokens,
            Dev::greedy(&prompt(id), 400),
            "{id}"
        );
    }
}

/// An answer that drafts alone runs its rounds outside the shared calls: they count as writing all
/// the same, so a second prompt with long chunks does not wait until that answer ends.
#[test]
fn a_long_prompt_is_read_beside_an_answer_that_drafts_alone() {
    let mut slots = Slots::new(2).0;
    let real = (Duration::from_millis(110), Duration::from_millis(2));
    slots.devs.iter_mut().for_each(|dev| dev.real = real);
    let lm = DevLm::new(Box::new(slots));
    let mut scheduler =
        Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    let mut answer = req(0, prompt(1, 17), 3000, true);
    answer.stream = Some(Box::new(GreedyThreeDrafts::default()));
    scheduler.submit(answer).unwrap();
    for _ in 0..4 {
        scheduler.step(&lm).unwrap();
    }
    scheduler.submit(req(1, prompt(2, 150), 9, true)).unwrap();
    let mut reports = Vec::new();
    while !collect(&reports).contains_key(&1) {
        reports.push(scheduler.step(&lm).unwrap());
        assert!(!scheduler.is_idle(), "it waited for the end of the answer");
    }
    assert!(collect(&reports)[&0].finished.is_none());
}

/// A request alone gets all the drafts it asks for, and in a call with others only those the device
/// has for each of them.
#[test]
fn a_shared_call_gives_each_request_the_drafts_the_device_names() {
    let (mut slots, log) = Slots::new(2);
    slots.shared_drafts = 1;
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    let made = |log: &Log| -> Vec<usize> {
        let calls = std::mem::take(&mut *log.lock().unwrap());
        let drafts = calls.iter().filter(|call| call.1 == "draft");
        drafts.map(|call| call.2).collect()
    };
    let texts = [prompt(1, 17), prompt(2, 17)];
    let drafting = |id: u64, count: usize| {
        let mut request = req(id, texts[id as usize].clone(), count, true);
        request.stream = Some(Box::<GreedyThreeDrafts>::default());
        request
    };
    let mut reports = Vec::new();
    sc.submit(drafting(0, 200)).unwrap();
    for _ in 0..6 {
        reports.push(sc.step(&lm).unwrap());
    }
    assert!(made(&log).contains(&3), "alone");

    sc.submit(drafting(1, 100)).unwrap();
    reports.push(sc.step(&lm).unwrap());
    log.lock().unwrap().clear();
    for _ in 0..10 {
        reports.push(sc.step(&lm).unwrap());
    }
    let together = made(&log);
    assert!(
        !together.is_empty() && together.iter().all(|&count| count == 1),
        "{together:?}"
    );

    reports.extend(sc.run_until_idle(&lm, 1000).unwrap());
    let out = collect(&reports);
    assert_eq!(out[&0].tokens, Dev::greedy(&texts[0], 200));
    assert_eq!(out[&1].tokens, Dev::greedy(&texts[1], 100));
}

/// A request drafts while it is alone, decodes plainly once a second one is there, and drafts again
/// after it: the same text, and with two requests no draft and nothing kept for one.
#[test]
fn drafts_stop_while_a_second_request_runs() {
    let (slots, log) = Slots::new(3);
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    let drafting = |id: u64, text: &[u32], count: usize| {
        let mut request = req(id, text.to_vec(), count, true);
        request.stream = Some(Box::new(GreedyThreeDrafts {
            requests: 1,
            ..GreedyThreeDrafts::default()
        }));
        request
    };
    let drafts = |log: &Log| -> Vec<usize> {
        let calls = std::mem::take(&mut *log.lock().unwrap());
        assert!(
            calls
                .iter()
                .all(|call| call.1 != "draft" || call.0 == calls[0].0)
        );
        let made = calls.iter().filter(|call| call.1 == "draft");
        made.map(|call| call.2).collect()
    };
    let (first, second) = (prompt(1, 17), prompt(2, 150));
    let mut reports = Vec::new();
    sc.submit(drafting(0, &first, 90)).unwrap();
    for _ in 0..6 {
        reports.push(sc.step(&lm).unwrap());
    }
    assert!(!drafts(&log).is_empty(), "alone");

    sc.submit(drafting(1, &second, 9)).unwrap();
    let mut switches = Vec::new();
    while !reports
        .iter()
        .flat_map(|report| &report.events)
        .any(|event| matches!(event, Event::Finished { request: 1, .. }))
    {
        reports.push(sc.step(&lm).unwrap());
        let calls = log.lock().unwrap().clone();
        switches.extend(
            calls
                .iter()
                .filter(|call| call.1 == "will_draft")
                .map(|call| call.2),
        );
        assert!(drafts(&log).is_empty(), "two requests");
    }
    assert!(
        switches.contains(&0) && !switches.contains(&1),
        "{switches:?}"
    );

    reports.extend(sc.run_until_idle(&lm, 1000).unwrap());
    assert!(!drafts(&log).is_empty(), "alone again");
    let out = collect(&reports);
    assert_eq!(out[&0].tokens, Dev::greedy(&first, 90));
    assert_eq!(out[&1].tokens, Dev::greedy(&second, 9));
}

/// A snapshot the device refuses is a number in the scheduler's status, by reason, not only a line
/// in the log; the requests do not notice.
#[test]
fn a_refused_snapshot_shows_in_the_status() {
    let (mut slots, _) = Slots::new(2);
    for d in &mut slots.devs {
        d.end_only = true;
        d.export_fails = true;
    }
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    for id in 0..5u64 {
        let p = prompt(id as u32 + 20, 1500);
        sc.submit(req(id, p.clone(), 4, true)).unwrap();
        let out = collect(&sc.run_until_idle(&lm, 1000).unwrap());
        assert_eq!(out[&id].tokens, Dev::greedy(&p, 4));
    }
    let s = sc.status().prompt_cache;
    assert_eq!((s.lookups, s.hits, s.entries), (5, 0, 0));
    assert_eq!(s.checkpoints_refused, 3, "{s:?}");
    assert_eq!(s.refused, [("export".to_string(), 3)].into());
}

/// The prompt token at which [`Faulty`] panics, and the one at which its call fails.
const PANICS: u32 = 49_998;
const FAILS: u32 = 49_999;

/// [`Slots`] whose prefill of [`PANICS`] panics, and whose prefill of [`FAILS`] writes its rows
/// and then fails (a command buffer that ended in an error). The shared decode call the number
/// counts down to writes its rows and fails as well.
struct Faulty(Slots, Option<usize>);

impl DeviceDecode for Faulty {
    fn pos(&self) -> usize {
        self.0.pos()
    }
    fn n_ctx(&self) -> usize {
        self.0.n_ctx()
    }
    fn n_vocab(&self) -> usize {
        self.0.n_vocab()
    }
    fn chunk(&self) -> usize {
        self.0.chunk()
    }
    fn truncate(&mut self, pos: usize) {
        self.0.truncate(pos)
    }
    fn prefill(
        &mut self,
        tokens: &[TokenId],
        rows: Option<&konyok_media::Rows>,
        last: bool,
        sampling: Option<DeviceSampling>,
        uniforms: &[f32],
    ) -> Result<Vec<f32>> {
        assert!(!tokens.contains(&PANICS), "out of its buffer");
        let logits = self.0.prefill(tokens, rows, last, sampling, uniforms)?;
        if tokens.contains(&FAILS) {
            return Err(Error::Backend("command buffer failed".into()));
        }
        Ok(logits)
    }
    fn chosen(&self) -> TokenId {
        self.0.chosen()
    }
    fn stretch(&mut self, last: TokenId, n: usize, uniforms: &[f32]) -> Result<Vec<TokenId>> {
        self.0.stretch(last, n, uniforms)
    }
    fn verify(&mut self, tokens: &[TokenId], drafts: bool, uniforms: &[f32]) -> Result<Verified> {
        self.0.verify(tokens, drafts, uniforms)
    }
    fn verify_cap(&self, m: usize) -> usize {
        self.0.verify_cap(m)
    }
    fn draft(
        &mut self,
        source: DraftSrc,
        last: TokenId,
        n: usize,
    ) -> Result<(Vec<TokenId>, Vec<f32>)> {
        self.0.draft(source, last, n)
    }
    fn align(&self) -> usize {
        self.0.align()
    }
    fn window(&self) -> usize {
        self.0.window()
    }
    fn export(&mut self, lo: usize, hi: usize) -> Result<Snap> {
        self.0.export(lo, hi)
    }
    fn import(&mut self, s: &Snap, p: usize) -> Result<()> {
        self.0.import(s, p)
    }
    fn snapshot_layout(&self) -> Vec<SectionLayout> {
        self.0.snapshot_layout()
    }
    fn fixed_kernels(&self) -> Option<String> {
        self.0.fixed_kernels()
    }
    fn slots(&self) -> usize {
        self.0.slots()
    }
    fn select(&mut self, slot: usize) -> Result<()> {
        self.0.select(slot)
    }
    fn verify_many(&mut self, calls: &[VerifyCall<'_>]) -> Result<Vec<Verified>> {
        let rows = self.0.verify_many(calls)?;
        if calls.len() > 1 {
            self.1 = self.1.and_then(|left| left.checked_sub(1));
            if self.1 == Some(0) {
                return Err(Error::Backend("command buffer failed".into()));
            }
        }
        Ok(rows)
    }
}

/// `prompt` with `marker` as its last token.
fn marked(seed: u32, len: usize, marker: u32) -> Vec<u32> {
    let mut tokens = prompt(seed, len);
    tokens.push(marker);
    tokens
}

fn faulty() -> (DevLm, Scheduler) {
    failing_at(None)
}

fn failing_at(shared_call: Option<usize>) -> (DevLm, Scheduler) {
    let model = DevLm::new(Box::new(Faulty(Slots::new(2).0, shared_call)));
    let memory = Arc::new(Unlimited);
    let scheduler = Scheduler::new(&model, looped(), cfg(), &common::dev(), memory).unwrap();
    (model, scheduler)
}

/// A panic takes the device: every request ends in the step that lost it (a queued one as
/// `Busy`), and the report says so, once.
#[test]
fn a_panic_reports_the_lost_device_and_ends_every_request() {
    let (model, mut scheduler) = faulty();
    scheduler.submit(req(1, prompt(1, 10), 1000, true)).unwrap();
    scheduler
        .submit(req(2, marked(2, 10, PANICS), 5, true))
        .unwrap();
    scheduler.submit(req(3, prompt(3, 10), 5, true)).unwrap();
    let reports = scheduler.run_until_idle(&model, 100).unwrap();
    let (last, before) = reports.split_last().unwrap();
    assert!(before.iter().all(|report| report.device_lost.is_none()));
    let cause = last.device_lost.as_deref().unwrap();
    assert!(cause.contains("out of its buffer"), "{cause}");
    let mut kinds: Vec<(u64, konyok_core::ErrorKind)> = last
        .events
        .iter()
        .filter_map(|event| match event {
            Event::Failed { request, error, .. } => Some((*request, error.kind())),
            _ => None,
        })
        .collect();
    kinds.sort_unstable_by_key(|failed| failed.0);
    let (internal, busy) = (
        konyok_core::ErrorKind::Internal,
        konyok_core::ErrorKind::Busy,
    );
    assert_eq!(kinds, [(1, internal), (2, internal), (3, busy)]);
}

/// A failed call ends its own request only, and nothing resumes from the rows it left: the same
/// prompt's start is prefilled again.
#[test]
fn a_failed_call_ends_its_request_and_empties_its_slot() {
    let (model, mut scheduler) = faulty();
    let good = prompt(5, 90);
    scheduler.submit(req(1, good.clone(), 40, true)).unwrap();
    scheduler
        .submit(req(2, marked(6, 70, FAILS), 5, true))
        .unwrap();
    let reports = scheduler.run_until_idle(&model, 1000).unwrap();
    assert!(reports.iter().all(|report| report.device_lost.is_none()));
    let ended = collect(&reports);
    assert!(ended[&2].failed);
    assert_eq!(ended[&1].tokens, Dev::greedy(&good, 40));
    {
        let mut device = model.dev.lock().unwrap();
        device.select(1).unwrap();
        assert_eq!(device.pos(), 0);
    }
    let again = marked(6, 70, 7);
    scheduler.submit(req(3, again.clone(), 5, true)).unwrap();
    scheduler.submit(req(4, again.clone(), 5, true)).unwrap();
    let ended = collect(&scheduler.run_until_idle(&model, 1000).unwrap());
    for request in [3, 4] {
        assert_eq!(ended[&request].tokens, Dev::greedy(&again, 5), "{request}");
    }
}

/// A failed shared decode call ends every request in it with an error that names the cause, and
/// leaves both slots empty: the same prompts then give their solo tokens.
#[test]
fn a_failed_shared_call_ends_its_requests_and_empties_their_slots() {
    let (model, mut scheduler) = failing_at(Some(4));
    let prompts = [prompt(5, 20), prompt(6, 20)];
    for (id, tokens) in (1..).zip(&prompts) {
        scheduler.submit(req(id, tokens.clone(), 40, true)).unwrap();
    }
    let reports = scheduler.run_until_idle(&model, 1000).unwrap();
    let causes: Vec<String> = reports
        .iter()
        .flat_map(|report| &report.events)
        .filter_map(|event| match event {
            Event::Failed { error, .. } => Some(error.to_string()),
            _ => None,
        })
        .collect();
    assert_eq!(causes.len(), 2, "{causes:?}");
    assert!(
        causes.iter().all(|cause| cause.contains("command buffer")),
        "{causes:?}"
    );
    for slot in 0..2 {
        let mut device = model.dev.lock().unwrap();
        device.select(slot).unwrap();
        assert_eq!(device.pos(), 0, "slot {slot}");
    }
    for (id, tokens) in (3..).zip(&prompts) {
        scheduler.submit(req(id, tokens.clone(), 40, true)).unwrap();
    }
    let ended = collect(&scheduler.run_until_idle(&model, 1000).unwrap());
    for (id, tokens) in (3..).zip(&prompts) {
        assert_eq!(ended[&id].tokens, Dev::greedy(tokens, 40), "{id}");
    }
}

/// The rows of a failed call reach no file, whether the call was one request's or shared; the
/// conversation that ended before it keeps its file.
#[test]
fn nothing_of_a_failed_call_goes_to_disk() {
    let dir = std::env::temp_dir().join(format!("konyok-failed-call-{}", std::process::id()));
    for (shared_call, written) in [(None, 1), (Some(4), 0)] {
        let _ = std::fs::remove_dir_all(&dir);
        let mut slots = Slots::new(2).0;
        slots.devs.iter_mut().for_each(|dev| dev.by_rows = true);
        let model = DevLm::new(Box::new(Faulty(slots, shared_call)));
        let mut settings = cfg();
        settings.prompt_cache.disk = Some(DiskOpts {
            dir: dir.clone(),
            identity: "mock".into(),
            budget: 1 << 30,
            free_floor: 0,
            min_tokens: 0,
        });
        let memory = Arc::new(Unlimited);
        let mut scheduler =
            Scheduler::new(&model, looped(), settings, &common::dev(), memory).unwrap();
        let marker = if shared_call.is_none() { FAILS } else { 7 };
        scheduler.submit(req(1, prompt(5, 1100), 40, true)).unwrap();
        scheduler
            .submit(req(2, marked(6, 1100, marker), 40, true))
            .unwrap();
        let ended = collect(&scheduler.run_until_idle(&model, 1000).unwrap());
        assert!(ended[&2].failed, "{shared_call:?}");
        assert_eq!(ended[&1].failed, shared_call.is_some());
        let limit = Duration::from_secs(60);
        assert_eq!(scheduler.persist_all(&model, limit), written);
        let stats = scheduler.status().prompt_cache;
        assert_eq!((stats.disk_entries, stats.disk_write_errors), (written, 0));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A slot decodes in the shared call of the round after its prompt ends, so eight requests
/// whose prompts end rounds apart are one call of eight from then on, never two groups.
#[test]
fn slots_join_the_decode_call_as_their_prompts_end() {
    join_one_call(8);
}

/// The same with sixteen on a device that takes them in one call ([`DeviceDecode::call_rows`]).
#[test]
fn sixteen_slots_share_a_call_of_a_wide_device() {
    join_one_call(16);
}

/// The shared call says of each row whether its request takes rounded products.
#[test]
fn a_call_knows_which_requests_are_fast() {
    let (slots, log) = Slots::new(3);
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    for id in 0..3 {
        let mut request = req(u64::from(id), prompt(id + 1, 20), 12, true);
        request.fast = id != 1;
        sc.submit(request).unwrap();
    }
    while !sc.is_idle() {
        sc.step(&lm).unwrap();
    }
    let log = log.lock().unwrap();
    let whole = log
        .windows(2)
        .filter(|pair| pair[0].1 == "verify_many" && pair[0].2 == 3);
    let fast: Vec<usize> = whole.map(|pair| pair[1].2).collect();
    assert!(
        !fast.is_empty() && fast.iter().all(|&count| count == 2),
        "{log:?}"
    );
}

/// Requests that choose on their logits, from the start or from some token on, stay in the one
/// decode call of a step beside those the device chooses for.
#[test]
fn requests_that_choose_on_their_logits_stay_in_the_shared_call() {
    let (slots, log) = Slots::new(4);
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    let work = [(1, usize::MAX), (2, 0), (3, 7), (4, 1)];
    for (seed, on_device) in work {
        let mut request = req(u64::from(seed), prompt(seed, 20), 30, true);
        request.selector = Box::new(Switch { on_device });
        sc.submit(request).unwrap();
    }
    let mut reports = Vec::new();
    while !sc.is_idle() {
        log.lock().unwrap().clear();
        reports.push(sc.step(&lm).unwrap());
        let decoded = reports[reports.len() - 1]
            .planned
            .iter()
            .filter(|planned| !planned.is_prefill)
            .count();
        let log = log.lock().unwrap();
        assert!(
            log.iter().all(|call| call.1 != "prefill" || call.2 > 1),
            "a call of its own: {log:?}"
        );
        let shared: Vec<usize> = log
            .iter()
            .filter(|call| call.1 == "verify_many")
            .map(|call| call.2)
            .collect();
        assert!(shared.len() <= 1, "one decode call a step: {log:?}");
        let ended = reports[reports.len() - 1]
            .events
            .iter()
            .filter(|event| matches!(event, Event::Finished { .. }))
            .count();
        assert_eq!(shared.iter().sum::<usize>(), decoded - ended, "{log:?}");
    }
    let out = collect(&reports);
    for (seed, on_device) in work {
        assert_eq!(
            out[&u64::from(seed)].tokens,
            switched(&prompt(seed, 20), 30, on_device),
            "request {seed}"
        );
    }
}

/// Fails, or panics, on the first logits it sees.
struct Broken {
    panics: bool,
}

impl TokenSelector for Broken {
    fn select(&mut self, _: SlotId, _: Tensor<2>) -> Result<SelectOutcome> {
        Err(Error::Internal("host rows only".into()))
    }
    fn select_host(&mut self, _: SlotId, _: &[f32]) -> Option<Result<SelectOutcome>> {
        assert!(!self.panics, "a broken grammar");
        Some(Err(Error::InvalidInput("a broken grammar".into())))
    }
}

/// A token choice that fails or panics ends its own request; the others and the device go on.
#[test]
fn a_broken_choice_ends_its_own_request() {
    let lm = DevLm::new(Box::new(Slots::new(4).0));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    for (id, device) in [(1, true), (2, false)] {
        sc.submit(req(id, prompt(id as u32, 20), 30, device))
            .unwrap();
    }
    for (id, panics) in [(3, false), (4, true)] {
        let mut request = req(id, prompt(id as u32, 20), 30, true);
        request.selector = Box::new(Broken { panics });
        sc.submit(request).unwrap();
    }
    let reports = sc.run_until_idle(&lm, 1000).unwrap();
    assert!(reports.iter().all(|report| report.device_lost.is_none()));
    let out = collect(&reports);
    for id in [1, 2] {
        assert_eq!(out[&id].tokens, Dev::greedy(&prompt(id as u32, 20), 30));
    }
    for id in [3, 4] {
        assert!(out[&id].failed && out[&id].tokens.is_empty(), "{id}");
    }
}

/// The switch in the middle of accepted drafts: the device goes back to the token that made it, and
/// nothing is drafted after it.
#[test]
fn a_request_that_drafts_can_switch_to_its_logits() {
    for slot_count in [1, 3] {
        let lm = DevLm::new(Box::new(Slots::new(slot_count).0));
        let memory = Arc::new(Unlimited);
        let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), memory).unwrap();
        let work = [(1, 4), (2, 5), (3, 6), (4, 7), (5, 0)];
        for (seed, on_device) in work {
            let mut request = req(u64::from(seed), prompt(seed, 20), 30, true);
            request.selector = Box::new(Switch { on_device });
            request.stream = Some(Box::new(GreedyThreeDrafts::default()));
            sc.submit(request).unwrap();
        }
        let out = collect(&sc.run_until_idle(&lm, 1000).unwrap());
        for (seed, on_device) in work {
            assert_eq!(
                out[&u64::from(seed)].tokens,
                switched(&prompt(seed, 20), 30, on_device),
                "{slot_count} slots, request {seed}"
            );
        }
    }
}

fn join_one_call(count: u32) {
    let (slots, log) = Slots::new(count as usize);
    let lm = DevLm::new(Box::new(slots));
    let mut sc = Scheduler::new(&lm, looped(), cfg(), &common::dev(), Arc::new(Unlimited)).unwrap();
    let prompts: Vec<Vec<u32>> = (0..count)
        .map(|id| prompt(id + 1, 20 + (320 / count * id) as usize))
        .collect();
    for (id, tokens) in (0..).zip(&prompts) {
        sc.submit(req(id, tokens.clone(), 80, true)).unwrap();
    }
    let mut widths = Vec::new();
    let mut reports = Vec::new();
    while !sc.is_idle() {
        log.lock().unwrap().clear();
        reports.push(sc.step(&lm).unwrap());
        let log = log.lock().unwrap();
        let mut calls = log.iter().filter(|call| call.1 == "verify_many");
        let width = calls.next().map_or(0, |call| call.2);
        assert!(calls.next().is_none(), "one decode call a round: {log:?}");
        widths.push(width);
    }
    let full = widths
        .iter()
        .position(|&width| width == count as usize)
        .unwrap();
    assert!(
        widths[..full].is_sorted() && widths[1..full].iter().any(|&width| width > 0),
        "slots join as their prompts end: {widths:?}"
    );
    let out = collect(&reports);
    for (id, tokens) in (0..).zip(&prompts) {
        assert_eq!(out[&id].tokens, Dev::greedy(tokens, 80), "request {id}");
    }
}

/// Two device slots whose conversations go to `dir`.
fn with_files(dir: &std::path::Path, memory: Arc<dyn MemoryReservation>) -> (DevLm, Scheduler) {
    let mut slots = Slots::new(2).0;
    slots.devs.iter_mut().for_each(|dev| {
        dev.by_rows = true;
        dev.end_only = true;
    });
    let model = DevLm::new(Box::new(slots));
    let mut settings = cfg();
    settings.prompt_cache.disk = Some(DiskOpts {
        dir: dir.to_path_buf(),
        identity: "mock".into(),
        budget: 1 << 30,
        free_floor: 0,
        min_tokens: 0,
    });
    let scheduler = Scheduler::new(&model, looped(), settings, &common::dev(), memory).unwrap();
    (model, scheduler)
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("konyok-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

const WHILE_IT_LASTS: Duration = Duration::from_secs(60);

/// The state read for a client that leaves goes with it, and one that waits goes when memory is
/// short.
#[test]
fn a_state_read_ahead_goes_with_its_request() {
    let dir = scratch("left");
    let (model, mut scheduler) = with_files(&dir, Arc::new(Unlimited));
    scheduler.submit(req(1, prompt(5, 3000), 4, true)).unwrap();
    scheduler.run_until_idle(&model, 1000).unwrap();
    assert_eq!(scheduler.persist_all(&model, WHILE_IT_LASTS), 1);
    drop(scheduler);
    for leaves in [true, false] {
        let memory = konyok_cache::Budget::new(Bytes(1 << 40));
        let (model, mut scheduler) = with_files(&dir, Arc::new(memory.clone()));
        let answer = req(3, prompt(7, 40), 3000, true);
        scheduler.submit(answer).unwrap();
        for _ in 0..3 {
            scheduler.step(&model).unwrap();
        }
        let before = memory.used();
        let next = [prompt(5, 3000), vec![1, 2, 3]].concat();
        scheduler.submit(req(2, next, 4, true)).unwrap();
        scheduler.step(&model).unwrap();
        if scheduler.status().queued == 0 {
            continue;
        }
        assert!(memory.used() > before);
        if leaves {
            assert!(scheduler.cancel(2));
        } else {
            scheduler.drop_prompt_cache();
        }
        while memory.used() > before {
            std::thread::yield_now();
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A request that asks not to be kept leaves nothing on disk: not from its slot, and not when
/// another conversation takes the slot.
#[test]
fn a_request_that_is_not_to_be_kept_gets_no_file() {
    let dir = scratch("unkept");
    let (model, mut scheduler) = with_files(&dir, Arc::new(Unlimited));
    for (id, kept) in [(1, false), (2, true), (3, false), (4, false), (5, false)] {
        let mut request = req(id, prompt(id as u32, 3000), 4, true);
        request.use_prompt_cache = kept;
        scheduler.submit(request).unwrap();
        scheduler.run_until_idle(&model, 1000).unwrap();
    }
    scheduler.persist_all(&model, WHILE_IT_LASTS);
    assert_eq!(scheduler.status().prompt_cache.disk_entries, 1);
    let _ = std::fs::remove_dir_all(&dir);
}
