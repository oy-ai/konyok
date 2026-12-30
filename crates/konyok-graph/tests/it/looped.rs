// SPDX-License-Identifier: Apache-2.0

//! A test-only looped schedule (band 1..=2 visited twice over a 4-layer model) driven end to end
//! through a fake `CausalLm`: `slot_layers`, `cache_layout(schedule)`, per-slot KV / recurrent
//! state and `check_step` all have to agree.
#![allow(clippy::unwrap_used, clippy::large_enum_variant)]

use crate::common;

use burn::tensor::{Tensor, TensorData};
use common::*;
use konyok_core::{Error, Plugin, Result, register};
use konyok_graph::schedule::Step;
use konyok_graph::{
    CacheLayout, CausalLm, ForwardBatch, ForwardCtx, ForwardOutput, KvLayer, LayerCacheKind,
    LayerSchedule, ScheduleRegistry, ScheduleRun, SeqChunk, SequenceCache, StateLayer, check_step,
};
use konyok_tokenizer::{SpecialTokens, TokenId, Tokenizer};
use std::sync::Mutex;

/// Layers `lo..=hi` run `times` times, each visit with its own cache slot.
#[derive(Debug)]
struct LoopedBand {
    lo: usize,
    hi: usize,
    times: usize,
}

const BAND: LoopedBand = LoopedBand {
    lo: 1,
    hi: 2,
    times: 2,
};

impl Plugin for LoopedBand {
    fn id(&self) -> &'static str {
        "test_looped_band"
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

register!(ScheduleRegistry, BAND);

#[derive(Debug)]
struct FakeTok(SpecialTokens);

impl Tokenizer for FakeTok {
    fn encode(&self, text: &str, _: bool) -> Result<Vec<TokenId>> {
        Ok(text.bytes().map(u32::from).collect())
    }
    fn decode(&self, ids: &[TokenId], _: bool) -> Result<String> {
        Ok(ids.iter().map(|&i| char::from(i as u8)).collect())
    }
    fn token_bytes(&self, id: TokenId) -> Result<Vec<u8>> {
        Ok(vec![id as u8])
    }
    fn vocab_size(&self) -> usize {
        256
    }
    fn special(&self) -> &SpecialTokens {
        &self.0
    }
    fn chat_template(&self) -> Option<&str> {
        None
    }
}

const D: usize = 4;
const HEAD_DIM: usize = 2;

/// 4 layers: attention, recurrent, attention, stateless (an FFN-only layer).
struct FakeLm {
    kinds: Vec<LayerCacheKind>,
    tok: FakeTok,
    visits: Mutex<Vec<(usize, usize)>>,
}

impl FakeLm {
    fn new() -> FakeLm {
        let kv = LayerCacheKind::Kv {
            n_head_kv: 1,
            head_dim: HEAD_DIM,
            dtype: konyok_core::DType::F16,
            rotation: None,
        };
        FakeLm {
            kinds: vec![
                kv.clone(),
                LayerCacheKind::Recurrent {
                    conv_elems: 3,
                    state_elems: 4,
                },
                kv,
                LayerCacheKind::None,
            ],
            tok: FakeTok(SpecialTokens::default()),
            visits: Mutex::new(Vec::new()),
        }
    }
}

impl CausalLm for FakeLm {
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        CacheLayout::for_schedule(&self.kinds, schedule)
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tok
    }

    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        let d = dev();
        let n_layers = self.kinds.len();
        let slots = ctx.schedule.slot_layers(n_layers);
        let mut logits = Vec::new();
        for (seq, cache) in batch.seqs.iter().zip(caches.iter_mut()) {
            let t = seq.tokens.len();
            let mut hidden = t2(
                seq.tokens.iter().flat_map(|&x| [x as f32; D]).collect(),
                t,
                D,
                &d,
            );
            let mut run = ctx.schedule.start(n_layers)?;
            while let Some(step) = run.next(&hidden)? {
                check_step(&step, &slots, t)?;
                self.visits
                    .lock()
                    .map_err(|_| Error::Internal("poisoned".into()))?
                    .push((step.layer, step.cache_slot));
                match &self.kinds[step.layer] {
                    LayerCacheKind::Kv { .. } => {
                        let kv = cache.kv(step.cache_slot)?;
                        let k = hidden.clone().slice([0..t, 0..HEAD_DIM]).unsqueeze::<3>();
                        kv.append(k.clone(), k)?;
                        let (keys, _) = kv.view()?;
                        if keys.dims()[1] != cache_len_after(seq, t) {
                            return Err(Error::Internal("KV slot shared between visits".into()));
                        }
                        hidden = hidden + 1.0;
                    }
                    LayerCacheKind::Recurrent { .. } => {
                        let st = cache.state(step.cache_slot)?;
                        let prev: f32 = st.get()?.map_or(0.0, |(c, _)| c.sum().into_scalar());
                        st.set(
                            Tensor::<2>::from_data(
                                TensorData::new(vec![prev + 1.0; 3], [1, 3]),
                                &d,
                            ),
                            Tensor::<3>::zeros([1, 2, 2], &d),
                        )?;
                        hidden = hidden + 2.0;
                    }
                    LayerCacheKind::Rows { .. } | LayerCacheKind::None => hidden = hidden * 1.0,
                }
            }
            cache.advance(t)?;
            logits.push(hidden.slice([t - 1..t, 0..D]));
        }
        Ok(ForwardOutput { logits })
    }
}

fn cache_len_after(seq: &SeqChunk, t: usize) -> usize {
    seq.pos0 + t
}

struct FakeKv {
    k: Option<Tensor<3>>,
}

impl KvLayer for FakeKv {
    fn len(&self) -> usize {
        self.k.as_ref().map_or(0, |k| k.dims()[1])
    }
    fn append(&mut self, k: Tensor<3>, _v: Tensor<3>) -> Result<()> {
        self.k = Some(match self.k.take() {
            None => k,
            Some(old) => Tensor::cat(vec![old, k], 1),
        });
        Ok(())
    }
    fn view(&self) -> Result<(Tensor<3>, Tensor<3>)> {
        let k = self
            .k
            .clone()
            .ok_or_else(|| Error::Internal("empty".into()))?;
        Ok((k.clone(), k))
    }
}

struct FakeState {
    v: Option<(Tensor<2>, Tensor<3>)>,
    sets: usize,
}

impl StateLayer for FakeState {
    fn get(&self) -> Result<Option<(Tensor<2>, Tensor<3>)>> {
        Ok(self.v.clone())
    }
    fn set(&mut self, conv: Tensor<2>, ssm: Tensor<3>) -> Result<()> {
        self.sets += 1;
        self.v = Some((conv, ssm));
        Ok(())
    }
}

enum Slot {
    Kv(FakeKv),
    State(FakeState),
    None,
}

/// Allocates exactly what the layout lists.
struct FakeCache {
    slots: Vec<Slot>,
    n_past: usize,
}

impl FakeCache {
    fn new(layout: &CacheLayout) -> FakeCache {
        FakeCache {
            slots: layout
                .layers
                .iter()
                .map(|k| match k {
                    LayerCacheKind::Kv { .. } => Slot::Kv(FakeKv { k: None }),
                    LayerCacheKind::Recurrent { .. } => Slot::State(FakeState { v: None, sets: 0 }),
                    LayerCacheKind::Rows { .. } | LayerCacheKind::None => Slot::None,
                })
                .collect(),
            n_past: 0,
        }
    }
}

impl SequenceCache for FakeCache {
    fn n_past(&self) -> usize {
        self.n_past
    }
    fn kv(&mut self, layer: usize) -> Result<&mut dyn KvLayer> {
        match self.slots.get_mut(layer) {
            Some(Slot::Kv(k)) => Ok(k),
            _ => Err(Error::Internal(format!("slot {layer} is not a KV slot"))),
        }
    }
    fn state(&mut self, layer: usize) -> Result<&mut dyn StateLayer> {
        match self.slots.get_mut(layer) {
            Some(Slot::State(s)) => Ok(s),
            _ => Err(Error::Internal(format!("slot {layer} is not a state slot"))),
        }
    }
    fn advance(&mut self, n: usize) -> Result<()> {
        self.n_past += n;
        Ok(())
    }
}

fn chunk(tokens: Vec<TokenId>, pos0: usize) -> SeqChunk {
    SeqChunk {
        tokens,
        pos0,
        all_logits: false,
        adapter: None,
        media: Vec::new(),
    }
}

#[test]
fn looped_schedule_allocates_six_slots_for_four_layers_and_runs() {
    let sched = ScheduleRegistry::require("test_looped_band").unwrap();
    let lm = FakeLm::new();
    let layout = lm.cache_layout(sched).unwrap();
    assert_eq!(layout.n_slots(), 6);
    assert_eq!(layout.slot_layer, vec![0, 1, 2, 1, 2, 3]);
    assert_eq!(layout.layers[3], lm.kinds[1]);
    assert_eq!(layout.layers[4], lm.kinds[2]);
    assert_eq!(sched.cache_slots(4), 6);

    let mut cache = FakeCache::new(&layout);
    let mut ctx = ForwardCtx {
        schedule: sched,
        tap: None,
    };
    for (toks, pos0) in [(vec![1, 2, 3], 0), (vec![4], 3)] {
        let batch = ForwardBatch {
            seqs: vec![chunk(toks, pos0)],
        };
        let out = lm
            .forward(
                &batch,
                &mut [&mut cache as &mut dyn SequenceCache],
                &mut ctx,
            )
            .unwrap();
        assert_eq!(out.logits[0].dims(), [1, D]);
    }
    assert_eq!(cache.n_past(), 4);
    let visits = lm.visits.lock().unwrap().clone();
    let one: Vec<(usize, usize)> = vec![(0, 0), (1, 1), (2, 2), (1, 3), (2, 4), (3, 5)];
    assert_eq!(visits, [one.clone(), one].concat());
    for (s, slot) in cache.slots.iter().enumerate() {
        match slot {
            Slot::Kv(k) => assert_eq!(k.len(), 4, "slot {s}"),
            Slot::State(st) => assert_eq!(st.sets, 2, "slot {s}"),
            Slot::None => assert_eq!(s, 5),
        }
    }
    let seq = ScheduleRegistry::require("sequential").unwrap();
    assert_eq!(lm.cache_layout(seq).unwrap().n_slots(), 4);
    assert!(CacheLayout::for_slots(&lm.kinds, vec![0, 4]).is_err());
}

#[test]
fn a_cache_allocated_for_another_schedule_is_an_error() {
    let lm = FakeLm::new();
    let seq = ScheduleRegistry::require("sequential").unwrap();
    let looped = ScheduleRegistry::require("test_looped_band").unwrap();
    let mut cache = FakeCache::new(&lm.cache_layout(seq).unwrap());
    let mut ctx = ForwardCtx {
        schedule: looped,
        tap: None,
    };
    let batch = ForwardBatch {
        seqs: vec![chunk(vec![1, 2], 0)],
    };
    assert!(
        lm.forward(
            &batch,
            &mut [&mut cache as &mut dyn SequenceCache],
            &mut ctx
        )
        .is_err()
    );
}
