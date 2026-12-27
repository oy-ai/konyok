// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Agent conversations through the scheduler on a device model: greedy replies, and a next prompt
//! that writes the reply its own way, as a chat template writes a tool call.
#![allow(dead_code, clippy::unwrap_used, clippy::panic)]

#[path = "../../../konyok-cache/tests/common/mod.rs"]
mod fake;

use burn::tensor::Tensor;
use fake::FakeLm;
use konyok_cache::snap::CacheOpts;
use konyok_cache::{
    Event, MemoryReservation, PromptCacheConfig, Scheduler, SchedulerConfig, SelectOutcome,
    SeqRequest, SlotConfig, SlotId, StepReport, TokenSelector, Unlimited,
};
use konyok_core::{Error, Result};
use konyok_graph::{
    CacheLayout, CausalLm, DeviceDecode, DeviceSampling, ForwardBatch, ForwardCtx, ForwardOutput,
    LayerSchedule, SequenceCache,
};
use konyok_tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Tokens of a reply.
pub const REPLY: usize = 9;

/// A model that runs its requests on `device`.
pub struct DeviceLm {
    fake: FakeLm,
    device: Mutex<Box<dyn DeviceDecode>>,
}

impl DeviceLm {
    pub fn new(device: impl DeviceDecode + 'static) -> DeviceLm {
        DeviceLm {
            fake: FakeLm::kv_only(),
            device: Mutex::new(Box::new(device)),
        }
    }
}

impl CausalLm for DeviceLm {
    fn device(&self) -> Option<&Mutex<Box<dyn DeviceDecode>>> {
        Some(&self.device)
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
        Err(Error::Internal("runs on its device".into()))
    }
}

pub struct Greedy;

impl TokenSelector for Greedy {
    fn select(&mut self, _: SlotId, _: Tensor<2>) -> Result<SelectOutcome> {
        Err(Error::Internal("the device chooses".into()))
    }
    fn device_sampling(&self) -> Option<DeviceSampling> {
        Some(DeviceSampling {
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

pub fn scheduler(lm: &DeviceLm) -> Scheduler {
    scheduler_with(lm, CacheOpts::default(), Arc::new(Unlimited))
}

/// A scheduler whose copies of sequences obey `device` and are granted by `memory`.
pub fn scheduler_with(
    lm: &DeviceLm,
    device: CacheOpts,
    memory: Arc<dyn MemoryReservation>,
) -> Scheduler {
    let context = lm.device.lock().unwrap().n_ctx();
    let options = SchedulerConfig {
        slots: SlotConfig {
            n_slots: 1,
            step_tokens: 64,
            prefill_chunk: 64,
        },
        n_ctx: context,
        page_tokens: 16,
        kv_pages: None,
        prompt_cache_pages: 0,
        max_queue: 64,
        prompt_cache: PromptCacheConfig {
            device,
            ..PromptCacheConfig::default()
        },
        owner: "sessions".into(),
        speculative: Default::default(),
    };
    Scheduler::new(lm, fake::looped(), options, &fake::dev(), memory).unwrap()
}

pub fn request(id: u64, prompt: Vec<u32>) -> SeqRequest {
    SeqRequest {
        id,
        prompt,
        max_tokens: REPLY,
        selector: Box::new(Greedy),
        adapter: None,
        lease: None,
        use_prompt_cache: true,
        fast: false,
        drafter: None,
        stream: None,
        media: Vec::new(),
    }
}

pub fn message(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (seed.wrapping_mul(7919).wrapping_add(i.wrapping_mul(131))) % 20_000)
        .collect()
}

/// Tokens and reused prompt positions of every request that finished.
pub fn results(reports: &[StepReport]) -> BTreeMap<u64, (Vec<u32>, usize)> {
    let mut out: BTreeMap<u64, (Vec<u32>, usize)> = BTreeMap::new();
    for event in reports.iter().flat_map(|r| &r.events) {
        let entry = out.entry(event.request()).or_default();
        match event {
            Event::Token { id, .. } => entry.0.push(*id),
            Event::Finished { stats, .. } => entry.1 = stats.cached_tokens,
            Event::Failed { error, .. } => panic!("request {}: {error}", event.request()),
        }
    }
    out
}

/// Conversation `of`'s next prompt: a reply the template wrote its own way, then a message.
pub fn follow_up(prompt: &[u32], reply: &[u32], of: u32, turn: u32) -> Vec<u32> {
    let mut next = prompt.to_vec();
    next.extend_from_slice(&reply[..2]);
    next.extend(reply[2..].iter().map(|t| (t + 1) % 20_000));
    next.extend(message(100 * of + turn, 90 + 11 * of as usize));
    next
}

/// The last position before a prompt's end that a prefill from 0 passes between two chunks.
pub fn last_chunk(prompt: &[u32], chunk: usize) -> usize {
    (prompt.len() - 1) / chunk * chunk
}
