// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! A device that drafts from texts it knows: of two drafts the first is right, the second wrong.
#![allow(dead_code, clippy::unwrap_used, clippy::panic)]

use konyok_cache::DeviceStream;
use konyok_core::Result;
use konyok_exec::plan::run::PlanModel;
use konyok_graph::{DeviceDecode, DeviceSampling, DraftSrc, Snap, Verified, VerifyCall};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

/// What happened to the drafts.
#[derive(Debug, Default)]
pub struct Seen {
    /// Rewinds behind a refused draft.
    pub refused: usize,
    /// Copies taken of a sequence between a refused draft and its next call.
    pub copied_behind_a_refusal: usize,
}

pub struct Guessed {
    model: PlanModel,
    /// Prompt and answer of every request.
    texts: Vec<Vec<u32>>,
    slot: usize,
    behind_a_refusal: BTreeSet<usize>,
    seen: Arc<Mutex<Seen>>,
}

pub fn on(model: PlanModel, texts: Vec<Vec<u32>>) -> (Guessed, Arc<Mutex<Seen>>) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let device = Guessed {
        model,
        texts,
        slot: 0,
        behind_a_refusal: BTreeSet::new(),
        seen: seen.clone(),
    };
    (device, seen)
}

macro_rules! as_the_model {
    ($(fn $name:ident(&self $(, $arg:ident: $of:ty)*) -> $out:ty;)*) => {
        $(fn $name(&self $(, $arg: $of)*) -> $out {
            self.model.$name($($arg),*)
        })*
    };
}

impl DeviceDecode for Guessed {
    as_the_model! {
        fn pos(&self) -> usize;
        fn n_ctx(&self) -> usize;
        fn n_vocab(&self) -> usize;
        fn chunk(&self) -> usize;
        fn chosen(&self) -> u32;
        fn verify_cap(&self, rows: usize) -> usize;
        fn align(&self) -> usize;
        fn window(&self) -> usize;
        fn resume_point(&self, shared: usize) -> usize;
        fn snapshot_point(&self) -> Option<usize>;
        fn snapshot_bytes(&self, lo: usize, hi: usize) -> Option<usize>;
        fn slots(&self) -> usize;
        fn bans(&self) -> bool;
        fn call_rows(&self) -> usize;
    }
    fn truncate(&mut self, pos: usize) {
        if pos > 0 && pos < self.model.pos() {
            self.behind_a_refusal.insert(self.slot);
            self.seen.lock().unwrap().refused += 1;
        } else if pos == 0 {
            self.behind_a_refusal.remove(&self.slot);
        }
        self.model.truncate(pos);
    }
    fn prefill(
        &mut self,
        tokens: &[u32],
        rows: Option<&konyok_media::Rows>,
        last: bool,
        sampling: Option<DeviceSampling>,
        uniforms: &[f32],
    ) -> Result<Vec<f32>> {
        self.behind_a_refusal.remove(&self.slot);
        self.model.prefill(tokens, rows, last, sampling, uniforms)
    }
    fn stretch(&mut self, last: u32, count: usize, uniforms: &[f32]) -> Result<Vec<u32>> {
        self.behind_a_refusal.remove(&self.slot);
        self.model.stretch(last, count, uniforms)
    }
    fn verify(&mut self, tokens: &[u32], drafts: bool, uniforms: &[f32]) -> Result<Verified> {
        self.behind_a_refusal.remove(&self.slot);
        self.model.verify(tokens, drafts, uniforms)
    }
    fn verify_many(&mut self, calls: &[VerifyCall<'_>]) -> Result<Vec<Verified>> {
        for call in calls {
            self.behind_a_refusal.remove(&call.slot);
        }
        self.model.verify_many(calls)
    }
    fn draft(&mut self, _: DraftSrc, last: u32, count: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let at = self.model.pos();
        let text = self.texts.iter().find(|text| text.get(at) == Some(&last));
        let right = text.and_then(|text| text.get(at + 1)).copied();
        let drafts = right.into_iter().chain([last ^ 1]).take(count).collect();
        Ok((drafts, Vec::new()))
    }
    fn export(&mut self, lo: usize, hi: usize) -> Result<Snap> {
        let behind = hi == self.model.pos() && self.behind_a_refusal.contains(&self.slot);
        let copy = self.model.export(lo, hi)?;
        self.seen.lock().unwrap().copied_behind_a_refusal += usize::from(behind);
        Ok(copy)
    }
    fn import(&mut self, copy: &Snap, at: usize) -> Result<()> {
        self.model.import(copy, at)
    }
    fn set_idle(&mut self, slot: usize, idle: bool) {
        self.model.set_idle(slot, idle);
    }
    fn claim(&mut self, positions: usize) -> Result<bool> {
        self.model.claim(positions)
    }
    fn select(&mut self, slot: usize) -> Result<()> {
        self.slot = slot;
        self.model.select(slot)
    }
    /// The drafts come from the texts: the model's own head has nothing to keep.
    fn will_draft(&mut self, _: bool) {}
}

/// Two drafts in every round.
pub struct Drafts;

impl DeviceStream for Drafts {
    fn next(
        &mut self,
        device: &mut dyn DeviceDecode,
        last: u32,
        room: usize,
        _: &mut dyn FnMut() -> f32,
    ) -> Result<Vec<u32>> {
        let drafts = device.draft(DraftSrc::Mtp, last, 2.min(room - 1))?.0;
        let at = device.pos();
        let rows = [&[last], drafts.as_slice()].concat();
        let chosen = device.verify(&rows, false, &[])?.chosen;
        let kept = drafts.iter().zip(&chosen).take_while(|(a, b)| a == b);
        let kept = kept.count();
        device.truncate(at + 1 + kept);
        Ok(chosen[..=kept].to_vec())
    }
    fn row_plan(&mut self, room: usize) -> Option<(DraftSrc, usize)> {
        (room > 1).then(|| (DraftSrc::Mtp, 2.min(room - 1)))
    }
}
