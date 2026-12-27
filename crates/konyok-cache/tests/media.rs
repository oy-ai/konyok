// SPDX-License-Identifier: Apache-2.0

//! 3v NV5: images through the scheduler. A request's `media` spans reach every `SeqChunk` of its
//! sequence (V12-12), a prefill chunk never splits an image's rows (V12-12), and the prompt cache
//! reuses a prefix only up to the first image that differs, never into an image (V12-13,
//! `media_prefix`).
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use common::*;
use konyok_cache::prompt::media_prefix;
use konyok_cache::{
    PromptCacheConfig, Scheduler, SchedulerConfig, SeqRequest, SlotConfig, Unlimited,
};
use konyok_core::Result;
use konyok_graph::cache::{CacheLayout, SequenceCache};
use konyok_graph::{CausalLm, ForwardBatch, ForwardCtx, ForwardOutput, LayerSchedule, MediaSpan};
use konyok_media::{Media, Pre};
use konyok_tokenizer::{TokenId, Tokenizer};
use std::sync::{Arc, Mutex};

/// The image placeholder of these tests.
const PAD: TokenId = 5;

/// One forward chunk as the model saw it: `pos0`, rows, `(at, key)` of its media spans.
type Seen = (usize, usize, Vec<(usize, u64)>);

/// The fake model, recording the chunks of every forward.
struct Rec {
    lm: FakeLm,
    seen: Mutex<Vec<Seen>>,
}

impl Rec {
    fn new() -> Rec {
        Rec {
            lm: FakeLm::kv_only(),
            seen: Mutex::new(Vec::new()),
        }
    }
    fn take(&self) -> Vec<Seen> {
        std::mem::take(&mut *self.seen.lock().unwrap())
    }
}

impl CausalLm for Rec {
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        self.lm.cache_layout(schedule)
    }
    fn tokenizer(&self) -> &dyn Tokenizer {
        self.lm.tokenizer()
    }
    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        self.seen.lock().unwrap().extend(batch.seqs.iter().map(|c| {
            let spans = c.media.iter().map(|m| (m.at, m.media.key)).collect();
            (c.pos0, c.tokens.len(), spans)
        }));
        self.lm.forward(batch, caches, ctx)
    }
}

fn image(key: u64, n: usize) -> Arc<Media> {
    Arc::new(Media {
        key,
        n_tokens: n,
        pre: Pre {
            entries: Vec::new(),
            tiles: [1, 1],
            overview: None,
        },
        lead: Vec::new(),
        tail: Vec::new(),
        pad: PAD,
        grid: [1, n as u32],
    })
}

fn cfg(chunk: usize, cache: bool) -> SchedulerConfig {
    SchedulerConfig {
        slots: SlotConfig {
            n_slots: 1,
            step_tokens: 16,
            prefill_chunk: chunk,
        },
        n_ctx: 64,
        page_tokens: 4,
        kv_pages: None,
        prompt_cache_pages: if cache { 32 } else { 0 },
        max_queue: 4,
        prompt_cache: PromptCacheConfig {
            enabled: cache,
            ..PromptCacheConfig::default()
        },
        owner: "fake".into(),
        speculative: Default::default(),
    }
}

/// A 10-token prompt whose rows 3..9 are one image of key `key`.
fn request(id: u64, key: u64, n: usize) -> SeqRequest {
    let mut p = prompt(1, 10);
    p[3..9].fill(PAD);
    SeqRequest {
        id,
        prompt: p,
        max_tokens: n,
        selector: Box::new(Greedy::new().0),
        adapter: None,
        lease: None,
        use_prompt_cache: true,
        fast: false,
        drafter: None,
        stream: None,
        media: vec![MediaSpan {
            at: 3,
            media: image(key, 6),
        }],
    }
}

fn run(rec: &Rec, sc: &mut Scheduler, r: SeqRequest) -> Vec<Seen> {
    sc.submit(r).unwrap();
    sc.run_until_idle(rec, 100).unwrap();
    rec.take()
}

#[test]
fn chunks_keep_runs_whole() {
    let rec = Rec::new();
    let mut sc = Scheduler::new(
        &rec,
        sequential(),
        cfg(4, false),
        &dev(),
        Arc::new(Unlimited),
    )
    .unwrap();
    let seen = run(&rec, &mut sc, request(1, 7, 1));
    let chunks: Vec<(usize, usize)> = seen.iter().map(|s| (s.0, s.1)).collect();
    assert_eq!(
        chunks,
        [(0, 3), (3, 6), (9, 1)],
        "prefill chunks 0..3, 3..9, 9..10"
    );
}

#[test]
fn chunk_lists_spans() {
    let rec = Rec::new();
    let mut sc = Scheduler::new(
        &rec,
        sequential(),
        cfg(4, false),
        &dev(),
        Arc::new(Unlimited),
    )
    .unwrap();
    let seen = run(&rec, &mut sc, request(1, 7, 1));
    let spans: Vec<Vec<(usize, u64)>> = seen.iter().map(|s| s.2.clone()).collect();
    assert_eq!(spans, [vec![], vec![(3, 7)], vec![(3, 7)]]);
}

#[test]
fn decode_keeps_spans() {
    let rec = Rec::new();
    let mut sc = Scheduler::new(
        &rec,
        sequential(),
        cfg(16, false),
        &dev(),
        Arc::new(Unlimited),
    )
    .unwrap();
    let seen = run(&rec, &mut sc, request(1, 7, 4));
    let decode: Vec<&Seen> = seen.iter().filter(|s| s.0 >= 10).collect();
    assert_eq!(decode.len(), 3, "{seen:?}");
    assert!(
        decode.iter().all(|s| s.1 == 1 && s.2 == [(3, 7)]),
        "{seen:?}"
    );
}

/// The first prefill position of a request run after `first` with the same tokens.
fn reuse(first: u64, second: u64) -> usize {
    let rec = Rec::new();
    let mut sc = Scheduler::new(
        &rec,
        sequential(),
        cfg(16, true),
        &dev(),
        Arc::new(Unlimited),
    )
    .unwrap();
    run(&rec, &mut sc, request(1, first, 1));
    run(&rec, &mut sc, request(2, second, 1))[0].0
}

#[test]
fn reuse_stops_at_a_new_image() {
    assert!(
        reuse(7, 8) <= 3,
        "a different image at row 3: nothing from row 3 on is reused"
    );
}

#[test]
fn reuse_keeps_the_same_image() {
    assert!(reuse(7, 7) >= 9, "the same image: the prefix runs past it");
}

mod prefix {
    use super::media_prefix;

    #[test]
    fn no_media_is_the_token_prefix() {
        assert_eq!(media_prefix(7, &[], &[]), 7);
    }

    #[test]
    fn equal_spans_keep_the_prefix() {
        let s = [(3, 6, 7)];
        assert_eq!(media_prefix(12, &s, &s), 12);
        assert_eq!(media_prefix(2, &s, &s), 2);
    }

    #[test]
    fn a_differing_span_cuts_at_its_start() {
        assert_eq!(media_prefix(12, &[(3, 6, 7)], &[(3, 6, 8)]), 3);
        assert_eq!(media_prefix(12, &[(3, 6, 7)], &[(3, 5, 7)]), 3);
        assert_eq!(media_prefix(12, &[(3, 6, 7)], &[(4, 6, 7)]), 3);
        assert_eq!(media_prefix(12, &[(3, 6, 7)], &[]), 3);
        assert_eq!(
            media_prefix(12, &[(1, 2, 7), (5, 2, 9)], &[(1, 2, 7), (5, 2, 4)]),
            5
        );
    }

    #[test]
    fn never_inside_a_span() {
        assert_eq!(media_prefix(5, &[(3, 6, 7)], &[(3, 6, 7)]), 3);
        assert_eq!(media_prefix(9, &[(3, 6, 7)], &[(3, 6, 7)]), 9);
    }
}
