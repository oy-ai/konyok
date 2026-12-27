// SPDX-License-Identifier: Apache-2.0

//! M3 W5-05: requests on a mock [`DeviceDecode`]: host and device token choice give the greedy
//! continuation, the live prefix is reused, cancel and length end a request, a lazy grammar hands
//! device decode over to host logits.
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/dev.rs"]
mod dev;

use burn::tensor::Tensor;
use dev::Dev;
use konyok_cache::device::{Job, Live, run};
use konyok_cache::snap::{CacheOpts, PromptCache};
use konyok_cache::{Event, FinishReason, SelectOutcome, SeqStats, SlotId, TokenSelector};
use konyok_core::{Error, Result};
use konyok_graph::{DeviceDecode, DeviceSampling};
use std::cell::Cell;

/// Greedy on host logits; device sampling (greedy) for the first `device` tokens, then a lazy
/// grammar "triggers" and it needs the logits.
struct Sel {
    device: usize,
    booked: usize,
    stop_at: Option<u32>,
}

impl Sel {
    fn book(&mut self, id: u32) -> SelectOutcome {
        self.booked += 1;
        if self.stop_at == Some(id) {
            SelectOutcome::Last { id, logprob: None }
        } else {
            SelectOutcome::Token { id, logprob: None }
        }
    }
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
        Some(Ok(self.book(id)))
    }
    fn device_sampling(&self) -> Option<DeviceSampling> {
        (self.booked < self.device).then_some(DeviceSampling {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            ban: [konyok_graph::NO_BAN; konyok_graph::BAN_MAX],
        })
    }
    fn accept_chosen(&mut self, _: SlotId, id: u32) -> Result<SelectOutcome> {
        assert!(
            self.booked < self.device,
            "a device token after the hand-over"
        );
        Ok(self.book(id))
    }
}

fn live() -> Live {
    Live {
        keys: Vec::new(),
        cache: PromptCache::new(CacheOpts::default()),
        disk: None,
    }
}

fn prompt(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (seed * 7919 + i * 31) % 50_000)
        .collect()
}

/// Run one request; returns the emitted tokens, the finish reason and the stats.
fn go(
    d: &mut Dev,
    l: &mut Live,
    p: &[u32],
    max: usize,
    sel: &mut Sel,
    cancel_after: usize,
) -> (Vec<u32>, FinishReason, SeqStats) {
    let out = std::cell::RefCell::new(Vec::new());
    let n = Cell::new(0);
    let cancelled = || n.get() >= cancel_after;
    let mut emit = |e: Event| {
        if let Event::Token { id, .. } = e {
            out.borrow_mut().push(id);
            n.set(n.get() + 1);
        }
    };
    let job = Job {
        request: 7,
        slot: SlotId(0),
        prompt: p,
        media: &[],
        max_tokens: max,
        use_cache: true,
        selector: sel,
        stream: None,
        cancelled: &cancelled,
        emit: &mut emit,
    };
    let (r, st) = run(d, None, l, job).unwrap();
    (out.into_inner(), r, st)
}

#[test]
fn host_and_device_choice_give_the_greedy_continuation() {
    let p = prompt(1, 300);
    let want = Dev::greedy(&p, 40);
    for device in [0, 1000] {
        let (mut d, mut l) = (Dev::new(), live());
        let mut sel = Sel {
            device,
            booked: 0,
            stop_at: None,
        };
        let (toks, why, st) = go(&mut d, &mut l, &p, 40, &mut sel, usize::MAX);
        assert_eq!(
            (toks, why),
            (want.clone(), FinishReason::Length),
            "device {device}"
        );
        assert_eq!((st.prompt_tokens, st.generated), (300, 40));
        assert_eq!(d.st, Dev::expect(&[&p[..], &want[..39]].concat()));
        if device > 0 {
            assert!(d.calls.contains(&"stretch"), "{:?}", d.calls);
        }
    }
}

#[test]
fn a_lazy_grammar_hands_over_to_host_logits() {
    let p = prompt(2, 200);
    let want = Dev::greedy(&p, 30);
    let (mut d, mut l) = (Dev::new(), live());
    let mut sel = Sel {
        device: 5,
        booked: 0,
        stop_at: None,
    };
    let (toks, why, _) = go(&mut d, &mut l, &p, 30, &mut sel, usize::MAX);
    assert_eq!((toks, why), (want.clone(), FinishReason::Length));
    assert_eq!(d.st, Dev::expect(&[&p[..], &want[..29]].concat()));
}

#[test]
fn stop_cancel_and_context_end_a_request() {
    let p = prompt(3, 100);
    let want = Dev::greedy(&p, 50);
    let (mut d, mut l) = (Dev::new(), live());
    let mut sel = Sel {
        device: 1000,
        booked: 0,
        stop_at: Some(want[9]),
    };
    let (toks, why, _) = go(&mut d, &mut l, &p, 50, &mut sel, usize::MAX);
    assert_eq!((toks, why), (want[..10].to_vec(), FinishReason::Stop));
    assert_eq!(d.pos(), 109);
    let (mut d, mut l) = (Dev::new(), live());
    let mut sel = Sel {
        device: 0,
        booked: 0,
        stop_at: None,
    };
    let (toks, why, _) = go(&mut d, &mut l, &p, 50, &mut sel, 3);
    assert_eq!((&toks[..], why), (&want[..3], FinishReason::Stop));
    let (mut d, mut l) = (Dev::new(), live());
    d.n_ctx = 110;
    let mut sel = Sel {
        device: 1000,
        booked: 0,
        stop_at: None,
    };
    let (toks, why, _) = go(&mut d, &mut l, &p, 50, &mut sel, usize::MAX);
    assert_eq!((&toks[..], why), (&want[..10], FinishReason::Length));
}

#[test]
fn the_next_turn_reuses_the_live_sequence() {
    let p = prompt(4, 500);
    let (mut d, mut l) = (Dev::new(), live());
    let mut sel = Sel {
        device: 1000,
        booked: 0,
        stop_at: None,
    };
    let (g, _, st) = go(&mut d, &mut l, &p, 20, &mut sel, usize::MAX);
    assert_eq!(st.cached_tokens, 0);
    let p2 = [&p[..], &g[..], &prompt(5, 50)[..]].concat();
    let mut sel = Sel {
        device: 0,
        booked: 0,
        stop_at: None,
    };
    let (g2, _, st) = go(&mut d, &mut l, &p2, 10, &mut sel, usize::MAX);
    assert_eq!(st.cached_tokens, 519, "every run position is reused");
    assert_eq!(g2, Dev::greedy(&p2, 10));
    assert_eq!(
        d.calls.iter().filter(|c| **c == "prefill").count(),
        8 + 1 + 9,
        "64-token chunks, then one-token host steps"
    );
}

#[test]
fn an_empty_or_too_long_prompt_is_refused() {
    let (mut d, mut l) = (Dev::new(), live());
    d.n_ctx = 100;
    for p in [Vec::new(), prompt(6, 100)] {
        let mut sel = Sel {
            device: 0,
            booked: 0,
            stop_at: None,
        };
        let mut emit = |_: Event| {};
        let job = Job {
            request: 1,
            slot: SlotId(0),
            prompt: &p,
            media: &[],
            max_tokens: 4,
            use_cache: true,
            selector: &mut sel,
            stream: None,
            cancelled: &|| false,
            emit: &mut emit,
        };
        assert!(run(&mut d, None, &mut l, job).is_err());
    }
}
