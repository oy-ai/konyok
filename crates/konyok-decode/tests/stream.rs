// SPDX-License-Identifier: Apache-2.0

//! M3 W5-07: `Stream` over a mock [`DeviceDecode`]: every draft source yields the greedy
//! continuation, drafts are verified and counted, the device is left as `next` promises.
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "../../konyok-cache/tests/common/dev.rs"]
mod dev;

use dev::Dev;
use konyok_cache::DeviceStream;
use konyok_decode::stream::Stream;
use konyok_graph::{DeviceDecode, DraftSrc};
use konyok_mdf::resolved::Spec;
use konyok_mdf::schema::SpecMode;
use std::time::Duration;

fn prompt(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (7919 + i * 31) % 50_000).collect()
}

/// Prefill `p`, then call `next` until `n` tokens; returns them and the stream.
fn decode(mode: SpecMode, p: &[u32], n: usize, room: usize) -> (Vec<u32>, Stream, Dev) {
    let mut d = Dev::new();
    for c in p.chunks(d.chunk()) {
        d.prefill(
            c,
            None,
            c.as_ptr_range().end == p.as_ptr_range().end,
            None,
            &[],
        )
        .unwrap();
    }
    let spec = Spec {
        mode,
        n_max: 4,
        n_min: 1,
        adaptive: false,
        p_min: 0.0,
    };
    let mut s = Stream::new(spec, 0.0, p);
    let mut out = vec![d.chosen()];
    while out.len() < n {
        let last = *out.last().unwrap();
        let p0 = d.pos();
        let v = s.next(&mut d, last, room, &mut || 0.5).unwrap();
        assert!(
            !v.is_empty() && v.len() <= room,
            "{} tokens for room {room}",
            v.len()
        );
        assert_eq!(d.pos(), p0 + v.len());
        out.extend(v);
    }
    out.truncate(n);
    (out, s, d)
}

#[test]
fn every_mode_yields_the_greedy_continuation() {
    let p = prompt(300);
    for mode in [
        SpecMode::Off,
        SpecMode::Mtp,
        SpecMode::Drafter,
        SpecMode::Ngram,
    ] {
        for room in [1, 3, 40] {
            let want = Dev::greedy(&p, 80 + room);
            let (got, _, d) = decode(mode, &p, 80, room);
            assert!(
                got.len() >= 80,
                "{mode:?} room {room}: {} tokens",
                got.len()
            );
            assert_eq!(got, want[..got.len()], "{mode:?} room {room}");
            let run = d.pos() - p.len();
            assert_eq!(
                d.st,
                Dev::expect(&[&p[..], &want[..run]].concat()),
                "{mode:?} room {room}"
            );
        }
    }
}

#[test]
fn drafts_are_verified_and_counted() {
    let p = prompt(200);
    let (_, s, d) = decode(SpecMode::Mtp, &p, 60, 40);
    let [verifies, drafted, accepted] = s.counts();
    assert!(
        verifies > 0 && d.calls.contains(&"draft") && d.calls.contains(&"verify"),
        "{:?}",
        d.calls
    );
    assert!(
        accepted > 0 && accepted <= drafted && accepted <= 2 * verifies,
        "{:?}",
        s.stats
    );
    assert_eq!(
        (s.stats.verifies, s.stats.drafted, s.stats.accepted),
        (verifies, drafted, accepted)
    );
}

#[test]
fn off_runs_pipelined_stretches() {
    let p = prompt(100);
    let (_, s, d) = decode(SpecMode::Off, &p, 64, 32);
    assert!(
        !d.calls.contains(&"draft") && !d.calls.contains(&"verify"),
        "{:?}",
        d.calls
    );
    assert_eq!(s.stats.stretch_tokens, 64);
}

#[test]
fn a_draft_the_device_cannot_make_ends_the_drafts_not_the_request() {
    let p = prompt(40);
    let mut d = Dev::new();
    d.draft_fails = true;
    d.prefill(&p, None, true, None, &[]).unwrap();
    let spec = Spec {
        mode: SpecMode::Mtp,
        n_max: 3,
        n_min: 1,
        adaptive: true,
        p_min: 0.0,
    };
    let mut s = Stream::new(spec, 0.0, &p);
    let mut out = vec![d.chosen()];
    while out.len() < 60 {
        let last = *out.last().unwrap();
        out.extend(s.next(&mut d, last, 64, &mut || 0.5).unwrap());
    }
    out.truncate(60);
    assert_eq!(out, Dev::greedy(&p, 60));
    assert_eq!(d.calls.iter().filter(|c| **c == "draft").count(), 1);
    assert_eq!(s.stats.draft_missed, 1);
    assert!(s.missed().unwrap().contains("no draft source"));
    assert_eq!(s.counts(), [0, 0, 0]);
    assert!(s.stats.stretch_tokens > 0);
}

#[test]
fn drafts_without_confidences_are_verified() {
    let p = prompt(40);
    let mut d = Dev::new();
    d.no_confidences = true;
    d.draft_miss = usize::MAX;
    d.prefill(&p, None, true, None, &[]).unwrap();
    let spec = Spec {
        mode: SpecMode::Mtp,
        n_max: 3,
        n_min: 1,
        adaptive: true,
        p_min: 0.0,
    };
    let mut s = Stream::new(spec, 0.0, &p);
    let mut out = vec![d.chosen()];
    while out.len() < 60 {
        let last = *out.last().unwrap();
        out.extend(s.next(&mut d, last, 64, &mut || 0.5).unwrap());
    }
    out.truncate(60);
    assert_eq!(out, Dev::greedy(&p, 60));
    let [v, dr, a] = s.counts();
    assert!(v > 0 && dr > 0 && a == dr, "{v} {dr} {a}");
}

/// `count` greedy tokens of an adaptive request on a device whose first `right` drafts are right, up
/// to `longest` a round: the device after them.
fn adaptive(longest: u32, right: usize, count: usize) -> Dev {
    adaptive_after(Duration::ZERO, longest, right, count)
}

/// The rounds of an adaptive request for `count` tokens that checked drafts, and the checked drafts, when
/// the source is sure of its drafts and the first `right` of a round are right. The first `slow` checks
/// take `hiccup` longer.
fn checked(slow: usize, hiccup: Duration, longest: u32, right: usize, count: usize) -> [usize; 2] {
    let p = prompt(40);
    let mut device = Dev::new();
    device.draft_miss = right;
    device.prefill(&p, None, true, None, &[]).unwrap();
    let spec = Spec {
        mode: SpecMode::Mtp,
        n_max: longest,
        n_min: 1,
        adaptive: true,
        p_min: 0.0,
    };
    let mut stream = Stream::new(spec, 0.0, &p);
    let mut out = vec![device.chosen()];
    while out.len() < count {
        if stream.counts()[0] < slow {
            device.hiccup = hiccup;
        }
        let last = *out.last().unwrap();
        let room = count - out.len();
        out.extend(stream.next(&mut device, last, room, &mut || 0.5).unwrap());
    }
    assert_eq!(out, Dev::greedy(&p, count));
    let [rounds, drafts, _] = stream.counts();
    let made = device.made.len();
    assert!(
        made <= rounds + rounds / 4 + 8,
        "{made} rounds made drafts, {rounds} checked them"
    );
    [rounds, drafts]
}

/// [`adaptive`] when the first check of a draft takes `hiccup` longer.
fn adaptive_after(hiccup: Duration, longest: u32, right: usize, count: usize) -> Dev {
    let p = prompt(40);
    let mut device = Dev::new();
    device.hiccup = hiccup;
    device.draft_miss = right;
    device.no_confidences = true;
    device.prefill(&p, None, true, None, &[]).unwrap();
    let spec = Spec {
        mode: SpecMode::Mtp,
        n_max: longest,
        n_min: 1,
        adaptive: true,
        p_min: 0.0,
    };
    let mut stream = Stream::new(spec, 0.0, &p);
    let mut out = vec![device.chosen()];
    while out.len() < count {
        let last = *out.last().unwrap();
        out.extend(stream.next(&mut device, last, 64, &mut || 0.5).unwrap());
    }
    out.truncate(count);
    assert_eq!(out, Dev::greedy(&p, count));
    device
}

/// One draft more than planned is made only now and then: it costs a pass of the draft source.
#[test]
fn an_extra_draft_is_rare() {
    let made = adaptive(3, 1, 120).made;
    assert!(made.len() > 16, "{made:?}");
    let longer = made.iter().filter(|&&count| count > 1).count();
    assert!(longer <= made.len() / 2, "{made:?}");
}

#[test]
fn drafts_that_are_never_kept_stop() {
    let made = adaptive(1, 0, 400).made;
    assert!(!made.is_empty() && made.len() < 40, "{made:?}");
    let kept = adaptive(1, 1, 400).made;
    assert!(kept.len() > 150, "{kept:?}");
}

/// One disturbed measurement does not end the drafts of a request.
#[test]
fn drafts_come_back_after_a_slow_check() {
    let made = adaptive_after(Duration::from_millis(50), 1, 1, 400).made;
    assert!(made.len() > 100, "{made:?}");
}

/// The first checks of a device also build its kernels: a sure source drafts on after them.
#[test]
fn slow_first_checks_do_not_end_sure_drafts() {
    for slow in [0, 1, 4] {
        let [rounds, _] = checked(slow, Duration::from_millis(500), 1, 1, 400);
        assert!(
            rounds > 150,
            "{slow} slow checks: {rounds} rounds with drafts"
        );
    }
}

/// When every draft is kept, a short answer already gets as many a round as it may.
#[test]
fn kept_drafts_become_longer_at_once() {
    let [rounds, drafts] = checked(1, Duration::from_millis(500), 3, 3, 128);
    assert!(rounds <= 42, "{drafts} drafts in {rounds} rounds");
}

/// A head that is switched on drafts for a request beside others without another setting; the n-gram
/// drafter does not.
#[test]
fn a_head_drafts_in_shared_rows() {
    let plan = |mode| {
        let spec = Spec {
            mode,
            n_max: 1,
            ..Spec::default()
        };
        let mut stream = Stream::new(spec, 0.0, &[1, 2, 3]);
        assert!(stream.drafts_among(64));
        stream.row_plan(8)
    };
    assert_eq!(plan(SpecMode::Mtp), Some((DraftSrc::Mtp, 1)));
    assert_eq!(plan(SpecMode::Ngram), None);
    assert_eq!(plan(SpecMode::Off), None);
}
