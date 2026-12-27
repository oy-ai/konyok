// SPDX-License-Identifier: Apache-2.0

//! P03: `cache::Plans` (uses `fuse::tile`, P01).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::{Kernel, TBucket};
use konyok_plan::cache::Plans;
use std::collections::BTreeSet;

fn ks() -> Vec<&'static dyn Kernel> {
    let mut ks = singles();
    ks.push(&K_FFN);
    ks
}

fn has_ffn(s: &[(&str, Vec<u32>)]) -> bool {
    s.iter().any(|(k, _)| *k == "k_ffn")
}

#[test]
fn builds_like_tile() {
    let g = ffn();
    let mut p = Plans::new(ks(), BTreeSet::new());
    let want = konyok_plan::fuse::tile(&g, &ks(), &cx(&g, TBucket::One), &BTreeSet::new()).unwrap();
    assert_eq!(
        shape(p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap()),
        shape(&want)
    );
}

#[test]
fn kept_per_class() {
    let g = ffn();
    let mut p = Plans::new(ks(), BTreeSet::new());
    let first = shape(p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap());
    let other = graph(1, vec![]);
    let again = shape(p.get_or_build(&other, &cx(&other, TBucket::One)).unwrap());
    assert_eq!(first, again);
    assert!(
        p.get_or_build(&other, &cx(&other, TBucket::Many))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn exclude_rebuilds_only_that_class() {
    let g = ffn();
    let mut p = Plans::new(ks(), BTreeSet::new());
    assert!(has_ffn(&shape(
        p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap()
    )));
    assert!(has_ffn(&shape(
        p.get_or_build(&g, &cx(&g, TBucket::Many)).unwrap()
    )));
    p.exclude(class(TBucket::One), "k_ffn");
    let one = shape(p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap());
    assert!(!has_ffn(&one) && one.len() == 8, "{one:?}");
    assert!(has_ffn(&shape(
        p.get_or_build(&g, &cx(&g, TBucket::Many)).unwrap()
    )));
}

#[test]
fn off_applies_to_every_class() {
    let g = ffn();
    let mut p = Plans::new(ks(), ["k_ffn"].into_iter().collect());
    assert!(!has_ffn(&shape(
        p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap()
    )));
    assert!(!has_ffn(&shape(
        p.get_or_build(&g, &cx(&g, TBucket::Many)).unwrap()
    )));
}

#[test]
fn a_tile_error_is_not_kept() {
    let g = ffn();
    let mut p = Plans::new(vec![&K_EMBED], BTreeSet::new());
    assert!(p.get_or_build(&g, &cx(&g, TBucket::One)).is_err());
    assert!(p.get_or_build(&g, &cx(&g, TBucket::One)).is_err());
    let empty = graph(1, vec![]);
    assert!(
        p.get_or_build(&empty, &cx(&empty, TBucket::One))
            .unwrap()
            .is_empty()
    );
}

/// A `plan.lock` whose class `label` holds the step lines of `steps` tiled for `t`.
fn lock_of(
    g: &konyok_ir::Graph,
    steps: Vec<konyok_plan::Step>,
    t: TBucket,
) -> konyok_plan::lock::Lock {
    let text = konyok_plan::lock::text(&plan(steps, t), g);
    konyok_plan::lock::Lock {
        header: konyok_plan::lock::Header::default(),
        classes: vec![konyok_plan::lock::ClassLock {
            class: "decode".into(),
            steps: text,
            knobs: vec![],
        }],
    }
}

#[test]
fn a_pin_replays_the_lock() {
    let g = ffn();
    let want = konyok_plan::fuse::tile(&g, &ks(), &cx(&g, TBucket::One), &BTreeSet::new()).unwrap();
    let mut p = Plans::new(ks(), BTreeSet::new());
    p.pin(&lock_of(&g, want.clone(), TBucket::One)).unwrap();
    assert!(p.locked(class(TBucket::One)) && !p.locked(class(TBucket::Many)));
    assert_eq!(
        shape(p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap()),
        shape(&want)
    );
}

#[test]
fn a_pin_beats_the_rank() {
    let g = ffn();
    let mut p = Plans::new(ks(), BTreeSet::new());
    p.pin(&lock_of(&g, ffn_singles(), TBucket::One)).unwrap();
    let one = shape(p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap());
    assert_eq!(one, shape(&ffn_singles()));
    assert!(has_ffn(&shape(
        p.get_or_build(&g, &cx(&g, TBucket::Many)).unwrap()
    )));
}

#[test]
fn a_pin_that_cannot_be_replayed_is_an_error() {
    let g = ffn();
    let mut l = lock_of(&g, ffn_singles(), TBucket::One);
    let first = l.classes[0].steps.split_once(' ').unwrap().0.to_string();
    l.classes[0].steps = l.classes[0].steps.replacen(&first, "k_nope", 1);
    let mut p = Plans::new(ks(), BTreeSet::new());
    p.pin(&l).unwrap();
    let e = p
        .get_or_build(&g, &cx(&g, TBucket::One))
        .unwrap_err()
        .to_string();
    assert!(e.contains("plan.lock") && e.contains("k_nope"), "{e}");
    let mut short = lock_of(&g, ffn_singles(), TBucket::One);
    let lines: Vec<&str> = short.classes[0].steps.lines().collect();
    short.classes[0].steps = lines[1..].iter().map(|l| format!("{l}\n")).collect();
    let mut p = Plans::new(ks(), BTreeSet::new());
    p.pin(&short).unwrap();
    let e = p
        .get_or_build(&g, &cx(&g, TBucket::One))
        .unwrap_err()
        .to_string();
    assert!(e.contains("plan.lock"), "{e}");
    let mut bad = lock_of(&g, ffn_singles(), TBucket::One);
    bad.classes[0].steps = "k_ffn\n".into();
    assert!(Plans::new(ks(), BTreeSet::new()).pin(&bad).is_err());
}

#[test]
fn excluding_a_pinned_kernel_unlocks_the_class() {
    let g = ffn();
    let want = konyok_plan::fuse::tile(&g, &ks(), &cx(&g, TBucket::One), &BTreeSet::new()).unwrap();
    assert!(has_ffn(&shape(&want)));
    let mut p = Plans::new(ks(), BTreeSet::new());
    p.pin(&lock_of(&g, want, TBucket::One)).unwrap();
    p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap();
    p.exclude(class(TBucket::One), "k_ffn");
    assert!(!p.locked(class(TBucket::One)));
    let one = shape(p.get_or_build(&g, &cx(&g, TBucket::One)).unwrap());
    assert!(!has_ffn(&one) && one.len() == 8, "{one:?}");
}
