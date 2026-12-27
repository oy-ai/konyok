// SPDX-License-Identifier: Apache-2.0

//! P01: `fuse::tile` on `common::ffn()` (see its picture).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_ir::{Kernel, TBucket};
use konyok_plan::fuse::tile;
use std::collections::BTreeSet;

fn with(extra: &[&'static dyn Kernel]) -> Vec<&'static dyn Kernel> {
    let mut ks = singles();
    ks.extend_from_slice(extra);
    ks
}

fn run(
    g: &konyok_ir::Graph,
    ks: &[&'static dyn Kernel],
    t: TBucket,
    off: &[&str],
) -> Vec<(&'static str, Vec<u32>)> {
    let off: BTreeSet<&str> = off.iter().copied().collect();
    shape(&tile(g, ks, &cx(g, t), &off).unwrap())
}

#[test]
fn single_node_kernels_cover_everything() {
    assert_eq!(
        run(&ffn(), &singles(), TBucket::Many, &[]),
        vec![
            ("k_embed", vec![0]),
            ("k_norm", vec![1]),
            ("k_linear", vec![2]),
            ("k_linear", vec![3]),
            ("k_glu", vec![4]),
            ("k_linear", vec![5]),
            ("k_add", vec![6]),
            ("k_norm", vec![7]),
        ]
    );
}

#[test]
fn the_ffn_fuses() {
    assert_eq!(
        run(&ffn(), &with(&[&K_FFN]), TBucket::Many, &[]),
        vec![
            ("k_embed", vec![0]),
            ("k_norm", vec![1]),
            ("k_ffn", vec![5, 4, 2, 3]),
            ("k_add", vec![6]),
            ("k_norm", vec![7]),
        ]
    );
}

#[test]
fn off_disables_a_kernel() {
    let s = run(&ffn(), &with(&[&K_FFN]), TBucket::Many, &["k_ffn"]);
    assert_eq!(s.len(), 8);
    assert!(s.iter().all(|(k, _)| *k != "k_ffn"));
}

#[test]
fn an_inner_value_read_outside_blocks_the_fusion() {
    let mut g = ffn();
    g.vals.push(g.vals[8].clone());
    g.nodes.push(common::gnode("t_add", "peek", &[5, 8], &[9]));
    g.vals[9].src = Some(8);
    let s = run(&g, &with(&[&K_FFN]), TBucket::Many, &[]);
    assert!(s.iter().all(|(k, _)| *k != "k_ffn"), "{s:?}");
}

#[test]
fn an_exported_value_may_be_read_outside() {
    let mut g = ffn();
    g.vals.push(g.vals[8].clone());
    g.nodes.push(common::gnode("t_linear", "tap", &[7], &[9]));
    g.vals[9].src = Some(8);
    let s = run(&g, &with(&[&K_NORM_LEAD]), TBucket::Many, &[]);
    assert!(s.contains(&("k_norm_lead", vec![7, 6])), "{s:?}");
    assert!(s.contains(&("k_linear", vec![8])), "{s:?}");
}

#[test]
fn higher_rank_wins_and_ties_go_to_the_smaller_id() {
    let s = run(
        &ffn(),
        &with(&[&K_LINEAR_B, &K_FFN, &K_NORM_LEAD]),
        TBucket::Many,
        &[],
    );
    assert_eq!(
        s,
        vec![
            ("k_embed", vec![0]),
            ("k_norm_lead", vec![1]),
            ("k_ffn", vec![5, 4, 2, 3]),
            ("k_norm_lead", vec![7, 6]),
        ]
    );
    let s = run(&ffn(), &with(&[&K_LINEAR_B]), TBucket::Many, &["k_linear"]);
    assert_eq!(s[2], ("k_linear_b", vec![2]));
}

#[test]
fn guards_follow_the_call_class() {
    let ks = with(&[&K_FFN, &K_FFN_ONE]);
    let one = run(&ffn(), &ks, TBucket::One, &[]);
    let many = run(&ffn(), &ks, TBucket::Many, &[]);
    assert!(one.contains(&("k_ffn_one", vec![5, 4, 2, 3])), "{one:?}");
    assert!(many.contains(&("k_ffn", vec![5, 4, 2, 3])), "{many:?}");
}

#[test]
fn fan_steps_are_ordered_by_their_smallest_node() {
    assert_eq!(
        run(&ffn(), &with(&[&K_FAN]), TBucket::Many, &[]),
        vec![
            ("k_embed", vec![0]),
            ("k_norm", vec![1]),
            ("k_fan", vec![3, 2]),
            ("k_glu", vec![4]),
            ("k_fan", vec![5]),
            ("k_add", vec![6]),
            ("k_norm", vec![7]),
        ]
    );
}

/// A state effect has no value edge (`kv_append` → `attend`): independent steps run in the order
/// of their largest node, so `n3` (the "append") runs before the step whose root `n4` reads it.
#[test]
fn independent_steps_are_ordered_by_their_largest_node() {
    let g = graph(
        6,
        vec![
            gnode("t_embed", "tok", &[0], &[1]),
            gnode("t_linear", "q", &[1], &[2]),
            gnode("t_linear", "k", &[1], &[3]),
            gnode("t_norm", "append", &[3], &[4]),
            gnode("t_linear", "attend", &[2], &[5]),
        ],
    );
    assert_eq!(
        run(&g, &with(&[&K_CHAIN]), TBucket::Many, &[]),
        vec![
            ("k_embed", vec![0]),
            ("k_linear", vec![2]),
            ("k_norm", vec![3]),
            ("k_chain", vec![4, 1]),
        ]
    );
}

#[test]
fn a_node_without_kernel_is_unsupported() {
    let g = ffn();
    let ks: Vec<&'static dyn Kernel> = vec![&K_EMBED, &K_NORM, &K_LINEAR, &K_GLU];
    let e = tile(&g, &ks, &cx(&g, TBucket::Many), &BTreeSet::new()).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Unsupported);
    assert!(e.to_string().contains("res"), "{e}");
}
