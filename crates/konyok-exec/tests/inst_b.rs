// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b EB1: the graph model counts layer instances (dory's unrolled loops): `n_layers` =
//! 1 + the highest node layer, one cache slot per instance; a linear shared by instances is
//! visited once.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_graph::LoadOptions;
use std::collections::BTreeSet;

fn instances(arch: &'static str) {
    let path = tiny(arch, false);
    let (_, r) = resolved(arch, &path);
    let mut g = konyok_ir::build::types(&r).unwrap();
    konyok_ir::build::weights(&mut g, &r).unwrap();
    let n = 1 + g.nodes.iter().filter_map(|n| n.layer).max().unwrap() as usize;
    let lin: Vec<_> = g.nodes.iter().filter(|n| n.op == "linear").collect();
    let files: BTreeSet<_> = lin
        .iter()
        .filter_map(|n| n.w.first().copied().flatten())
        .map(|wi| r.weights[wi as usize].file.clone())
        .collect();
    let opts = LoadOptions {
        n_ctx: 256,
        ..LoadOptions::default()
    };
    let m = load_graph(arch, &path, &opts);
    assert_eq!(m.info().n_layers, n, "{arch}: layer instances");
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let layout = m.as_causal_lm().unwrap().cache_layout(s).unwrap();
    assert_eq!(layout.layers.len(), n, "{arch}: cache slots");
    let mut seen = 0;
    m.as_linear_sites()
        .unwrap()
        .visit_linears(&mut |_| seen += 1);
    assert_eq!(seen, files.len(), "{arch}: each linear once");
}

#[test]
fn dory_loops_are_instances() {
    instances("dory");
}

#[test]
fn gemma4_layers() {
    instances("gemma4");
}
