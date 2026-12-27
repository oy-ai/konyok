// SPDX-License-Identifier: Apache-2.0

//! S-ds-3: the hyper-connection kernels (`mk/ds_hc.rs`) on the `ds-t4` header (4 layers,
//! Engram at layer 1): the tiler's choice among the ds kernels (reverse maximal munch, rank,
//! closed matches: `konyok_plan::fuse::tile` on the covered part) gives per layer one attention
//! pre-norm and one FFN pre-norm, `hc_post_d` wherever a mix follows a post, a lone mix at
//! layers 0 and 1 (nothing before them computed it) and a lone post before the Engram layer and
//! after the last layer; each match prepares header-only; each kernel's launches occur in the
//! recorded token calls (oracle b). The prologue tables are unit tests of the module.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::plan::PlanLoad;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_ir::graph::readers;
use konyok_ir::kernel::{Backend, LoadCx, Numerics};
use konyok_ir::{CallClass, Kernel, KernelRegistry, Match, SelectCx, SeqBucket, TBucket};
use std::collections::BTreeMap;
use std::sync::Arc;

const KS: [&str; 7] = [
    "ds_embed",
    "ds_inject",
    "ds_engram",
    "ds_hc_mix",
    "ds_hc_pre",
    "ds_hc_post",
    "ds_hc_post_d",
];

/// `konyok_plan::fuse::tile` restricted to the ds kernels; nodes no candidate covers are skipped.
fn tile(g: &konyok_ir::Graph, cx: &SelectCx<'_>) -> Vec<(&'static dyn Kernel, Match)> {
    let ks: Vec<&'static dyn Kernel> = KS
        .iter()
        .map(|id| KernelRegistry::require(id).unwrap())
        .collect();
    let rd = readers(g);
    let mut used = vec![false; g.nodes.len()];
    let mut out = Vec::new();
    for root in (0..g.nodes.len()).rev() {
        if used[root] {
            continue;
        }
        let mut best: Option<(i32, &'static dyn Kernel, Match)> = None;
        for &k in &ks {
            let Some(m) = konyok_ir::pat::find(g, k.decl().pat, root as u32, &used) else {
                continue;
            };
            let inside = |r: &u32| m.nodes.iter().any(|x| x.id == *r);
            let closed = m
                .nodes
                .iter()
                .filter(|x| x.id != m.root && !x.export)
                .flat_map(|x| &g.nodes[x.id as usize].outs)
                .all(|v| rd[*v as usize].iter().all(inside));
            if !closed || !k.guard(&m, cx) {
                continue;
            }
            if best.as_ref().is_none_or(|b| k.decl().rank > b.0) {
                best = Some((k.decl().rank, k, m));
            }
        }
        if let Some((_, k, m)) = best {
            for n in &m.nodes {
                used[n.id as usize] = true;
            }
            out.push((k, m));
        }
    }
    out.reverse();
    out
}

#[test]
fn tiling_per_layer() {
    m3::link();
    let rw = m3::row("ds-t4");
    let cx = SelectCx {
        g: &rw.g,
        class: CallClass {
            t: TBucket::One,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        },
        numerics: Numerics::Exact,
        backend: Backend::Metal,
        caps: None,
    };
    let steps = tile(&rw.g, &cx);
    let mut by: BTreeMap<&str, Vec<Option<u32>>> = BTreeMap::new();
    for (k, m) in &steps {
        by.entry(k.id())
            .or_default()
            .push(rw.g.nodes[m.root as usize].layer);
    }
    let l = |v: &[i32]| -> Vec<Option<u32>> {
        v.iter().map(|&i| u32::try_from(i).ok()).collect::<Vec<_>>()
    };
    assert_eq!(by["ds_hc_mix"], l(&[0, 1]));
    assert_eq!(by["ds_hc_post_d"], l(&[0, 1, 2, 2, 3, 3]));
    assert_eq!(by["ds_hc_post"], l(&[0, 3]));
    assert_eq!(by["ds_hc_pre"], l(&[0, 0, 1, 1, 2, 2, 3, 3, -1]));
    assert_eq!(by["ds_engram"], l(&[1]));
    assert_eq!(by["ds_inject"], l(&[-1]));
    assert!(!by.contains_key("ds_embed"));

    let mut ld = PlanLoad::header(
        Arc::new(rw.r.clone()),
        Arc::new(rw.g.clone()),
        rw.src.clone(),
        rw.max_t,
        rw.max_ctx,
    )
    .unwrap();
    for (k, m) in &steps {
        let p = k
            .prepare(
                m,
                &mut LoadCx {
                    g: &rw.g,
                    x: &mut ld,
                },
            )
            .unwrap_or_else(|e| panic!("{} at node {}: {e}", k.id(), m.root));
        if !k.id().starts_with("ds_hc") {
            continue;
        }
        let mut e = TraceEnc::new(m3::step(1, 1100, rw.max_t, rw.max_ctx), None);
        if let Err(err) = k.emit(m, &p, &mut e) {
            assert!(
                err.to_string().contains("F-ds-0"),
                "{} at node {}: {err}",
                k.id(),
                m.root
            );
        }
    }
}

#[test]
fn kernel_traces() {
    for k in ["ds_hc_mix", "ds_hc_pre", "ds_hc_post", "ds_hc_post_d"] {
        m3::kernel(k, &["ds-t4", "ds-t4-v"]);
    }
}
