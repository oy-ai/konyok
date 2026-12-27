// SPDX-License-Identifier: Apache-2.0

//! S-ds-6 (T-S): the ds output head matches `ds-t4` once (`ds_logits`), and the device picks
//! once each (the DeepSeek MDF's `argmax` / `sample` nodes after the logits); `ds_pick`
//! prepares header-only and runs its prologue.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::plan::PlanLoad;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_ir::kernel::{Backend, LoadCx, Numerics};
use konyok_ir::{Graph, Kernel, KernelRegistry, Match, SelectCx};
use std::sync::Arc;

/// The matches of `kernel` on `g` in node order where its guard holds (the harness's walk):
/// per match its layer (`-1`: top level).
fn matches(kernel: &str, g: &Graph, st: &konyok_ir::kernel::StepCx) -> Vec<(i64, Match)> {
    m3::link();
    let k: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
    let cx = SelectCx {
        g,
        class: st.class,
        numerics: Numerics::Exact,
        backend: Backend::Metal,
        caps: None,
    };
    let mut used = vec![false; g.nodes.len()];
    let mut out = Vec::new();
    for root in 0..g.nodes.len() as u32 {
        let Some(m) = konyok_ir::pat::find(g, k.decl().pat, root, &used) else {
            continue;
        };
        if !k.guard(&m, &cx) {
            continue;
        }
        for n in &m.nodes {
            used[n.id as usize] = true;
        }
        out.push((g.nodes[root as usize].layer.map_or(-1, i64::from), m));
    }
    out
}

/// Per kernel: the layers it matches on `row` (`ds-t4`), prepared header-only (each prepare
/// declares buffers), and emitted for every call with no fragment (`only` names none): the
/// prologue runs on every step and nothing is launched.
fn seam(row: &str, want: &[(&str, &[i64])]) {
    let rw = m3::row(row);
    let st = m3::step(1, 0, rw.max_t, rw.max_ctx);
    let mut ld = PlanLoad::header(
        Arc::new(rw.r.clone()),
        Arc::new(rw.g.clone()),
        rw.src.clone(),
        rw.max_t,
        rw.max_ctx,
    )
    .unwrap();
    for (kernel, layers) in want {
        let ms = matches(kernel, &rw.g, &st);
        let got: Vec<i64> = ms.iter().map(|m| m.0).collect();
        assert_eq!(&got, layers, "{row}: {kernel} matches by layer");
        let k = KernelRegistry::require(kernel).unwrap();
        for (l, m) in &ms {
            let p = k
                .prepare(
                    m,
                    &mut LoadCx {
                        g: &rw.g,
                        x: &mut ld,
                    },
                )
                .unwrap_or_else(|e| panic!("{kernel} layer {l}: prepare: {e}"));
            for c in rw.own() {
                for s in rw.steps(c) {
                    let mut e = TraceEnc::new(s, Some("-"));
                    k.emit(m, &p, &mut e)
                        .unwrap_or_else(|e| panic!("{kernel} layer {l} call {}: {e}", c.i));
                    assert!(
                        e.launches().is_empty(),
                        "{kernel}: launches with no fragment"
                    );
                }
            }
        }
    }
    assert!(!ld.decls().hints.is_empty(), "{row}: nothing declared");
}

#[test]
fn ds_t4() {
    seam(
        "ds-t4",
        &[
            ("ds_logits", &[-1]),
            ("ds_pick", &[-1]),
            ("ds_pick_sample", &[-1]),
        ],
    );
}

#[test]
fn pick_on_argmax() {
    m3::link();
    let rw = m3::row("ds-t4");
    let g = rw.g.clone();
    let st = m3::step(1, 1100, rw.max_t, rw.max_ctx);
    let ms = matches("ds_pick", &g, &st);
    assert_eq!(ms.len(), 1, "ds_pick on the MDF's argmax");
    let mut ld = PlanLoad::header(
        Arc::new(rw.r.clone()),
        Arc::new(g.clone()),
        rw.src.clone(),
        rw.max_t,
        rw.max_ctx,
    )
    .unwrap();
    let k = KernelRegistry::require("ds_pick").unwrap();
    let p = k
        .prepare(&ms[0].1, &mut LoadCx { g: &g, x: &mut ld })
        .unwrap();
    let mut e = TraceEnc::new(st, Some("-"));
    k.emit(&ms[0].1, &p, &mut e).unwrap();
    assert!(e.launches().is_empty());
}
