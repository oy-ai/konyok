// SPDX-License-Identifier: Apache-2.0

//! The T-S seam checks ( §3.6, written by the first seams, SHYV): the Metal
//! tiling of a fixture row (every plan kernel the registry has), the matches of one kernel per
//! layer, `prepare` on the header for each, and the prologue: every step emitted with a
//! fragment filter that names no fragment (`TraceEnc` `only`), so only the seam's own code runs.
//! Use after `m3`: `#[path = "common/m3.rs"] mod m3; #[path = "common/mk_seam.rs"] mod mk_seam;`.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::m3;
use konyok_exec::plan::PlanLoad;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_ir::kernel::{Backend, LoadCx, Numerics};
use konyok_ir::{Kernel, KernelRegistry, SelectCx};
use konyok_plan::Step;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The Metal plan kernels.
pub fn kernels() -> Vec<&'static dyn Kernel> {
    m3::link();
    KernelRegistry::all()
        .into_iter()
        .filter(|k| k.decl().backend == Backend::Metal && k.decl().numerics == Numerics::Exact)
        .collect()
}

/// A tiled row: its fixture, header-only load, steps of the first call of `kind`.
pub struct Tiled {
    pub rw: m3::Row,
    pub ld: PlanLoad,
    pub steps: Vec<Step>,
}

/// Tile `row` for the class of its first call of `kind` (the whole graph must be covered).
pub fn tile(row: &str, kind: &str) -> Tiled {
    let rw = m3::row(row);
    let c = rw
        .calls
        .iter()
        .find(|c| c.kind == kind)
        .unwrap_or_else(|| panic!("{row}: no {kind} call"))
        .clone();
    let st = m3::step_of(&c, rw.max_t, rw.max_ctx);
    let cx = SelectCx {
        g: &rw.g,
        class: st.class,
        numerics: Numerics::Exact,
        backend: Backend::Metal,
        caps: None,
    };
    let steps = konyok_plan::fuse::tile(&rw.g, &kernels(), &cx, &BTreeSet::new())
        .unwrap_or_else(|e| panic!("{row} ({kind}): {e}"));
    let ld = PlanLoad::header(
        Arc::new(rw.r.clone()),
        Arc::new(rw.g.clone()),
        rw.src.clone(),
        rw.max_t,
        rw.max_ctx,
    )
    .unwrap();
    Tiled { rw, ld, steps }
}

impl Tiled {
    /// `(kernel id, layer of the root)` per step, in plan order.
    pub fn ids(&self) -> Vec<(&'static str, Option<u32>)> {
        self.steps
            .iter()
            .map(|s| (s.kernel.id(), self.rw.g.nodes[s.m.root as usize].layer))
            .collect()
    }

    /// Steps of `kernel` per layer (`None`: outside the layers).
    pub fn per_layer(&self, kernel: &str) -> BTreeMap<Option<u32>, usize> {
        let mut m = BTreeMap::new();
        for (k, l) in self.ids() {
            if k == kernel {
                *m.entry(l).or_insert(0) += 1;
            }
        }
        m
    }

    /// `prepare` every step of `kernels` on the header; how many ran.
    pub fn prepare(&mut self, kernels: &[&str]) -> usize {
        let mut n = 0;
        for s in &self.steps {
            if !kernels.contains(&s.kernel.id()) {
                continue;
            }
            s.kernel
                .prepare(
                    &s.m,
                    &mut LoadCx {
                        g: &self.rw.g,
                        x: &mut self.ld,
                    },
                )
                .unwrap_or_else(|e| panic!("{} at node {}: prepare: {e}", s.kernel.id(), s.m.root));
            n += 1;
        }
        n
    }

    /// Every step of `kernels` prepared and emitted for every step of every own call of the
    /// row, no fragment run: the prologue runs and nothing is launched.
    pub fn prologue(&mut self, kernels: &[&str]) {
        let mut preps = Vec::new();
        for s in &self.steps {
            if kernels.contains(&s.kernel.id()) {
                let p = s
                    .kernel
                    .prepare(
                        &s.m,
                        &mut LoadCx {
                            g: &self.rw.g,
                            x: &mut self.ld,
                        },
                    )
                    .unwrap();
                preps.push((s, p));
            }
        }
        assert!(!preps.is_empty(), "no step of {kernels:?}");
        for c in self.rw.own() {
            for st in self.rw.steps(c) {
                for (s, p) in &preps {
                    let mut e = TraceEnc::new(st.clone(), Some("-"));
                    s.kernel.emit(&s.m, p, &mut e).unwrap_or_else(|err| {
                        panic!(
                            "{} call {} ({}): {} prologue: {err}",
                            self.rw.name,
                            c.i,
                            c.kind,
                            s.kernel.id()
                        )
                    });
                    assert!(
                        e.launches().is_empty(),
                        "{}: launched outside its fragments",
                        s.kernel.id()
                    );
                }
            }
        }
    }
}
