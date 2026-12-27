// SPDX-License-Identifier: Apache-2.0

//! S-ds-2: `ds_engram` (`mk/ds_engram.rs`): one match per Engram layer (`ds-t4`: layer 1),
//! header-only `prepare`; the prologue table is a unit test of the module.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::plan::PlanLoad;
use konyok_ir::kernel::{Backend, LoadCx, Numerics};
use konyok_ir::{CallClass, KernelRegistry, SelectCx, SeqBucket, TBucket};
use std::sync::Arc;

#[test]
fn one_match_per_engram_layer() {
    m3::link();
    let k = KernelRegistry::require("ds_engram").unwrap();
    let rw = m3::row("ds-t4");
    let mut ld = PlanLoad::header(
        Arc::new(rw.r.clone()),
        Arc::new(rw.g.clone()),
        rw.src.clone(),
        rw.max_t,
        rw.max_ctx,
    )
    .unwrap();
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
    let none = vec![false; rw.g.nodes.len()];
    let mut layers = Vec::new();
    for r in 0..rw.g.nodes.len() as u32 {
        let Some(m) = konyok_ir::pat::find(&rw.g, k.decl().pat, r, &none) else {
            continue;
        };
        if !k.guard(&m, &cx) {
            continue;
        }
        assert_eq!(m.nodes.len(), 3, "gate, linear, rows");
        k.prepare(
            &m,
            &mut LoadCx {
                g: &rw.g,
                x: &mut ld,
            },
        )
        .unwrap();
        layers.push(rw.g.nodes[r as usize].layer);
    }
    assert_eq!(layers, [Some(1)]);
}
