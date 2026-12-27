// SPDX-License-Identifier: Apache-2.0

//! S-ds-0: the ds family (`mk/ds.rs`) through its kernels on the `ds-t4` header: every ds plan
//! kernel prepares header-only, and the buffers it declares are the engine's `Act` fields at
//! the engine's sizes (`ds:metal/mod.rs:635–689`). The family's tables (sizes, state parts,
//! knobs, rope words) have unit tests in `mk/ds.rs`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::plan::PlanLoad;
use konyok_ir::kernel::{Backend, LoadCx, Numerics};
use konyok_ir::{CallClass, Kernel, KernelRegistry, SelectCx, SeqBucket, TBucket};
use std::sync::Arc;

fn ds_kernels() -> Vec<&'static dyn Kernel> {
    m3::link();
    KernelRegistry::all()
        .into_iter()
        .filter(|k| k.id().starts_with("ds_") && k.decl().backend == Backend::Metal)
        .collect()
}

#[test]
fn every_ds_kernel_prepares_on_the_header() {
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
    let ks = ds_kernels();
    assert!(ks.len() >= 7, "ds kernels: {}", ks.len());
    let none = vec![false; rw.g.nodes.len()];
    let mut prepared = 0;
    for k in ks {
        for root in 0..rw.g.nodes.len() as u32 {
            let Some(m) = konyok_ir::pat::find(&rw.g, k.decl().pat, root, &none) else {
                continue;
            };
            if !k.guard(&m, &cx) {
                continue;
            }
            k.prepare(
                &m,
                &mut LoadCx {
                    g: &rw.g,
                    x: &mut ld,
                },
            )
            .unwrap_or_else(|e| panic!("{} at node {root}: {e}", k.id()));
            prepared += 1;
        }
    }
    assert!(prepared > 20, "{prepared} matches");
    let d = ld.decls();
    let row = |hint: &str| {
        let r: Vec<u64> = d
            .hints
            .iter()
            .filter(|h| h.2 == hint)
            .map(|h| h.3)
            .collect();
        assert!(!r.is_empty(), "no value hinted {hint}");
        assert!(r.iter().all(|&b| b == r[0]), "{hint}: {r:?}");
        r[0]
    };
    assert_eq!(row("x"), 4 * 5120 * 4);
    assert_eq!(row("cur"), 5120 * 4);
    assert_eq!(row("pa"), 20 * 25 * 4);
    assert_eq!(row("pf"), 20 * 25 * 4);
    assert_eq!(row("att"), 5120 * 4);
    assert_eq!(row("ffo"), 5120 * 4);
    assert_eq!(row("ekv"), 5 * 5120 * 4);
    assert_eq!(row("erows"), 3 * 8 * 256 * 4);
    let scratch = |name: &str| d.scratch.iter().find(|s| s.0 == name).map(|s| s.1);
    assert_eq!(scratch("xa"), Some(640 * 64 * 512 * 2));
    assert_eq!(scratch("cnt"), Some(64));
}
