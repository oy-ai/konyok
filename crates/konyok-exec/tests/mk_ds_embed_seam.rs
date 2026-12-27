// SPDX-License-Identifier: Apache-2.0

//! S-ds-1: `ds_embed`, `ds_inject` (`mk/ds_embed.rs`). On `ds-t4` the embedding is read by the
//! inject, so `ds_inject` takes it (one top-level match) and `ds_embed` none; the kernel is
//! whole (no fragments): its launch occurs in every recorded token call (oracle b).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_ir::kernel::{Backend, Numerics};
use konyok_ir::{CallClass, KernelRegistry, SelectCx, SeqBucket, TBucket};

fn matches(id: &str, row: &str) -> Vec<Option<u32>> {
    m3::link();
    let k = KernelRegistry::require(id).unwrap();
    let rw = m3::row(row);
    let cx = SelectCx {
        g: &rw.g,
        class: CallClass {
            t: TBucket::Many,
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
    (0..rw.g.nodes.len() as u32)
        .filter_map(|r| konyok_ir::pat::find(&rw.g, k.decl().pat, r, &none))
        .filter(|m| k.guard(m, &cx))
        .map(|m| rw.g.nodes[m.root as usize].layer)
        .collect()
}

#[test]
fn one_inject_at_the_top() {
    for row in ["ds-t4", "ds-t4-v"] {
        assert_eq!(matches("ds_inject", row), [None], "{row}");
        assert!(matches("ds_embed", row).is_empty(), "{row}");
    }
}

#[test]
fn inject_trace() {
    m3::kernel("ds_inject", &["ds-t4"]);
}
