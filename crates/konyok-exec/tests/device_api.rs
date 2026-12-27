// SPDX-License-Identifier: Apache-2.0

//! W2-17: `PlanModel` as a `DeviceDecode` (header-only: shape of the sequence API).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

#[path = "common/m3.rs"]
mod m3;

use konyok_graph::DeviceDecode;

#[test]
fn sequence_api() {
    let rw = m3::row("ds-t4");
    let mut m = rw.model();
    let d: &mut dyn DeviceDecode = &mut m;
    assert_eq!(d.pos(), 0);
    assert_eq!(d.n_ctx(), rw.max_ctx);
    assert_eq!(d.chunk(), rw.max_t);
    assert!(d.align() >= 1);
    assert!(d.window() <= d.n_ctx());
    for n in 1..=8 {
        let c = d.verify_cap(n);
        assert!((1..=n).contains(&c), "verify_cap({n}) = {c}");
    }
    d.truncate(0);
    assert_eq!(d.pos(), 0);
    assert!(d.import(&konyok_graph::Snap::default(), 3).is_err());
}
