// SPDX-License-Identifier: Apache-2.0

//! W2-16: the pipelined steps of a stretch: positions, slots, events; the `stretch` call of
//! `ds-t4` (oracle b).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::plan::pipeline::steps;

#[test]
fn schedule() {
    let rw = m3::row("ds-t4");
    let c = rw.calls.iter().find(|c| c.kind == "stretch").unwrap();
    let base = &m3::step_of(
        &m3::Call {
            kind: "decode".into(),
            nt: 1,
            ..c.clone()
        },
        rw.max_t,
        rw.max_ctx,
    );
    let v = steps(base, 4);
    assert_eq!(v.len(), 4);
    for (k, s) in v.iter().enumerate() {
        assert_eq!((s.nt, s.p0, s.class), (1, base.p0 + k, base.class));
        let p = s.pipe.unwrap();
        assert_eq!(p.k, k);
        assert!(p.signal > p.wait || k == 0);
    }
    assert!(
        v.windows(2)
            .all(|w| w[0].pipe.unwrap().slot != w[1].pipe.unwrap().slot)
    );
}

#[test]
fn stretch_call() {
    m3::full_kinds("ds-t4", &["stretch"]);
}
