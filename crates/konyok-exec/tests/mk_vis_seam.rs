// SPDX-License-Identifier: Apache-2.0

//! Seam V10b (`mk/vis.rs`): the vision kernels tile the whole `deepseek41v` graph of
//! `ds-t4-v`'s mmproj in the engine's order (`ds:vision/metal.rs` `encode`): `vis_patch`, per
//! block `vis_kv` then `vis_block`, `vis_proj`; header-only `prepare` (the padded patch
//! weight a derived weight, the scratch of the largest image); prologues on the vision call.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_seam.rs"]
mod mk_seam;

const ROW: &str = "ds-t4-v/mmproj";

#[test]
fn tiles_in_engine_order() {
    let t = mk_seam::tile(ROW, "vision");
    let n =
        t.rw.r
            .hparams
            .get("n_layer")
            .and_then(|v| v.as_i64())
            .unwrap() as u32;
    let mut want = vec![("vis_patch", None)];
    for l in 0..n {
        want.push(("vis_kv", Some(l)));
        want.push(("vis_block", Some(l)));
    }
    want.push(("vis_proj", None));
    assert_eq!(t.ids(), want);
}

#[test]
fn prepare_and_prologue() {
    let ks = ["vis_patch", "vis_kv", "vis_block", "vis_proj"];
    let mut t = mk_seam::tile(ROW, "vision");
    let n = t.steps.len();
    assert_eq!(t.prepare(&ks), n);
    assert_eq!(t.ld.decls().scratch.len(), 16, "{:?}", t.ld.decls().scratch);
    t.prologue(&ks);
}
