// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-0 (`mk/hy.rs`): the hy kernels tile the whole `hy-t4` graph, in the engine's
//! order (`hy:metal.rs` `forward_chunk`), for a prefill and a decode class; every step prepares
//! on the header and fills the hy library's formats; every prologue runs on every call.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_seam.rs"]
mod mk_seam;

/// The engine's sequence on hy-t4 (layer 0 dense with an indexer, layer 1 MoE with one,
/// layers 2, 3 MoE reusing layer 1's selection).
fn want() -> Vec<(&'static str, Option<u32>)> {
    let mut v = vec![("hy_embed", None)];
    for l in 0..4u32 {
        let l = Some(l);
        v.push((if l == Some(0) { "hy_hc_dots" } else { "hy_hc" }, l));
        v.push(("hy_attn_kv", l));
        v.push((
            if l <= Some(1) {
                "hy_attn_idx"
            } else {
                "hy_attn"
            },
            l,
        ));
        v.push(("hy_hc_post", l));
        v.push(("hy_hc", l));
        v.push((if l == Some(0) { "hy_dense" } else { "hy_moe" }, l));
        v.push(("hy_hc_post", l));
    }
    v.push(("hy_head", None));
    v
}

#[test]
fn tiles_hy_t4_in_engine_order() {
    for kind in ["prefill", "decode"] {
        let t = mk_seam::tile("hy-t4", kind);
        assert_eq!(t.ids(), want(), "{kind}");
    }
}

#[test]
fn prepares_on_the_header() {
    let mut t = mk_seam::tile("hy-t4", "decode");
    let all: Vec<&str> = want().iter().map(|e| e.0).collect();
    assert_eq!(t.prepare(&all), want().len());
    let f = t.ld.fmts("hy").clone();
    assert!(
        !f.gemv.is_empty() && !f.glu.is_empty() && !f.glu2.is_empty() && !f.down.is_empty(),
        "{f:?}"
    );
    let d = t.ld.decls();
    assert_eq!(d.scratch.len(), 43, "{:?}", d.scratch);
    assert_eq!(d.state.len(), 4 + 2, "{:?}", d.state);
}

#[test]
fn prologues_run() {
    let mut t = mk_seam::tile("hy-t4", "decode");
    let all: Vec<&str> = want().iter().map(|e| e.0).collect();
    t.prologue(&all);
}
