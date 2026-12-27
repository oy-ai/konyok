// SPDX-License-Identifier: Apache-2.0

//! U03: `compat::to_resolved_arch` with layer instances (konyok-m2b DB1): a layer weight goes to
//! the file layer of its site prefix `layers.<n>.`, not to `w.layer` (an instance).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::compat::to_resolved_arch;
use konyok_mdf::resolved::{BoundWeight, HParams, Resolved, Spec};
use konyok_mdf::schema::Family;

fn bw(site: &str, inst: u32, declared: &str) -> BoundWeight {
    BoundWeight {
        node: 0,
        slot: "w".into(),
        site: site.into(),
        layer: Some(inst),
        src: "main".into(),
        declared: declared.into(),
        file: Some(declared.into()),
        ty: None,
        optional: false,
        fallback: None,
        via: vec![],
    }
}
fn res(weights: Vec<BoundWeight>) -> Resolved {
    Resolved {
        id: "toy".into(),
        family: Family::CausalLm,
        rev: 1,
        hparams: HParams(Default::default()),
        kinds: strs(&["s", "f", "s"]),
        nodes: vec![],
        weights,
        states: vec![],
        applied: vec![],
        sha256: String::new(),
        spec: Spec::DEFAULT,
        preprocess: None,
        taps: None,
    }
}

#[test]
fn the_site_names_the_layer() {
    let a = to_resolved_arch(&res(vec![
        bw("layers.0.wq", 0, "blk.0.attn_q.weight"),
        bw("layers.1.wq", 1, "blk.1.attn_q.weight"),
        bw("layers.2.wq", 2, "blk.2.attn_q.weight"),
        bw("layers.1.wq", 3, "blk.1.attn_q.weight"),
        bw("layers.2.wq", 4, "blk.2.attn_q.weight"),
        bw("layers.2.norm", 4, "blk.2.attn_norm.weight"),
    ]))
    .unwrap();
    assert_eq!(a.layers.len(), 3);
    assert_eq!(a.layers[1].tensors.len(), 1);
    assert_eq!(a.layers[1].tensors["wq"].name, "blk.1.attn_q.weight");
    assert_eq!(a.layers[2].tensors.len(), 2);
    assert_eq!(a.layers[2].tensors["norm"].name, "blk.2.attn_norm.weight");
}

#[test]
fn equal_sites_must_agree() {
    let clash = vec![
        bw("layers.1.wq", 1, "blk.1.attn_q.weight"),
        bw("layers.1.wq", 3, "blk.9.attn_q.weight"),
    ];
    fails_with(to_resolved_arch(&res(clash)), ErrorKind::Format, "wq");
}

#[test]
fn a_site_outside_the_file_layers() {
    fails_with(
        to_resolved_arch(&res(vec![bw("layers.3.wq", 0, "x")])),
        ErrorKind::Format,
        "",
    );
    fails_with(
        to_resolved_arch(&res(vec![bw("wq", 0, "x")])),
        ErrorKind::Format,
        "",
    );
}
