// SPDX-License-Identifier: Apache-2.0

//! 5M01c follow-up (): `konyok_ir::seam` places a seam by FILE layer, as
//! `take` cuts (`konyok_mdf::compose::layer_files`): on dory a seam at k = 56 sits at the output
//! block, not at the start of the second loop iteration (layer instance 56).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod m5;
use konyok_loader::WeightSource;
use konyok_mdf::compose::PartRef;
use konyok_mdf::resolved::{Resolved, Segment, SourceIx, Sources};
use konyok_mdf::{Limits, Node};
use m5::*;
use std::collections::BTreeMap;
use std::path::Path;

const LIM: Limits = Limits::DEFAULT;

fn dory() -> (Node, SourceIx) {
    link();
    let f = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/headers/dory-flex.json");
    let h = konyok_loader::header::from_json(&std::fs::read_to_string(f).unwrap()).unwrap();
    let mut meta = h.metadata().clone();
    meta.0
        .entry("tokenizer.ggml.tokens".into())
        .or_insert_with(|| {
            konyok_loader::MetaValue::Array(vec![konyok_loader::MetaValue::Str("<dory>".into())])
        });
    let ch = konyok_mdf::layering::choose(&meta, None, None, Default::default(), &LIM).unwrap();
    let doc = konyok_mdf::yaml::parse(&ch.yaml, &LIM).unwrap();
    let ti = konyok_mdf::tensors::index(&h).unwrap();
    (doc, SourceIx { meta, ti })
}

/// dory-flex composed at 16 (end of the input block) and 56 (end of the loops).
fn composed() -> konyok_mdf::compose::Composed {
    let (doc, ix) = dory();
    let text = "mdf: 1\nopset: 1\nid: ident\nfamily: causal_lm\ntokenizer: a\nsources: {a: {path: a.gguf}}\ncompose:\n  - {take: a.pre}\n  - {take: a.layers, range: [0, 16]}\n  - {take: a.layers, range: [16, 56]}\n  - {take: a.layers, range: [56, 72]}\n  - {take: a.post}\n";
    let comp = konyok_mdf::yaml::parse(text, &LIM).unwrap();
    let srcs = Sources(BTreeMap::from([("a".to_string(), ix)]));
    let look = |_: &str, _: &SourceIx, _: Option<&str>| Ok(doc.clone());
    konyok_mdf::compose::resolve(comp, &srcs, &look, &[], &LIM).unwrap()
}

fn layers(lo: u32, hi: u32) -> PartRef {
    PartRef {
        src: "a".into(),
        segment: Segment::Layers,
        layers: Some((lo, hi)),
    }
}

/// The first node of the source whose layer instance is `i`.
fn first_of(r: &Resolved, i: u32) -> usize {
    r.nodes.iter().position(|n| n.layer == Some(i)).unwrap()
}

#[test]
fn a_seam_at_56_sits_at_the_output_block() {
    let c = composed();
    let r = &c.parts["a"];
    let out = first_of(r, 176);
    assert_eq!(
        konyok_ir::seam::boundary(r, &layers(16, 56), true).unwrap(),
        out
    );
    assert_eq!(
        konyok_ir::seam::boundary(r, &layers(56, 72), false).unwrap(),
        out
    );
    assert_ne!(out, first_of(r, 56), "not the second loop iteration");
}

#[test]
fn a_seam_at_16_sits_before_the_loop_glue() {
    let c = composed();
    let r = &c.parts["a"];
    let b = konyok_ir::seam::boundary(r, &layers(0, 16), true).unwrap();
    assert_eq!(
        b,
        konyok_ir::seam::boundary(r, &layers(16, 56), false).unwrap()
    );
    assert!(r.nodes[b].layer.is_none(), "{:?}", r.nodes[b]);
    assert_eq!(r.nodes[b - 1].layer, Some(15));
    assert!(b < first_of(r, 16));
}

#[test]
fn every_seam_of_the_dory_split_is_typed() {
    let c = composed();
    let graphs: BTreeMap<String, konyok_ir::Graph> = c
        .parts
        .iter()
        .map(|(k, r)| (k.clone(), konyok_ir::build::types(r).unwrap()))
        .collect();
    let tys = konyok_ir::seam::check(&c, &graphs).unwrap();
    assert_eq!(tys.len(), 4);
    assert!(tys.iter().all(|t| t.have == t.want));
}
