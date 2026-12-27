// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b EB3: `GraphArch::resolve_mdf_with` applies override patches after the document is
//! chosen; `load` takes them from `options.extra["mdf"]["set"]` (and `KONYOK_MDF_SET`) and
//! refuses a bad one.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_exec::arch::GraphArch;
use konyok_graph::LoadOptions;
use std::sync::Arc;

fn loops(r: &konyok_mdf::Resolved) -> usize {
    1 + r.nodes.iter().filter_map(|n| n.layer).max().unwrap() as usize
}

#[test]
fn patches_change_the_resolve() {
    let path = tiny("dory", false);
    link();
    let src: Arc<dyn konyok_loader::source::WeightSource> =
        Arc::from(konyok_loader::open_weights(&path).unwrap());
    let arch = GraphArch { id: "dory" };
    let base = arch.resolve_mdf_with(src.as_ref(), &[]).unwrap();
    let lim = konyok_mdf::Limits::DEFAULT;
    let set = |v: &str| {
        konyok_mdf::patch::parse_set(&format!("hparams.n_loops={{value: {v}}}"), &lim).unwrap()
    };
    let one = arch.resolve_mdf_with(src.as_ref(), &[set("1")]).unwrap();
    let three = arch.resolve_mdf_with(src.as_ref(), &[set("3")]).unwrap();
    assert_eq!(loops(&one) + 4, loops(&base));
    assert_eq!(loops(&three), loops(&base) + 4);
    assert!(arch.resolve_mdf_with(src.as_ref(), &[set("0")]).is_err());
}

#[test]
fn load_reads_extra_mdf_set() {
    let path = tiny("dory", false);
    let opts = |v: serde_json::Value| LoadOptions {
        n_ctx: 256,
        extra: serde_json::json!({"mdf": {"set": {"hparams.n_loops": {"value": v}}}}),
        ..LoadOptions::default()
    };
    let m = load_graph("dory", &path, &opts(serde_json::json!(3)));
    let base = load_graph(
        "dory",
        &path,
        &LoadOptions {
            n_ctx: 256,
            ..LoadOptions::default()
        },
    );
    assert_eq!(m.info().n_layers, base.info().n_layers + 4);
    let (device, caps) = dev();
    let src: Arc<dyn konyok_loader::source::WeightSource> =
        Arc::from(konyok_loader::open_weights(&path).unwrap());
    let bad = opts(serde_json::json!(17));
    let req = konyok_graph::LoadRequest {
        path: &path,
        source: src.clone(),
        resolved: konyok_graph::resolve_builtin_mdf("dory", src.as_ref()).unwrap(),
        transforms: konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
        device,
        caps,
        options: &bad,
    };
    use konyok_graph::ModelArch;
    assert!(
        GraphArch { id: "dory" }.load(req).is_err(),
        "n_loops 17 is refused"
    );
}
