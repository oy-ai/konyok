// SPDX-License-Identifier: Apache-2.0

//! 6S04c (): the engine config's `fusion.disable` / `kernels.force` reach
//! `GraphModel::load` under the per-load `kernel_force` (`konyok_exec::force::merged`). The config is
//! process-global and installed once, so this binary holds ONE test that installs it first.
//!
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_graph::{LoadRequest, ModelArch};
use konyok_ir::{CallClass, SeqBucket, TBucket};
use konyok_loader::source::WeightSource;
use m5::*;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Lifts of the tiny qwen3's default eager tiling (decode and prefill), each with a fallback.
const CFG_OFF: &str = "f_ffn";
const LOAD_OFF: &str = "f_head";

fn load(force: &[(&str, &str)]) -> konyok_exec::model::GraphModel {
    let path = tiny("qwen3", false);
    let (device, caps) = dev();
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    let mut o = opts(konyok_ops::NumericsProfile::F32);
    o.kernel_force = force
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let g = konyok_exec::arch::GraphArch { id: "qwen3" };
    g.load_graph(LoadRequest {
        path: &path,
        source: src.clone(),
        resolved: g.resolve(src.as_ref()).unwrap(),
        transforms: Default::default(),
        device,
        caps,
        options: &o,
    })
    .unwrap()
}

/// The kernel ids of `m`'s tilings of `{t: One}` and `{t: Many}`.
fn kernels(m: &konyok_exec::model::GraphModel) -> BTreeSet<&'static str> {
    let mut ids = BTreeSet::new();
    for t in [TBucket::One, TBucket::Many] {
        let cx = konyok_ir::SelectCx {
            g: &m.g,
            class: CallClass {
                t,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            numerics: konyok_ir::kernel::Numerics::Exact,
            backend: konyok_ir::kernel::Backend::Burn,
            caps: None,
        };
        let mut p = m.plans.lock().unwrap();
        ids.extend(
            p.get_or_build(&m.g, &cx)
                .unwrap()
                .iter()
                .map(|s| s.kernel.id()),
        );
    }
    ids
}

#[test]
fn config_is_a_layer_under_the_per_load_map() {
    konyok_config::install(
        konyok_config::EngineConfig::from_layers(&konyok_config::Layers {
            env: konyok_config::env_layer(),
            cli: vec![
                format!("fusion.disable={CFG_OFF},q8_multi"),
                "kernels.force=gdn=cfg_gdn,short_conv=cfg_sc".into(),
            ],
            ..Default::default()
        })
        .unwrap(),
    )
    .unwrap();

    let m = load(&[]);
    let ks = kernels(&m);
    assert!(
        !ks.contains(CFG_OFF),
        "config fusion.disable ignored: {ks:?}"
    );
    assert!(ks.contains(LOAD_OFF), "{ks:?}");
    let kf = m.ld.lock().unwrap().kernel_force.clone();
    assert_eq!(kf.get("gdn").map(String::as_str), Some("cfg_gdn"), "{kf:?}");
    assert_eq!(
        kf.get("short_conv").map(String::as_str),
        Some("cfg_sc"),
        "{kf:?}"
    );
    assert_eq!(
        kf.get("fusion.disable").map(String::as_str),
        Some(CFG_OFF),
        "{kf:?}"
    );

    let m = load(&[("fusion.disable", LOAD_OFF), ("short_conv", "load_sc")]);
    let ks = kernels(&m);
    assert!(!ks.contains(CFG_OFF) && !ks.contains(LOAD_OFF), "{ks:?}");
    let kf = m.ld.lock().unwrap().kernel_force.clone();
    assert_eq!(kf.get("gdn").map(String::as_str), Some("cfg_gdn"), "{kf:?}");
    assert_eq!(
        kf.get("short_conv").map(String::as_str),
        Some("load_sc"),
        "{kf:?}"
    );
    let union = format!("{LOAD_OFF},{CFG_OFF}");
    assert_eq!(kf.get("fusion.disable"), Some(&union), "{kf:?}");
}
