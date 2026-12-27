// SPDX-License-Identifier: Apache-2.0

//! LA1 (konyok-m2b DB3): Laya resolves through its compiled-in MDF (`models/laya.mdf.yaml`), and
//! that equals the TOML spec on konyok-testkit's tiny snapshot (both checkpoints).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_graph::ModelArch;
use konyok_loader::arch::ResolvedArch;
use konyok_loader::source::{MetaValue, WeightSource};
use konyok_model_laya::Laya;

/// `a` and `b` agree; an optional tensor absent from `src` may be left out by `b`.
fn same(a: &ResolvedArch, b: &ResolvedArch, src: &dyn WeightSource) {
    assert_eq!((&a.id, a.family), (&b.id, b.family));
    for (k, v) in &a.hparams {
        let w = b.hparams.get(k).unwrap_or_else(|| panic!("hparam {k}"));
        let eq = v.loose_eq(w)
            || matches!((v, w), (MetaValue::Float(x), MetaValue::Float(y)) if (x - y).abs() <= 1e-12 * x.abs().max(1.0));
        assert!(eq, "hparam {k}: {v:?} vs {w:?}");
    }
    let names = src.tensor_names();
    let cmp =
        |o: &std::collections::BTreeMap<String, konyok_loader::arch::ResolvedTensor>,
         n: &std::collections::BTreeMap<String, konyok_loader::arch::ResolvedTensor>| {
            for (k, t) in o {
                match n.get(k) {
                    Some(x) => assert_eq!(x.name, t.name, "{k}"),
                    None => assert!(t.optional && !names.contains(&t.name), "{k} missing"),
                }
            }
            assert!(n.keys().all(|k| o.contains_key(k)));
        };
    cmp(&a.tensors, &b.tensors);
    assert_eq!(a.layers.len(), b.layers.len());
    for (x, y) in a.layers.iter().zip(&b.layers) {
        assert_eq!((x.index, &x.kind), (y.index, &y.kind));
        cmp(&x.tensors, &y.tensors);
    }
}

#[test]
fn resolve_is_the_mdf_and_equals_the_spec() {
    let dir = konyok_testkit::tiny::scratch_dir("laya-mdf-resolve");
    let root = konyok_testkit::tiny::laya::write(&dir, 7).unwrap();
    for p in [root.clone(), root.join("multilingual")] {
        let src = konyok_loader::open_weights(&p).unwrap();
        let spec = Laya.spec().unwrap().resolve(src.metadata()).unwrap();
        let mdf = konyok_graph::resolve_builtin_mdf("laya", src.as_ref()).unwrap();
        same(&spec, &mdf, src.as_ref());
        let got = Laya.resolve(src.as_ref()).unwrap();
        assert_eq!(got, mdf, "{}", p.display());
    }
}
