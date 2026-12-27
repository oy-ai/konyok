// SPDX-License-Identifier: Apache-2.0

//! M1-42: `ModelArch::resolve` (MDF + compat for the architectures with a compiled-in MDF) gives
//! the plugins exactly what the TOML spec gave them, so the loaded models are bit-identical.
//!
//! Every architecture with a tiny checkpoint is checked; `KONYOK_MDF_RESOLVE_GGUFS` (`:`-separated
//! paths) adds real checkpoints (header-only: nothing is loaded).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_graph::{ArchRegistry, ModelArch};
use konyok_loader::arch::{ResolvedArch, ResolvedTensor};
use konyok_loader::open_weights;
use konyok_loader::source::{MetaValue, WeightSource};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn tiny_checkpoint(arch: &str) -> Option<PathBuf> {
    let dir = konyok_testkit::tiny::scratch_dir(&format!("mdf-resolve-{arch}"));
    match arch {
        "qwen35" => Some(konyok_testkit::tiny::qwen35::write(&dir, 3).expect("tiny qwen35")),
        "toyllama" => Some(
            konyok_testkit::tiny::toyllama::write(&dir, &Default::default(), 7)
                .expect("tiny toyllama"),
        ),
        "gemma4" => Some(konyok_testkit::tiny::gemma4::write(&dir, 7).expect("tiny gemma4")),
        "dory" => Some(
            konyok_testkit::tiny::dory::write(
                &dir,
                &Default::default(),
                7,
                konyok_testkit::tiny::dory::Weights::F32,
            )
            .expect("tiny dory"),
        ),
        _ => ArchRegistry::require(arch)
            .ok()?
            .tiny_checkpoint(&dir)
            .map(|r| r.unwrap_or_else(|e| panic!("{arch}: tiny checkpoint: {e}"))),
    }
}

/// Same value and same variant, except that an integer may change between `UInt` and `Int`
/// (the plugins read integers through `as_u64` / `as_i64`); floats bit-equal.
fn same_value(a: &MetaValue, b: &MetaValue) -> bool {
    match (a, b) {
        (MetaValue::Float(x), MetaValue::Float(y)) => x.to_bits() == y.to_bits(),
        (MetaValue::UInt(x), MetaValue::Int(y)) | (MetaValue::Int(y), MetaValue::UInt(x)) => {
            i64::try_from(*x).is_ok_and(|x| x == *y)
        }
        (MetaValue::Array(x), MetaValue::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same_value(a, b))
        }
        _ => a == b,
    }
}

/// Every difference between the TOML resolution `old` and `new` that a plugin could observe.
/// `new` may carry extra hparams (MDF derives); nothing else may differ.
fn diff(old: &ResolvedArch, new: &ResolvedArch) -> Vec<String> {
    let mut d = Vec::new();
    if (&old.id, old.family) != (&new.id, new.family) {
        d.push(format!(
            "id/family {:?}/{:?} vs {:?}/{:?}",
            old.id, old.family, new.id, new.family
        ));
    }
    for (k, v) in &old.hparams {
        match new.hparams.get(k) {
            Some(n) if same_value(v, n) => {}
            n => d.push(format!("hparam {k}: toml {v:?} vs mdf {n:?}")),
        }
    }
    tensors("global", &old.tensors, &new.tensors, &mut d);
    if old.layers.len() != new.layers.len() {
        d.push(format!(
            "layers {} vs {}",
            old.layers.len(),
            new.layers.len()
        ));
    }
    for (a, b) in old.layers.iter().zip(&new.layers) {
        if (a.index, &a.kind) != (b.index, &b.kind) {
            d.push(format!(
                "layer {}: kind {:?} vs {:?}",
                a.index, a.kind, b.kind
            ));
        }
        tensors(
            &format!("layer {}", a.index),
            &a.tensors,
            &b.tensors,
            &mut d,
        );
    }
    d
}

fn tensors(
    what: &str,
    old: &BTreeMap<String, ResolvedTensor>,
    new: &BTreeMap<String, ResolvedTensor>,
    d: &mut Vec<String>,
) {
    for (k, t) in old {
        match new.get(k) {
            Some(n) if n == t => {}
            n => d.push(format!("{what} {k}: toml {t:?} vs mdf {n:?}")),
        }
    }
    for k in new.keys().filter(|k| !old.contains_key(*k)) {
        d.push(format!("{what} {k}: only in the mdf"));
    }
}

fn check(arch: &'static dyn ModelArch, src: &dyn WeightSource, what: &str) {
    let old = arch.spec().unwrap().resolve(src.metadata()).unwrap();
    let new = arch
        .resolve(src)
        .unwrap_or_else(|e| panic!("{what}: ModelArch::resolve: {e}"));
    let d = diff(&old, &new);
    assert!(d.is_empty(), "{what}:\n{}", d.join("\n"));
}

#[test]
fn model_arch_resolve_equals_the_toml_spec_on_tiny_checkpoints() {
    let _ = super::linked();
    let mut n = 0;
    for a in ArchRegistry::all() {
        let id = konyok_core::Plugin::id(a);
        let Some(p) = tiny_checkpoint(id) else {
            continue;
        };
        let src = open_weights(&p).unwrap();
        check(a, src.as_ref(), &format!("{id} (tiny)"));
        n += 1;
    }
    assert!(n >= 3, "only {n} tiny checkpoints");
}

#[test]
fn model_arch_resolve_equals_the_toml_spec_on_real_checkpoints() {
    let _ = super::linked();
    let Some(paths) = &konyok_testkit::knobs::test::get().mdf_resolve_ggufs else {
        return;
    };
    for p in paths.split(':').filter(|p| !p.is_empty()) {
        let src = open_weights(std::path::Path::new(p)).unwrap();
        let arch = konyok_graph::detect_arch(src.metadata()).unwrap();
        check(arch, src.as_ref(), p);
        eprintln!("{p}: {} ok", konyok_core::Plugin::id(arch));
    }
}
