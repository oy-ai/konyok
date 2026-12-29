// SPDX-License-Identifier: Apache-2.0

//! The `dense = "q8_0"` load option of `extra["mdf"]`: every large matrix of a load becomes
//! Q8_0 while loading, so a file stored as floats loads with the scores and the memory estimate
//! of the same matrices stored as Q8_0; without the option nothing changes, and any other value
//! is refused.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;

use common::*;
use konyok_core::GgmlType;
use konyok_graph::{EstimateRequest, LoadOptions, ModelArch};
use konyok_loader::source::WeightSource;
use konyok_mdf::resolved::TensorTy;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

/// The load options with the `dense = "q8_0"` option.
fn dense_options() -> LoadOptions {
    LoadOptions {
        n_ctx: 256,
        extra: serde_json::json!({"mdf": {"dense": "q8_0"}}),
        ..LoadOptions::default()
    }
}

/// The plain load options (no `extra["mdf"]`).
fn plain_options() -> LoadOptions {
    LoadOptions {
        n_ctx: 256,
        ..LoadOptions::default()
    }
}

/// The file tensors of the tiny toyllama that the `dense` option converts: slot `w` or `bank`,
/// stored as F32, two or more dimensions, innermost dimension a multiple of 32, and not the
/// token table (slot `table`, read on the host from the mapped file).
fn converted(path: &Path) -> Vec<(String, TensorTy)> {
    let (_, resolved) = resolved("toyllama", path);
    let mut table: BTreeSet<String> = BTreeSet::new();
    for weight in &resolved.weights {
        if weight.slot == "table"
            && let Some(file) = &weight.file
        {
            table.insert(file.clone());
        }
    }
    let mut out = Vec::new();
    for weight in &resolved.weights {
        let Some(ty) = &weight.ty else { continue };
        let dense = (weight.slot == "w" || weight.slot == "bank")
            && ty.ggml == GgmlType::F32
            && ty.shape.len() >= 2
            && ty.shape.last().is_some_and(|&dim| dim % 32 == 0);
        if !dense {
            continue;
        }
        if let Some(file) = &weight.file
            && !table.contains(file)
            && !out.iter().any(|(name, _)| name == file)
        {
            out.push((file.clone(), ty.clone()));
        }
    }
    out
}

/// The small toyllama as F32 with the option gives exactly the scores of the same file with the
/// converted matrices stored as Q8_0.
#[test]
fn equals_a_file_stored_as_q8() {
    let plain = tiny("toyllama", false);
    let mut stored = plain.clone();
    for (name, _) in converted(&plain) {
        let next = m5::requant(&stored, &name, GgmlType::Q8_0);
        let short = next.with_file_name("s.gguf");
        std::fs::copy(&next, &short).unwrap();
        stored = short;
    }
    let with_option = load_graph("toyllama", &plain, &dense_options());
    let as_file = load_graph("toyllama", &stored, &plain_options());
    m5::same_steps(
        "dense q8_0",
        &m5::steps(with_option.as_causal_lm().unwrap(), 9, 4),
        &m5::steps(as_file.as_causal_lm().unwrap(), 9, 4),
    );
}

/// The memory estimate with the option is smaller by exactly the difference of the stored sizes
/// of the converted matrices.
#[test]
fn memory_estimate_shrinks() {
    let path = tiny("toyllama", false);
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    let arch = konyok_exec::arch::GraphArch { id: "toyllama" };
    let resolved = konyok_graph::resolve_builtin_mdf("toyllama", source.as_ref()).unwrap();
    let plain_options = plain_options();
    let dense = dense_options();
    let before = arch
        .estimate_bytes(&EstimateRequest {
            path: &path,
            source: source.as_ref(),
            resolved: &resolved,
            options: &plain_options,
        })
        .unwrap();
    let after = arch
        .estimate_bytes(&EstimateRequest {
            path: &path,
            source: source.as_ref(),
            resolved: &resolved,
            options: &dense,
        })
        .unwrap();
    let mut difference = 0u64;
    for (_, ty) in converted(&path) {
        let q8 = TensorTy {
            shape: ty.shape.clone(),
            ggml: GgmlType::Q8_0,
        };
        difference += konyok_mdf::layout::stored_bytes(&ty).unwrap()
            - konyok_mdf::layout::stored_bytes(&q8).unwrap();
    }
    assert!(after.0 < before.0, "{} vs {}", after.0, before.0);
    assert_eq!(before.0 - after.0, difference);
}

/// Without the option nothing changes: the estimate counts every file tensor as stored.
#[test]
fn off_by_default() {
    let path = tiny("toyllama", false);
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    let arch = konyok_exec::arch::GraphArch { id: "toyllama" };
    let resolved = konyok_graph::resolve_builtin_mdf("toyllama", source.as_ref()).unwrap();
    let options = plain_options();
    let estimate = arch
        .estimate_bytes(&EstimateRequest {
            path: &path,
            source: source.as_ref(),
            resolved: &resolved,
            options: &options,
        })
        .unwrap();
    let (opened, _) = konyok_exec::open::resolve(
        source.clone(),
        &konyok_exec::open::Dirs::default(),
        &[],
        &m5::no_refs,
        &m5::LIM,
    )
    .unwrap();
    let mut want = opened.copy_bytes;
    let mut seen = BTreeSet::new();
    for weight in &opened.r.weights {
        if let Some(file) = &weight.file
            && seen.insert(file.clone())
        {
            want += source.tensor(file).unwrap().bytes.len() as u64;
        }
    }
    assert_eq!(estimate.0, want);
}

/// Any value of `dense` other than `q8_0` is refused, in the load and in the estimate.
#[test]
fn other_values_are_refused() {
    let path = tiny("toyllama", false);
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    let arch = konyok_exec::arch::GraphArch { id: "toyllama" };
    let resolved = konyok_graph::resolve_builtin_mdf("toyllama", source.as_ref()).unwrap();
    let options = LoadOptions {
        n_ctx: 256,
        extra: serde_json::json!({"mdf": {"dense": "f16"}}),
        ..LoadOptions::default()
    };
    let refusal = arch
        .estimate_bytes(&EstimateRequest {
            path: &path,
            source: source.as_ref(),
            resolved: &resolved,
            options: &options,
        })
        .unwrap_err();
    assert!(refusal.to_string().contains("dense"), "{refusal}");
    let (device, caps) = dev();
    let request = konyok_graph::LoadRequest {
        path: &path,
        source: source.clone(),
        resolved,
        transforms: konyok_loader::transform::plan_all(source.as_ref()).unwrap(),
        device,
        caps,
        options: &options,
    };
    assert!(arch.load(request).is_err());
}
