// SPDX-License-Identifier: Apache-2.0

//! A model file whose sizes are not the ones the Metal kernels have in their code is refused when
//! its plan is loaded; one with those sizes gives the same bits on every run. The helpers build their
//! files with `unwrap`: a failure is a failed test.
#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

use konyok_core::{Error, GgmlType, Result};
use konyok_exec::plan::opts::Opts;
use konyok_exec::plan::run::PlanModel;
use konyok_graph::DeviceDecode;
use konyok_loader::MetaValue;
use konyok_loader::source::WeightSource;
use konyok_mdf::resolved::{BoundWeight, Resolved, Sources};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The formats of the generated weights: the plans build only on quantised matrices.
fn format(weight: &BoundWeight) -> GgmlType {
    let full = weight.declared.contains("ssm_beta") || weight.declared.contains("ssm_alpha");
    if !full && matches!(weight.slot.as_str(), "w" | "table" | "bank") {
        GgmlType::Q8_0
    } else {
        GgmlType::F32
    }
}

/// A generated tiny model of `arch` with the metadata of `sizes` in place of its own.
fn model(arch: &str, sizes: &[(&str, MetaValue)]) -> (Resolved, Arc<dyn WeightSource>) {
    model_in(arch, sizes, &format)
}

/// [`model`] with each weight in its `format`.
fn model_in(
    arch: &str,
    sizes: &[(&str, MetaValue)],
    format: &dyn Fn(&BoundWeight) -> GgmlType,
) -> (Resolved, Arc<dyn WeightSource>) {
    konyok_core::link_plugins!(konyok_exec, konyok_format_prism, konyok_format_kquant);
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let mut dims = konyok_mdf::tiny::tiny_dims(arch).unwrap();
    for (key, size) in sizes {
        let key = format!("{arch}.{key}");
        dims.retain(|d| d.0 != key);
        dims.push((key, size.clone()));
    }
    let dims: Vec<(&str, MetaValue)> = dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let yaml = konyok_mdf::MdfRegistry::require(arch).unwrap().def().yaml;
    static FILES: AtomicUsize = AtomicUsize::new(0);
    let file = FILES.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("fixed-{}-{file}.gguf", std::process::id()));
    std::fs::write(
        &path,
        konyok_mdf::tiny::tiny_gguf(yaml, &dims, format, 7).unwrap(),
    )
    .unwrap();
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    std::fs::remove_file(&path).unwrap();
    let lim = konyok_mdf::Limits::DEFAULT;
    let srcs = Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(src.as_ref()).unwrap(),
    );
    let doc = konyok_mdf::yaml::parse(yaml, &lim).unwrap();
    let resolved = konyok_mdf::resolve::resolve(doc, &srcs, &[], &lim).unwrap();
    (resolved, src)
}

fn opts() -> Opts {
    Opts {
        n_ctx: 256,
        ubatch: 64,
        slots: 1,
        pool_ctx: 256,
        mtp: false,
        ..Opts::default()
    }
}

/// A Qwen4 file with head size `head` and low rank 32, and the metadata of `more`.
fn sized(head: u64, more: &[(&str, MetaValue)]) -> (Resolved, Arc<dyn WeightSource>) {
    let mut sizes = vec![
        ("attention.key_length", MetaValue::UInt(head)),
        ("attention.value_length", MetaValue::UInt(head)),
        ("hyper_connection.low_rank", MetaValue::UInt(32)),
    ];
    sizes.extend_from_slice(more);
    model("qwen4exp", &sizes)
}

#[track_caller]
fn refused(loaded: Result<PlanModel>, size: &str) {
    let refusal = match loaded {
        Err(Error::Unsupported(why)) => Ok(why),
        Err(other) => Err(other.to_string()),
        Ok(_) => Err("loaded".to_owned()),
    };
    assert!(
        refusal.as_ref().is_ok_and(|why| why.contains(size)),
        "{size}: {refusal:?}"
    );
}

#[test]
fn a_file_with_another_size_is_refused() {
    let load = |(resolved, src)| PlanModel::load(resolved, src, opts());
    refused(load(sized(32, &[])), "head_dim = 32");
    let rank = [("hyper_connection.low_rank", MetaValue::UInt(48))];
    refused(load(sized(256, &rank)), "hc_lr = 48");
    let kernel = [("ple.conv_kernel", MetaValue::UInt(8))];
    refused(load(sized(256, &kernel)), "(ple_conv - 1) * ple_ngram");
    assert!(load(sized(256, &[])).is_ok());
}

/// The metadata with which the Metal kernels take the generated tiny model of each family.
fn families() -> [(&'static str, Vec<(&'static str, MetaValue)>); 3] {
    let size = |key, value| (key, MetaValue::UInt(value));
    [
        (
            "qwen4exp",
            vec![
                size("attention.key_length", 256),
                size("attention.value_length", 256),
                size("hyper_connection.low_rank", 32),
            ],
        ),
        (
            "deepseek41",
            vec![
                size("embedding_length", 5120),
                size("attention.head_count", 32),
                size("attention.indexer.key_length", 128),
            ],
        ),
        (
            "hy_v4",
            vec![
                size("rope.dimension_count", 64),
                size("attention.head_count", 4),
                size("attention.key_length_mla", 96),
                size("attention.indexer.key_length", 64),
            ],
        ),
    ]
}

/// Loads a tiny model of `arch` whose tensors with a name that ends in `tensor` have the format `other`.
fn with_format(
    arch: &str,
    sizes: &[(&str, MetaValue)],
    tensor: &str,
    other: GgmlType,
) -> Result<PlanModel> {
    let (resolved, src) = model_in(arch, sizes, &|weight| {
        if weight.declared.ends_with(tensor) {
            other
        } else {
            format(weight)
        }
    });
    PlanModel::load(resolved, src, opts())
}

/// The kernels read the up weights of experts in the format of the gate weights: one layer in which they
/// differ would give wrong text without an error.
#[test]
fn gate_and_up_weights_of_different_formats_are_refused() {
    for (arch, sizes) in families() {
        let load = |tensor: &str| with_format(arch, &sizes, tensor, GgmlType::F32);
        let one = load("no such tensor").map(|_| ());
        assert!(one.is_ok(), "{arch}: one format: {one:?}");
        for tensor in ["blk.2.ffn_up_exps.weight", "blk.2.ffn_up_shexp.weight"] {
            refused(load(tensor), tensor);
        }
        let gate = "blk.2.ffn_gate_exps.weight";
        refused(load(gate), gate);
    }
}

/// A format without a Metal kernel is refused when the model is loaded, with the name of the tensor.
#[test]
fn a_format_without_a_kernel_is_refused_by_name() {
    for (arch, sizes) in families() {
        let bank = "blk.2.ffn_down_exps.weight";
        for other in [GgmlType::F16, GgmlType::BF16] {
            refused(with_format(arch, &sizes, bank, other), bank);
        }
    }
    let (arch, sizes) = &families()[0];
    let half = |tensor| with_format(arch, sizes, tensor, GgmlType::F16);
    for tensor in [
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "output.weight",
    ] {
        refused(half(tensor), tensor);
    }
    assert!(half("token_embd.weight").is_ok(), "a table is converted");
}

#[test]
fn the_other_families_refuse_too() {
    let load = |(resolved, src)| PlanModel::load(resolved, src, opts());
    refused(load(model("hy_v4", &[])), "n_rot = 16");
    refused(load(model("deepseek41", &[])), "n_embd = 256");
}

#[test]
fn a_file_with_the_right_size_repeats_bit_for_bit() {
    let (resolved, src) = sized(256, &[]);
    let mut plan = PlanModel::open_metal(resolved, src, opts()).unwrap();
    for len in [1u32, 13, 40] {
        let prompt: Vec<u32> = (0..len).map(|i| 3 + i * 7 % 50).collect();
        let mut first: Option<Vec<u32>> = None;
        for _ in 0..4 {
            plan.truncate(0);
            let mut bits = Vec::new();
            for tokens in [prompt.as_slice(), &[5], &[9]] {
                let logits = plan.prefill(tokens, None, true, None, &[]).unwrap();
                assert!(logits.iter().all(|x| x.is_finite()), "{len} tokens");
                bits.extend(logits.iter().map(|x| x.to_bits()));
            }
            assert!(
                *first.get_or_insert_with(|| bits.clone()) == bits,
                "{len} tokens"
            );
        }
    }
}

#[test]
fn a_loaded_model_reports_its_weights_and_the_states_of_every_slot() {
    let state_of = |slots: usize| {
        let (resolved, src) = sized(256, &[]);
        let pooled = Opts {
            slots,
            pool_ctx: slots * 256,
            ..opts()
        };
        let plan = PlanModel::open_metal(resolved, src, pooled).unwrap();
        let held = plan.memory();
        let asked: u64 = plan.state_buffers().iter().map(|part| part.2).sum();
        assert!(held.state >= asked && asked > 0, "{held:?}, asked {asked}");
        assert!(held.mapped > 0 && held.arena > 0, "{held:?}");
        held.state
    };
    assert!(state_of(3) >= 2 * state_of(1));
}
