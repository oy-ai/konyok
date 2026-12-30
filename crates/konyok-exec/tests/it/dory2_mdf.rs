// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The dory2 MDF: the real sizes bind every tensor, the loop count makes new layer instances, the
//! small file runs on the host, and wrong settings are refused.

use crate::common;
use common::*;

use konyok_core::GgmlType;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::{Sources, TensorIndex, TensorInfo, TensorTy};
use std::collections::BTreeMap;
use std::sync::Arc;

const PATTERN: &str = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";

fn expected_tensors() -> BTreeMap<String, Vec<u64>> {
    const WIDTH: u64 = 3072;
    const FF: u64 = 12288;
    const VOCAB: u64 = 131072;
    const COND: u64 = 256;
    const RANK: u64 = 256;
    const INNER: u64 = 3072;
    const STATE_DIM: u64 = 64;
    const VALUE_HEADS: u64 = 96;
    const KEY_HEADS: u64 = 8;
    const STEPS: u64 = 3;
    const INPUT_LAYERS: usize = 14;
    let value_dim = INNER / VALUE_HEADS;
    let conv_width = STEPS * VALUE_HEADS * value_dim + (STEPS + 1) * KEY_HEADS * STATE_DIM;
    let mut want = BTreeMap::new();
    let mut put = |name: String, shape: Vec<u64>| want.insert(name, shape);
    put("token_embd.weight".into(), vec![VOCAB, WIDTH]);
    put("output.weight".into(), vec![VOCAB, WIDTH]);
    put("output_norm.weight".into(), vec![WIDTH]);
    put("loop_cond_up.weight".into(), vec![COND, 2 * COND]);
    put("loop_cond_up.bias".into(), vec![COND]);
    put("loop_cond_down.weight".into(), vec![COND, COND]);
    put("loop_cond_down.bias".into(), vec![COND]);
    put("loop_entry_norm.weight".into(), vec![WIDTH]);
    for stem in [
        "loop_entry_gamma",
        "loop_entry_beta",
        "loop_input_mix",
        "loop_exit_gate",
    ] {
        put(format!("{stem}.weight"), vec![WIDTH, COND]);
        put(format!("{stem}.bias"), vec![WIDTH]);
    }
    put("state_update.weight".into(), vec![WIDTH, WIDTH]);
    put("state_update.bias".into(), vec![WIDTH]);
    put("state_alpha.weight".into(), vec![WIDTH]);
    let gdp = [
        ("attn_q.weight", vec![KEY_HEADS * STATE_DIM, WIDTH]),
        ("attn_k.weight", vec![STEPS * KEY_HEADS * STATE_DIM, WIDTH]),
        (
            "attn_v.weight",
            vec![STEPS * VALUE_HEADS * value_dim, WIDTH],
        ),
        ("attn_gate.weight", vec![INNER, WIDTH]),
        ("ssm_alpha.weight", vec![VALUE_HEADS, WIDTH]),
        ("ssm_beta.weight", vec![STEPS * VALUE_HEADS, WIDTH]),
        ("ssm_conv1d.weight", vec![conv_width, 4]),
        ("ssm_a", vec![VALUE_HEADS]),
        ("ssm_dt.bias", vec![VALUE_HEADS]),
        ("ssm_norm.weight", vec![INNER]),
        ("ssm_out.weight", vec![WIDTH, INNER]),
    ];
    let attention = [
        ("attn_q.weight", vec![24 * 128, WIDTH]),
        ("attn_k.weight", vec![8 * 128, WIDTH]),
        ("attn_v.weight", vec![8 * 128, WIDTH]),
        ("attn_output.weight", vec![WIDTH, WIDTH]),
    ];
    let mlp = [
        ("ffn_up.weight", vec![FF, WIDTH]),
        ("ffn_down.weight", vec![WIDTH, FF]),
    ];
    for (layer, kind) in PATTERN.char_indices() {
        let base = format!("blk.{layer}");
        put(format!("{base}.attn_norm.weight"), vec![WIDTH]);
        let tensors: &[(&str, Vec<u64>)] = match kind {
            'M' => &gdp,
            '*' => &attention,
            _ => &mlp,
        };
        for (suffix, shape) in tensors {
            put(format!("{base}.{suffix}"), shape.clone());
        }
        if layer >= INPUT_LAYERS {
            for stem in ["loop_gamma", "loop_beta", "loop_gate"] {
                put(format!("{base}.{stem}.weight"), vec![WIDTH, COND]);
                put(format!("{base}.{stem}.bias"), vec![WIDTH]);
            }
            put(
                format!("{base}.loop_adapter_down.weight"),
                vec![RANK, WIDTH],
            );
            put(format!("{base}.loop_adapter_gate.weight"), vec![RANK, COND]);
            put(format!("{base}.loop_adapter_gate.bias"), vec![RANK]);
            put(format!("{base}.loop_adapter_up.weight"), vec![WIDTH, RANK]);
        }
    }
    want
}

fn real_metadata(kv_mode: &str) -> konyok_loader::Metadata {
    use konyok_loader::MetaValue as M;
    let kv = vec![
        ("general.architecture", M::Str("dory2".into())),
        ("dory2.block_count", M::UInt(52)),
        ("dory2.context_length", M::UInt(4096)),
        ("dory2.embedding_length", M::UInt(3072)),
        ("dory2.feed_forward_length", M::UInt(12288)),
        ("dory2.attention.head_count", M::UInt(24)),
        ("dory2.attention.head_count_kv", M::UInt(8)),
        ("dory2.attention.key_length", M::UInt(128)),
        ("dory2.attention.value_length", M::UInt(128)),
        ("dory2.attention.layer_norm_rms_epsilon", M::Float(1.0e-5)),
        ("dory2.input_layer_count", M::UInt(14)),
        ("dory2.recurrent_layer_count", M::UInt(24)),
        ("dory2.output_layer_count", M::UInt(14)),
        ("dory2.num_loops", M::UInt(2)),
        ("dory2.layer_pattern", M::Str(PATTERN.into())),
        ("dory2.loop_conditioning.hidden_size", M::UInt(256)),
        ("dory2.loop_conditioning.max_loops", M::UInt(4)),
        ("dory2.loop_adapter_rank", M::UInt(256)),
        ("dory2.loop_input_mixing", M::Bool(true)),
        ("dory2.ssm.conv_kernel", M::UInt(4)),
        ("dory2.ssm.inner_size", M::UInt(3072)),
        ("dory2.ssm.state_size", M::UInt(64)),
        ("dory2.ssm.time_step_rank", M::UInt(96)),
        ("dory2.ssm.group_count", M::UInt(8)),
        ("dory2.ssm.householder_count", M::UInt(3)),
        ("dory2.recurrent_kv_cache_mode", M::Str(kv_mode.into())),
    ];
    konyok_loader::Metadata(kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn resolve_real(want: &BTreeMap<String, Vec<u64>>, kv_mode: &str) -> konyok_core::Result<Resolved> {
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let limits = konyok_mdf::Limits::DEFAULT;
    let mdf = konyok_mdf::MdfRegistry::require("dory2").unwrap();
    let doc = konyok_mdf::yaml::parse(mdf.def().yaml, &limits).unwrap();
    let mut index = BTreeMap::new();
    for (name, shape) in want {
        let info = TensorInfo {
            ty: TensorTy {
                shape: shape.clone(),
                ggml: GgmlType::F32,
            },
            bytes: 0,
        };
        index.insert(name.clone(), info);
    }
    let srcs = Sources::main(real_metadata(kv_mode), TensorIndex(index));
    konyok_mdf::resolve::resolve(doc, &srcs, &[], &limits)
}

fn loops_patch(loops: u64) -> konyok_mdf::schema::Patch {
    konyok_mdf::patch::parse_set(
        &format!("hparams.n_loops={{value: {loops}}}"),
        &konyok_mdf::Limits::DEFAULT,
    )
    .unwrap()
}

fn tiny_source() -> Arc<dyn konyok_loader::source::WeightSource> {
    Arc::from(konyok_loader::open_weights(&tiny("dory2", false)).unwrap())
}

#[test]
fn the_real_sizes_bind_every_tensor() {
    let want = expected_tensors();
    assert_eq!(want.len(), 774, "the checkpoint holds 774 tensors");
    let resolved = resolve_real(&want, "per_loop").unwrap();
    let mut got = BTreeMap::new();
    for weight in &resolved.weights {
        let file = weight
            .file
            .as_deref()
            .unwrap_or_else(|| panic!("no file: {}", weight.site));
        got.insert(file.to_string(), weight.ty.as_ref().unwrap().shape.clone());
    }
    assert_eq!(got, want, "every tensor binds with its real shape");
}

#[test]
fn loops_make_new_layers() {
    let source = tiny_source();
    let arch = konyok_exec::arch::GraphArch { id: "dory2" };
    let count = |loops: u64| {
        let resolved = arch
            .resolve_mdf_with(source.as_ref(), &[loops_patch(loops)])
            .unwrap();
        1 + resolved
            .nodes
            .iter()
            .filter_map(|node| node.layer)
            .max()
            .unwrap() as usize
    };
    assert_eq!(count(1), 12);
    assert_eq!(count(2), 16);
    assert_eq!(count(4), 24);
}

#[test]
fn the_small_file_runs_on_the_host() {
    let source = tiny_source();
    let arch = konyok_exec::arch::GraphArch { id: "dory2" };
    let ids = prompt(9, 277);
    let mut scores = Vec::new();
    for loops in [1usize, 2, 4] {
        let resolved = arch
            .resolve_mdf_with(source.as_ref(), &[loops_patch(loops as u64)])
            .unwrap();
        let mut graph = konyok_ir::build::types(&resolved).unwrap();
        konyok_ir::build::weights(&mut graph, &resolved).unwrap();
        konyok_ir::build::states(&mut graph).unwrap();
        let run =
            konyok_exec::reference::eval_graph(&graph, &resolved, source.as_ref(), &ids).unwrap();
        assert!(
            run.iter().all(|value| value.is_finite()),
            "{loops} loops: finite scores"
        );
        scores.push(run);
    }
    assert_ne!(scores[0], scores[1]);
    assert_ne!(scores[1], scores[2]);
    assert_ne!(scores[0], scores[2]);
}

#[test]
fn wrong_settings_are_refused() {
    let source = tiny_source();
    let arch = konyok_exec::arch::GraphArch { id: "dory2" };
    let limits = konyok_mdf::Limits::DEFAULT;
    let set = |text: &str| konyok_mdf::patch::parse_set(text, &limits).unwrap();
    let zero = set("hparams.n_loops={value: 0}");
    let five = set("hparams.n_loops={value: 5}");
    assert!(arch.resolve_mdf_with(source.as_ref(), &[zero]).is_err());
    assert!(arch.resolve_mdf_with(source.as_ref(), &[five]).is_err());
    let mut want = expected_tensors();
    assert!(want.remove("blk.0.ssm_a").is_some());
    assert!(
        resolve_real(&want, "per_loop").is_err(),
        "a missing tensor is refused"
    );
    assert!(
        resolve_real(&expected_tensors(), "last_loop").is_err(),
        "last_loop is refused"
    );
}
