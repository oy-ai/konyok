// SPDX-License-Identifier: Apache-2.0

//! M1-26: `compat::to_resolved_arch` (`unit_*`), and the model files M1-36..41 (`model_<id>`):
//! `models/<id>.mdf.yaml` resolved through MDF + compat equals the frozen TOML spec of
//! `tests/data/arch/<id>.toml` on a synthetic header (`model_laya`: Y07, konyok-m2b).
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, GgmlType};
use konyok_loader::arch::{ArchSpec, ModelFamily, ResolvedArch};
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::compat::to_resolved_arch;
use konyok_mdf::resolved::{BoundWeight, HParams, Resolved, Sources, Spec, Val};
use konyok_mdf::schema::{Adapter, Family};
use std::collections::{BTreeMap, BTreeSet};

fn bw(site: &str, layer: Option<u32>, declared: &str) -> BoundWeight {
    BoundWeight {
        node: 0,
        slot: "w".into(),
        site: site.into(),
        layer,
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
        hparams: HParams(
            [
                ("n_layer", int(2)),
                ("eps", Val::Float(1e-6)),
                ("neg", int(-1)),
                ("sec", list(&[1, 2])),
                ("s", Val::Str("x".into())),
                ("b", Val::Bool(true)),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
        ),
        kinds: strs(&["attention", "gdn"]),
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
fn unit_hparams_and_family() {
    let a = to_resolved_arch(&res(vec![])).unwrap();
    assert_eq!(a.id, "toy");
    assert_eq!(a.family, ModelFamily::CausalLm);
    assert_eq!(a.hparams["n_layer"], MetaValue::UInt(2));
    assert_eq!(a.hparams["eps"], MetaValue::Float(1e-6));
    assert_eq!(a.hparams["neg"], MetaValue::Int(-1));
    assert_eq!(
        a.hparams["sec"],
        MetaValue::Array(vec![MetaValue::UInt(1), MetaValue::UInt(2)])
    );
    assert_eq!(a.hparams["s"], MetaValue::Str("x".into()));
    assert_eq!(a.hparams["b"], MetaValue::Bool(true));
    let mut r = res(vec![]);
    r.family = Family::Encoder;
    assert_eq!(to_resolved_arch(&r).unwrap().family, ModelFamily::Encoder);
    r.family = Family::Vision;
    fails_with(to_resolved_arch(&r), ErrorKind::Unsupported, "vision");
}

#[test]
fn unit_layers_follow_kinds_even_without_weights() {
    let a = to_resolved_arch(&res(vec![])).unwrap();
    assert_eq!(a.layers.len(), 2);
    assert_eq!((a.layers[1].index, a.layers[1].kind.as_str()), (1, "gdn"));
    assert!(a.layers[1].tensors.is_empty());
}

#[test]
fn unit_sites_become_logical_names() {
    let mut out = bw("output", None, "output.weight");
    out.optional = true;
    out.fallback = Some("token_embd.weight".into());
    out.file = Some("token_embd.weight".into());
    let a = to_resolved_arch(&res(vec![
        bw("tok_embd", None, "token_embd.weight"),
        out,
        bw("layers.0.wq", Some(0), "blk.0.attn_q.weight"),
        bw("layers.1.dt_bias", Some(1), "blk.1.ssm_dt.bias"),
    ]))
    .unwrap();
    assert_eq!(a.tensors["tok_embd"].name, "token_embd.weight");
    let o = &a.tensors["output"];
    assert_eq!(
        (o.name.as_str(), o.optional, o.fallback.as_deref()),
        ("output.weight", true, Some("token_embd.weight"))
    );
    assert_eq!(a.layers[0].tensors["wq"].name, "blk.0.attn_q.weight");
    assert_eq!(a.layers[1].tensors["dt_bias"].name, "blk.1.ssm_dt.bias");
}

#[test]
fn unit_duplicate_logical_names() {
    let same = vec![
        bw("tok_embd", None, "token_embd.weight"),
        bw("tok_embd", None, "token_embd.weight"),
    ];
    assert_eq!(to_resolved_arch(&res(same)).unwrap().tensors.len(), 1);
    let clash = vec![
        bw("layers.0.wq", Some(0), "a"),
        bw("layers.0.wq", Some(0), "b"),
    ];
    fails_with(to_resolved_arch(&res(clash)), ErrorKind::Format, "wq");
}

#[test]
fn unit_adapters_the_old_loader_cannot_apply() {
    let mut t = bw("layers.0.wq", Some(0), "blk.0.attn_q.weight");
    t.via = vec![Adapter::Transform("prism_hadamard".into())];
    assert!(to_resolved_arch(&res(vec![t])).is_ok());
    let mut s = bw("layers.0.wq", Some(0), "blk.0.attn_qkv.weight");
    s.via = vec![Adapter::Transpose(true)];
    fails_with(
        to_resolved_arch(&res(vec![s])),
        ErrorKind::Unsupported,
        "wq",
    );
}

#[test]
fn unit_a_layer_weight_outside_the_layer_range() {
    fails_with(
        to_resolved_arch(&res(vec![bw("layers.5.wq", Some(5), "x")])),
        ErrorKind::Format,
        "",
    );
}

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fl(v: f32) -> MetaValue {
    MetaValue::Float(f64::from(v))
}

/// Compare old (TOML) and new (MDF + compat). `may_omit`: optional TOML logical names that are
/// alternatives of others in the fixture, so the MDF may legitimately not bind them.
fn same(old: &ResolvedArch, new: &ResolvedArch, may_omit: &[&str]) {
    assert_eq!(old.id, new.id);
    assert_eq!(old.family, new.family);
    for (k, v) in &old.hparams {
        let n = new
            .hparams
            .get(k)
            .unwrap_or_else(|| panic!("hparam {k} missing"));
        let eq = v.loose_eq(n)
            || matches!((v, n), (MetaValue::Float(a), MetaValue::Float(b)) if (a - b).abs() <= 1e-12 * a.abs().max(1.0));
        assert!(eq, "hparam {k}: toml {v:?} vs mdf {n:?}");
    }
    let cmp = |what: &str,
               o: &BTreeMap<String, konyok_loader::arch::ResolvedTensor>,
               n: &BTreeMap<String, konyok_loader::arch::ResolvedTensor>| {
        for (k, t) in o {
            match n.get(k) {
                Some(x) => assert_eq!((&x.name, &x.fallback), (&t.name, &t.fallback), "{what} {k}"),
                None => assert!(
                    t.optional && may_omit.contains(&k.as_str()),
                    "{what}: {k} ({}) missing in the MDF",
                    t.name
                ),
            }
        }
        for k in n.keys() {
            assert!(o.contains_key(k), "{what}: {k} is not in the TOML spec");
        }
    };
    cmp("global", &old.tensors, &new.tensors);
    assert_eq!(old.layers.len(), new.layers.len());
    for (a, b) in old.layers.iter().zip(&new.layers) {
        assert_eq!((a.index, &a.kind), (b.index, &b.kind));
        cmp(&format!("layer {}", a.index), &a.tensors, &b.tensors);
    }
}

fn model(id: &str, m: Metadata, may_omit: &[&str]) {
    let toml = std::fs::read_to_string(
        root().join(format!("crates/konyok-mdf/tests/data/arch/{id}.toml")),
    )
    .unwrap();
    let old = ArchSpec::from_toml(&toml).unwrap().resolve(&m).unwrap();
    let mut names = BTreeSet::new();
    for (_, t) in old.all_tensors() {
        if !(t.fallback.is_some() && t.optional) {
            names.insert(t.name.clone());
        }
    }
    let ts: Vec<(String, Vec<u64>)> = names
        .iter()
        .map(|n| {
            (
                n.clone(),
                if n == "token_embd.weight" {
                    vec![32, 8]
                } else {
                    vec![8, 8]
                },
            )
        })
        .collect();
    let refs: Vec<(&str, &[u64], GgmlType)> = ts
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice(), GgmlType::F32))
        .collect();
    let ti = tindex(&refs);
    let path = root().join(format!("models/{id}.mdf.yaml"));
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let doc = konyok_mdf::yaml::parse(&yaml, &LIM).unwrap();
    let r = konyok_mdf::resolve::resolve(doc, &Sources::main(m, ti), &[], &LIM).unwrap();
    let new = to_resolved_arch(&r).unwrap();
    same(&old, &new, may_omit);
}

fn common_meta(a: &str, layers: u64) -> Vec<(String, MetaValue)> {
    vec![
        ("general.architecture".into(), s(a)),
        (format!("{a}.block_count"), u(layers)),
        (format!("{a}.context_length"), u(64)),
        (format!("{a}.embedding_length"), u(8)),
        (format!("{a}.feed_forward_length"), u(16)),
        (format!("{a}.attention.head_count"), u(2)),
        (format!("{a}.attention.head_count_kv"), u(1)),
        (format!("{a}.attention.layer_norm_rms_epsilon"), fl(1e-6)),
    ]
}
fn with(mut base: Vec<(String, MetaValue)>, a: &str, more: &[(&str, MetaValue)]) -> Metadata {
    base.extend(more.iter().map(|(k, v)| (format!("{a}.{k}"), v.clone())));
    Metadata(base.into_iter().collect())
}

#[test]
fn model_toyllama() {
    let m = with(
        common_meta("toyllama", 2),
        "toyllama",
        &[("rope.freq_base", fl(10000.0))],
    );
    model("toyllama", m, &[]);
}

#[test]
fn model_qwen3() {
    let m = with(
        common_meta("qwen3", 2),
        "qwen3",
        &[
            ("attention.key_length", u(4)),
            ("attention.value_length", u(4)),
            ("rope.freq_base", fl(1e6)),
        ],
    );
    model("qwen3", m, &[]);
}

fn qwen35_meta(a: &str) -> Vec<(&'static str, MetaValue)> {
    let _ = a;
    vec![
        ("attention.key_length", u(4)),
        ("attention.value_length", u(4)),
        ("rope.freq_base", fl(1e7)),
        ("rope.dimension_count", u(4)),
        ("rope.dimension_sections", arr(vec![u(1), u(1), u(0), u(0)])),
        ("ssm.conv_kernel", u(4)),
        ("ssm.state_size", u(4)),
        ("ssm.group_count", u(1)),
        ("ssm.time_step_rank", u(2)),
        ("ssm.inner_size", u(8)),
    ]
}

#[test]
fn model_qwen35() {
    let m = with(common_meta("qwen35", 4), "qwen35", &qwen35_meta("qwen35"));
    model("qwen35", m, &[]);
}

#[test]
fn model_qwen35moe() {
    let mut more = qwen35_meta("qwen35moe");
    more.extend([
        ("expert_count", u(4)),
        ("expert_used_count", u(2)),
        ("expert_feed_forward_length", u(8)),
        ("expert_shared_feed_forward_length", u(8)),
    ]);
    let mut base = common_meta("qwen35moe", 4);
    base.retain(|(k, _)| !k.ends_with("feed_forward_length"));
    model("qwen35moe", with(base, "qwen35moe", &more), &[]);
}

#[test]
fn model_laya() {
    let e = |k: &str, v: MetaValue| (format!("hf.encoder.config.{k}"), v);
    let a = |k: &str, v: MetaValue| (format!("hf.rl_agent_config.{k}"), v);
    let m = Metadata(
        [
            e("model_type", s("modernbert")),
            e("num_hidden_layers", u(3)),
            e("hidden_size", u(8)),
            e("num_attention_heads", u(2)),
            e("intermediate_size", u(16)),
            e("vocab_size", u(32)),
            e("norm_eps", fl(1e-5)),
            e("global_attn_every_n_layers", u(3)),
            e("local_attention", u(16)),
            e("rope_parameters.full_attention.rope_theta", fl(160_000.0)),
            e("rope_parameters.sliding_attention.rope_theta", fl(10_000.0)),
            e("pad_token_id", u(0)),
            a("head_layers", u(2)),
            a("temperature", fl(1.0)),
            a("max_len", u(64)),
            a("head_max_len", u(8)),
        ]
        .into_iter()
        .collect(),
    );
    model("laya", m, &[]);
}
