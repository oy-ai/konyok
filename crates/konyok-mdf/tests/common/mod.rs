// SPDX-License-Identifier: Apache-2.0

//! Shared helpers of the konyok-mdf tests (contract C3; H tasks never edit tests).
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{Error, ErrorKind, GgmlType, Result, SharedBytes};
use konyok_loader::gguf::{GgufFile, GgufValue, GgufWriter};
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::Limits;
use konyok_mdf::node::Node;
use konyok_mdf::resolved::{TensorIndex, TensorInfo, TensorTy, Val};
use konyok_mdf::schema::Mdf;
use std::fmt::Debug;
use std::path::Path;

pub const LIM: Limits = Limits::DEFAULT;

/// The error of `r`; panics on `Ok` and on a stub's `not_yet` (so a hostile case never passes
/// against an unimplemented stub).
pub fn fails<T: Debug>(r: Result<T>) -> Error {
    match r {
        Ok(v) => panic!("expected an error, got Ok({v:?})"),
        Err(e) => {
            assert!(!e.to_string().contains("not implemented yet"), "stub: {e}");
            e
        }
    }
}

/// [`fails`] + the error kind + a substring of the message.
pub fn fails_with<T: Debug>(r: Result<T>, kind: ErrorKind, needle: &str) -> Error {
    let e = fails(r);
    assert_eq!(e.kind(), kind, "{e}");
    assert!(e.to_string().contains(needle), "{e:?} lacks {needle:?}");
    e
}

/// A [`Node`] from JSON (maps keep order: serde_json has `preserve_order`).
pub fn node(v: serde_json::Value) -> Node {
    serde_json::from_value(v).unwrap()
}

/// Typed MDF straight from JSON (serde only, no `from_node` checks): unit tests of later stages
/// do not depend on the parser tasks.
pub fn mdf(v: serde_json::Value) -> Mdf {
    serde_json::from_value(v).unwrap()
}

pub fn meta(pairs: &[(&str, MetaValue)]) -> Metadata {
    Metadata(
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    )
}

pub fn u(v: u64) -> MetaValue {
    MetaValue::UInt(v)
}
pub fn f(v: f64) -> MetaValue {
    MetaValue::Float(v)
}
pub fn s(v: &str) -> MetaValue {
    MetaValue::Str(v.into())
}
pub fn arr(v: Vec<MetaValue>) -> MetaValue {
    MetaValue::Array(v)
}

pub fn int(v: i64) -> Val {
    Val::Int(v)
}
pub fn list(v: &[i64]) -> Val {
    Val::List(v.iter().map(|x| Val::Int(*x)).collect())
}

/// Stored bytes of a tensor of `n` elements (F32, F16, Q8_0; others 0).
pub fn nbytes(ty: GgmlType, n: u64) -> u64 {
    match ty {
        GgmlType::F32 => 4 * n,
        GgmlType::F16 | GgmlType::BF16 => 2 * n,
        GgmlType::Q8_0 => n / 32 * 34,
        _ => 0,
    }
}

pub fn ty(shape: &[u64], ggml: GgmlType) -> TensorTy {
    TensorTy {
        shape: shape.to_vec(),
        ggml,
    }
}

/// A tensor index from (name, row-major shape, type).
pub fn tindex(ts: &[(&str, &[u64], GgmlType)]) -> TensorIndex {
    TensorIndex(
        ts.iter()
            .map(|(n, sh, t)| {
                let el: u64 = sh.iter().product();
                (
                    n.to_string(),
                    TensorInfo {
                        ty: ty(sh, *t),
                        bytes: nbytes(*t, el),
                    },
                )
            })
            .collect(),
    )
}

/// An in-memory GGUF (zero-filled tensors) opened as a `WeightSource`.
pub fn gguf(kv: &[(&str, GgufValue)], ts: &[(&str, &[usize], GgmlType)]) -> GgufFile {
    let bytes = gguf_bytes(kv, ts);
    GgufFile::from_bytes(Path::new("mem.gguf"), SharedBytes::from_vec(bytes)).unwrap()
}

pub fn gguf_bytes(kv: &[(&str, GgufValue)], ts: &[(&str, &[usize], GgmlType)]) -> Vec<u8> {
    let mut w = GgufWriter::new();
    for (k, v) in kv {
        w.kv(k, v.clone());
    }
    for (n, sh, t) in ts {
        let el: usize = sh.iter().product();
        let b = nbytes(*t, el as u64) as usize;
        w.tensor(n, sh, *t, vec![0u8; b]);
    }
    w.to_bytes().unwrap()
}

/// A toy llama MDF as JSON (2 weights per block, tied output): used by several tests.
pub fn toy_json() -> serde_json::Value {
    serde_json::json!({
        "mdf": 1, "opset": 1, "id": "toy", "rev": 2, "family": "causal_lm",
        "match": {"gguf_architecture": ["toy"]},
        "hparams": {
            "n_layer": {"key": "{a}.block_count", "type": "uint", "max": 64},
            "n_embd": {"key": "{a}.embedding_length", "type": "uint"},
            "rms_eps": {"key": "{a}.attention.layer_norm_rms_epsilon", "type": "float", "min": 1.0e-12, "max": 1},
            "n_vocab": {"shape_of": "token_embd.weight", "dim": 0}
        },
        "derive": {"two_e": "2*n_embd"},
        "require": ["n_embd % 2 == 0"],
        "kinds": {"count": "n_layer", "of": {"uniform": "block"}},
        "blocks": {
            "mlp": {"in": ["h"], "out": ["y"], "body": [
                {"op": "linear", "id": "ffn_up", "in": "h", "out": "u", "w": {"w": "blk.{i}.ffn_up.weight"}, "attrs": {"out": "two_e"}},
                {"op": "act", "in": "u", "out": "a", "attrs": {"fn": "silu"}},
                {"op": "linear", "id": "ffn_down", "in": "a", "out": "y", "w": {"w": "blk.{i}.ffn_down.weight"}, "attrs": {"out": "n_embd"}}
            ]}
        },
        "graph": [
            {"op": "embed", "id": "tok_embd", "in": "tokens", "out": "x", "w": {"table": "token_embd.weight"}},
            {"layers": [
                {"op": "rms_norm", "id": "ffn_norm", "in": "x", "out": "h", "w": {"g": "blk.{i}.ffn_norm.weight"}, "attrs": {"eps": "rms_eps"}},
                {"use": "mlp", "in": ["h"], "out": ["m"]},
                {"op": "add", "in": ["x", "m"], "out": "x"}
            ]},
            {"op": "rms_norm", "id": "output_norm", "in": "x", "out": "xn", "w": {"g": "output_norm.weight"}, "attrs": {"eps": "rms_eps"}},
            {"op": "linear", "id": "output", "in": "xn", "out": "logits",
             "w": {"w": {"name": "output.weight", "optional": true, "fallback": "token_embd.weight"}}, "attrs": {"out": "n_vocab"}}
        ]
    })
}

/// The YAML text of the same toy MDF.
pub const TOY_YAML: &str = r#"# toy llama
mdf: 1
opset: 1
id: toy
rev: 2
family: causal_lm
match: {gguf_architecture: [toy]}
hparams:
  n_layer: {key: "{a}.block_count", type: uint, max: 64}
  n_embd: {key: "{a}.embedding_length", type: uint}
  rms_eps: {key: "{a}.attention.layer_norm_rms_epsilon", type: float, min: 1.0e-12, max: 1}
  n_vocab: {shape_of: token_embd.weight, dim: 0}
derive: {two_e: "2*n_embd"}
require: ["n_embd % 2 == 0"]
kinds: {count: n_layer, of: {uniform: block}}
blocks:
  mlp: {in: [h], out: [y], body: [
    {op: linear, id: ffn_up, in: h, out: u, w: {w: "blk.{i}.ffn_up.weight"}, attrs: {out: two_e}},
    {op: act, in: u, out: a, attrs: {fn: silu}},
    {op: linear, id: ffn_down, in: a, out: y, w: {w: "blk.{i}.ffn_down.weight"}, attrs: {out: n_embd}} ]}
graph:
  - {op: embed, id: tok_embd, in: tokens, out: x, w: {table: token_embd.weight}}
  - layers:
      - {op: rms_norm, id: ffn_norm, in: x, out: h, w: {g: "blk.{i}.ffn_norm.weight"}, attrs: {eps: rms_eps}}
      - {use: mlp, in: [h], out: [m]}
      - {op: add, in: [x, m], out: x}
  - {op: rms_norm, id: output_norm, in: x, out: xn, w: {g: output_norm.weight}, attrs: {eps: rms_eps}}
  - {op: linear, id: output, in: xn, out: logits, w: {w: {name: output.weight, optional: true, fallback: token_embd.weight}}, attrs: {out: n_vocab}}
"#;

/// GGUF header of a 2-layer toy (E = 8, V = 16), tied output (no `output.weight`).
pub fn toy_kv() -> Vec<(&'static str, GgufValue)> {
    vec![
        ("general.architecture", GgufValue::Str("toy".into())),
        ("toy.block_count", GgufValue::U32(2)),
        ("toy.embedding_length", GgufValue::U32(8)),
        ("toy.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-6)),
    ]
}

pub fn toy_tensors() -> Vec<(String, Vec<usize>, GgmlType)> {
    let mut v = vec![
        ("token_embd.weight".to_string(), vec![16, 8], GgmlType::F32),
        ("output_norm.weight".to_string(), vec![8], GgmlType::F32),
    ];
    for i in 0..2 {
        v.push((format!("blk.{i}.ffn_norm.weight"), vec![8], GgmlType::F32));
        v.push((format!("blk.{i}.ffn_up.weight"), vec![16, 8], GgmlType::F32));
        v.push((
            format!("blk.{i}.ffn_down.weight"),
            vec![8, 16],
            GgmlType::F32,
        ));
    }
    v
}

/// The toy header as a tensor index + metadata.
pub fn toy_header() -> (Metadata, TensorIndex) {
    let m = meta(&[
        ("general.architecture", s("toy")),
        ("toy.block_count", u(2)),
        ("toy.embedding_length", u(8)),
        ("toy.attention.layer_norm_rms_epsilon", f(1e-6_f32 as f64)),
    ]);
    let ts = toy_tensors();
    let refs: Vec<(&str, Vec<u64>, GgmlType)> = ts
        .iter()
        .map(|(n, sh, t)| (n.as_str(), sh.iter().map(|&d| d as u64).collect(), *t))
        .collect();
    let refs2: Vec<(&str, &[u64], GgmlType)> = refs
        .iter()
        .map(|(n, sh, t)| (*n, sh.as_slice(), *t))
        .collect();
    (m, tindex(&refs2))
}

/// The toy GGUF as a `WeightSource`.
pub fn toy_gguf() -> GgufFile {
    let ts = toy_tensors();
    let refs: Vec<(&str, &[usize], GgmlType)> = ts
        .iter()
        .map(|(n, sh, t)| (n.as_str(), sh.as_slice(), *t))
        .collect();
    gguf(&toy_kv(), &refs)
}

/// Expansion harness: run `expand::graph` on `v` with `hp` and `kinds` (arch `toy`).
pub fn expand_graph(
    v: serde_json::Value,
    hp: &[(&str, Val)],
    kinds: &[&str],
    lim: Limits,
) -> Result<(
    Vec<konyok_mdf::resolved::FlatNode>,
    Vec<konyok_mdf::resolved::StateDecl>,
)> {
    let m = mdf(v);
    let hp =
        konyok_mdf::resolved::HParams(hp.iter().map(|(k, x)| (k.to_string(), x.clone())).collect());
    let (_, ti) = toy_header();
    let mut cx = konyok_mdf::resolved::Cx::new(
        &m,
        &hp,
        &ti,
        lim,
        "toy",
        kinds.iter().map(|k| k.to_string()).collect(),
    );
    konyok_mdf::expand::graph(&mut cx)?;
    Ok((cx.nodes, cx.states))
}

/// A graph-only MDF around `graph` (and `blocks`).
pub fn g(graph: serde_json::Value, blocks: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"mdf": 1, "opset": 1, "id": "t", "family": "causal_lm", "blocks": blocks, "graph": graph})
}

/// (id, ins, outs) of each node.
pub fn shape(nodes: &[konyok_mdf::resolved::FlatNode]) -> Vec<(String, Vec<String>, Vec<String>)> {
    nodes
        .iter()
        .map(|n| (n.id.clone(), n.ins.clone(), n.outs.clone()))
        .collect()
}

pub fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}
