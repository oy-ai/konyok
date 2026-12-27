// SPDX-License-Identifier: Apache-2.0

//! Shared helpers of the M5 5a tests (5T0; H tasks never edit tests): an in-memory
//! [`konyok_mdf::layout::Tensors`], fused and requantised tensors, toy sources of widths 8 and 12,
//! a two-layer deepseek-like toy whose layers carry a second name, hand-built hosts, temp dirs.
//! Each test file declares `mod common; mod m5;`.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::common::*;
use konyok_core::{Error, GgmlType, Result, SharedBytes};
use konyok_mdf::layout::{Data, Laid, Tensors};
use konyok_mdf::node::Node;
use konyok_mdf::resolved::{
    BoundWeight, FlatNode, HParams, Resolved, Segment, SourceIx, Sources, Spec, TensorTy, Val,
};
use konyok_mdf::schema::{Adapter, Family};
use konyok_quant::QuantFormat;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const IQ4_NL: GgmlType = GgmlType(20);
pub const BOGUS: GgmlType = GgmlType(9999);

pub fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32 * 0.37 - 20.0).collect()
}
pub fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub fn f16s(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
        .collect()
}
pub fn q8(v: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() / 32 * 34];
    for (i, c) in v.chunks(32).enumerate() {
        konyok_quant::formats::Q8_0
            .encode_block(c, &mut out[i * 34..(i + 1) * 34])
            .unwrap();
    }
    out
}
/// `rows` IQ4_NL rows of one block: scale 0.5, a fixed nibble pattern.
pub fn iq4(rows: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for r in 0..rows {
        out.extend(half::f16::from_f32(0.5 + r as f32).to_le_bytes());
        out.extend((0..16u8).map(|j| (j + r as u8) & 15 | ((15 - j) & 15) << 4));
    }
    out
}
/// Decode `rows` x `cols` of type `t` with the format's own decoder.
pub fn decode(t: GgmlType, bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let fmt = konyok_quant::format_for_ggml(t).unwrap();
    let rb = konyok_quant::row_bytes(fmt, cols).unwrap();
    (0..rows)
        .flat_map(|r| konyok_quant::decode_row(fmt, &bytes[r * rb..(r + 1) * rb], cols).unwrap())
        .collect()
}
/// Force-link the IQ4_NL plugin (a dev-dependency).
pub fn link_kquant() {
    let _ = konyok_format_kquant::__konyok_plugin_anchor();
}

/// File tensors by (source, name).
#[derive(Default)]
pub struct Mem(pub BTreeMap<(String, String), (TensorTy, Vec<u8>)>);

impl Mem {
    pub fn with(mut self, src: &str, name: &str, shape: &[u64], t: GgmlType, b: Vec<u8>) -> Self {
        self.0.insert((src.into(), name.into()), (ty(shape, t), b));
        self
    }
    /// The bytes a `Laid` stands for: a view is cut from the file tensor.
    pub fn laid(&self, src: &str, name: &str, x: &Laid) -> Vec<u8> {
        match &x.data {
            Data::Owned(v) => v.clone(),
            Data::View { off, len } => self.0[&(src.to_string(), name.to_string())].1
                [*off as usize..(*off + *len) as usize]
                .to_vec(),
        }
    }
}
impl Tensors for Mem {
    fn ty(&self, src: &str, name: &str) -> Option<TensorTy> {
        self.0.get(&(src.into(), name.into())).map(|t| t.0.clone())
    }
    fn bytes(&self, src: &str, name: &str) -> Result<SharedBytes> {
        match self.0.get(&(src.into(), name.into())) {
            Some(t) => Ok(SharedBytes::from_vec(t.1.clone())),
            None => Err(Error::NotFound(format!("{src}/{name}"))),
        }
    }
}

/// Fused and requantised tensors of source `main`: `qkv` f32 [24, 8] (q 8 rows + k 16 rows),
/// `req` q8_0 [4, 32], `iq` iq4_nl [2, 32], `odd` f32 [2, 40], `bogus` of a type nobody knows,
/// `short` declared f32 [24, 8] with 100 bytes.
pub fn fused_mem() -> Mem {
    Mem::default()
        .with("main", "qkv", &[24, 8], GgmlType::F32, f32s(&ramp(192)))
        .with("main", "req", &[4, 32], GgmlType::Q8_0, q8(&ramp(128)))
        .with("main", "iq", &[2, 32], IQ4_NL, iq4(2))
        .with("main", "odd", &[2, 40], GgmlType::F32, f32s(&ramp(80)))
        .with("main", "bogus", &[2, 4], BOGUS, vec![0; 16])
        .with("main", "short", &[24, 8], GgmlType::F32, vec![0; 100])
}

pub fn adp(v: Value) -> Adapter {
    serde_json::from_value(v).unwrap()
}
pub fn split0(sizes: &[&str], take: u32) -> Adapter {
    adp(json!({"split": {"axis": 0, "sizes": sizes, "take": take}}))
}
pub fn dq(to: &str) -> Adapter {
    adp(json!({ "dequant": to }))
}
/// A bound weight of file tensor `file` (type `t`, shape `shape`) of source `src` through `via`.
pub fn bw(src: &str, file: &str, shape: &[u64], t: GgmlType, via: Vec<Adapter>) -> BoundWeight {
    BoundWeight {
        node: 0,
        slot: "w".into(),
        site: format!("site.{file}"),
        layer: None,
        src: src.into(),
        declared: file.into(),
        file: Some(file.into()),
        ty: Some(ty(shape, t)),
        optional: false,
        fallback: None,
        via,
    }
}
/// A bound weight of the `fused_mem` tensor `file`, taking its type and shape from `m`.
pub fn bm(m: &Mem, file: &str, via: Vec<Adapter>) -> BoundWeight {
    let t = m.ty("main", file).unwrap();
    bw("main", file, &t.shape, t.ggml, via)
}

pub fn vocab(words: &[&str]) -> MetaValue2 {
    arr(words.iter().map(|w| s(w)).collect())
}
type MetaValue2 = konyok_loader::MetaValue;

/// A 2-layer `toy` llama header of width `e` (16 tokens) whose vocabulary is `words`.
pub fn toy_ix(e: u64, words: &[&str]) -> SourceIx {
    let mut ts: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![16, e]),
        ("output_norm.weight".into(), vec![e]),
    ];
    for i in 0..2 {
        ts.push((format!("blk.{i}.ffn_norm.weight"), vec![e]));
        ts.push((format!("blk.{i}.ffn_up.weight"), vec![2 * e, e]));
        ts.push((format!("blk.{i}.ffn_down.weight"), vec![e, 2 * e]));
    }
    SourceIx {
        meta: meta(&[
            ("general.architecture", s("toy")),
            ("toy.block_count", u(2)),
            ("toy.embedding_length", u(e)),
            ("toy.attention.layer_norm_rms_epsilon", f(1e-6_f32 as f64)),
            ("tokenizer.ggml.tokens", vocab(words)),
        ]),
        ti: ix_of(&ts),
    }
}
fn ix_of(ts: &[(String, Vec<u64>)]) -> konyok_mdf::resolved::TensorIndex {
    let v: Vec<(&str, &[u64], GgmlType)> = ts
        .iter()
        .map(|(n, sh)| (n.as_str(), sh.as_slice(), GgmlType::F32))
        .collect();
    tindex(&v)
}

/// A glue file: `a2c.weight` [12, 8] and `c2a.weight` [8, 12], both f16.
pub fn glue_ix() -> SourceIx {
    SourceIx {
        meta: meta(&[]),
        ti: tindex(&[
            ("a2c.weight", &[12, 8], GgmlType::F16),
            ("c2a.weight", &[8, 12], GgmlType::F16),
        ]),
    }
}

pub const WORDS: [&str; 4] = ["<s>", "a", "b", "c"];

/// Sources `a` (width 8), `b` (width 12), both `toy`, one vocabulary, and the glue file `g`.
pub fn srcs3() -> Sources {
    Sources(BTreeMap::from([
        ("a".to_string(), toy_ix(8, &WORDS)),
        ("b".to_string(), toy_ix(12, &WORDS)),
        ("g".to_string(), glue_ix()),
    ]))
}

pub fn toy_doc() -> Node {
    node(toy_json())
}

/// The MDF document of every taken source: the toy llama.
pub fn lookup(_id: &str, _ix: &SourceIx, _mdf: Option<&str>) -> Result<Node> {
    Ok(toy_doc())
}

/// `a` resolved alone.
pub fn toy_r() -> Resolved {
    let ix = toy_ix(8, &WORDS);
    resolve_in(toy_doc(), &ix)
}
pub fn resolve_in(doc: Node, ix: &SourceIx) -> Resolved {
    let srcs = Sources::main(ix.meta.clone(), ix.ti.clone());
    konyok_mdf::resolve::resolve(doc, &srcs, &[], &LIM).unwrap()
}

pub fn ds_json() -> Value {
    let norm = json!({"op": "rms_norm", "id": "attn_norm", "in": "x", "out": "h",
        "w": {"g": "blk.{i}.attn_norm.weight"}, "attrs": {"eps": 1e-6}});
    let attn = json!({"use": "attn", "in": ["h"], "out": ["a"]});
    json!({
        "mdf": 1, "opset": 1, "id": "ds", "rev": 1, "family": "causal_lm",
        "match": {"gguf_architecture": ["ds"]},
        "hparams": {
            "n_layer": {"key": "{a}.block_count", "type": "uint", "max": 64},
            "n_embd": {"key": "{a}.embedding_length", "type": "uint"},
            "n_vocab": {"shape_of": "token_embd.weight", "dim": 0}
        },
        "kinds": {"count": "n_layer", "of": {"periodic": {"period": 2, "phase": 0, "kind": "first", "otherwise": "next"}}},
        "blocks": {"attn": {"in": ["h"], "out": ["y"],
            "state": {"kv": {"kind": "kv", "heads": 2, "dim": 4}},
            "body": [
                {"op": "kv_append", "in": "h", "state": "kv"},
                {"op": "attend", "id": "att", "in": "h", "out": "y", "attrs": {"mask": "causal"}, "state": "kv"}
            ]}},
        "graph": [
            {"op": "embed", "id": "tok_embd", "in": "tokens", "out": "x", "w": {"table": "token_embd.weight"}},
            {"layers": [{"switch": {
                "first": [norm, attn,
                    {"op": "linear", "id": "hc_out", "in": "a", "out": "hc", "w": {"w": "blk.{i}.hc.weight"}, "attrs": {"out": "n_embd"}},
                    {"op": "add", "in": ["x", "a"], "out": "x"}],
                "next": [norm, attn,
                    {"op": "add", "in": ["x", "a"], "out": "x"},
                    {"op": "add", "in": ["x", "hc"], "out": "x"}]
            }}]},
            {"op": "rms_norm", "id": "output_norm", "in": "x", "out": "xn", "w": {"g": "output_norm.weight"}, "attrs": {"eps": 1e-6}},
            {"op": "linear", "id": "output", "in": "xn", "out": "logits",
             "w": {"w": {"name": "output.weight", "optional": true, "fallback": "token_embd.weight"}}, "attrs": {"out": "n_vocab"}}
        ]
    })
}
pub fn ds_ix() -> SourceIx {
    let ts: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![16, 8]),
        ("output_norm.weight".into(), vec![8]),
        ("blk.0.attn_norm.weight".into(), vec![8]),
        ("blk.1.attn_norm.weight".into(), vec![8]),
        ("blk.0.hc.weight".into(), vec![8, 8]),
    ];
    SourceIx {
        meta: meta(&[
            ("general.architecture", s("ds")),
            ("ds.block_count", u(2)),
            ("ds.embedding_length", u(8)),
            ("tokenizer.ggml.tokens", vocab(&WORDS)),
        ]),
        ti: ix_of(&ts),
    }
}
pub fn ds_r() -> Resolved {
    resolve_in(node(ds_json()), &ds_ix())
}

pub fn nd(id: &str, seg: Segment, layer: Option<u32>, ins: &[&str], outs: &[&str]) -> FlatNode {
    FlatNode {
        id: id.into(),
        op: "id".into(),
        segment: seg,
        layer,
        kind: layer.map(|_| "block".to_string()),
        scope: String::new(),
        ins: strs(ins),
        outs: strs(outs),
        in_vals: vec![],
        out_vals: vec![],
        attrs: vec![],
        weights: vec![],
        state: None,
    }
}

/// A resolved graph of the given nodes with `l` layers (`n_layer` = `l`).
pub fn rs(nodes: Vec<FlatNode>, l: usize) -> Resolved {
    Resolved {
        id: "hand".into(),
        family: Family::CausalLm,
        rev: 1,
        hparams: HParams(BTreeMap::from([(
            "n_layer".to_string(),
            Val::Int(l as i64),
        )])),
        kinds: vec!["block".into(); l],
        nodes,
        weights: vec![],
        states: vec![],
        applied: vec![],
        sha256: String::new(),
        spec: Spec::DEFAULT,
        preprocess: None,
        taps: None,
    }
}

/// A host of `l` layers for taps and attachments.
pub fn host(l: usize) -> Resolved {
    rs(vec![], l)
}

/// A pre (`tokens` -> `x`), `l` layers (`x` -> `x`, plus `extra` read by the layers and written
/// by the pre) and a post (`x` -> `logits`).
pub fn chain(l: u32, extra: Option<&str>) -> Resolved {
    let mut pre_out = vec!["x"];
    let mut lay_in = vec!["x"];
    let mut post_in = vec!["x"];
    if let Some(e) = extra {
        pre_out.push(e);
        lay_in.push(e);
        post_in.push(e);
    }
    let mut ns = vec![nd("embed", Segment::Pre, None, &["tokens"], &pre_out)];
    for i in 0..l {
        ns.push(nd("blk", Segment::Layers, Some(i), &lay_in, &["x"]));
    }
    ns.push(nd("out", Segment::Post, None, &post_in, &["logits"]));
    rs(ns, l as usize)
}

/// A compose document over sources `a`, `b`, `g` with the given `compose` list.
pub fn compose_doc(parts: Value) -> Node {
    node(json!({
        "mdf": 1, "opset": 1, "id": "franken", "family": "causal_lm", "tokenizer": "a",
        "sources": {"a": {"path": "a.gguf"}, "b": {"path": "b.gguf"}, "g": {"path": "glue.safetensors"}},
        "compose": parts
    }))
}

pub struct Tmp(pub PathBuf);
impl Tmp {
    pub fn new(tag: &str) -> Tmp {
        let p = std::env::temp_dir().join(format!("m5-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }
    pub fn file(&self, name: &str, text: &str) -> &Self {
        std::fs::write(self.0.join(name), text).unwrap();
        self
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
