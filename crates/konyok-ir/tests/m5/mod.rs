// SPDX-License-Identifier: Apache-2.0

//! Shared helpers of the M5 konyok-ir tests (5T1; H tasks never edit tests): a toy llama of any width,
//! its headers, compose documents over sources `a` (width 8), `b` (width 12) and the glue file
//! `g`, and the typed part graphs. Each test file declares `mod m5;`.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{Error, GgmlType, Result};
use konyok_ir::Graph;
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::compose::Composed;
use konyok_mdf::resolved::{SourceIx, Sources, TensorIndex, TensorInfo, TensorTy};
use konyok_mdf::{Limits, Node};
use std::collections::BTreeMap;
use std::fmt::Debug;

pub const LIM: Limits = Limits::DEFAULT;

/// Links the bricks (graphs are typed through `BrickRegistry`) and the built-in MDFs.
pub fn link() {
    std::hint::black_box(konyok_bricks::__konyok_plugin_anchor());
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
}

/// The error of `r`; panics on `Ok` and on a stub's `not_yet` (a hostile case never passes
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

/// A two-layer llama-like toy on real bricks: embed, per layer rms_norm → linear → act → linear
/// → add, then output_norm and output (tied).
pub const TOY: &str = r#"mdf: 1
opset: 1
id: toy
rev: 1
family: causal_lm
match: {gguf_architecture: [toy]}
hparams:
  n_layer: {key: "{a}.block_count", type: uint, max: 64}
  n_embd: {key: "{a}.embedding_length", type: uint}
  n_vocab: {shape_of: token_embd.weight, dim: 0}
derive: {two_e: "2*n_embd"}
kinds: {count: n_layer, of: {uniform: block}}
graph:
  - {op: embed, id: tok_embd, in: tokens, out: x, w: {table: token_embd.weight}, attrs: {vocab: n_vocab, dim: n_embd}}
  - layers:
      - {op: rms_norm, id: ffn_norm, in: x, out: h, w: {g: "blk.{i}.ffn_norm.weight"}, attrs: {eps: 1.0e-6}}
      - {op: linear, id: ffn_up, in: h, out: u, w: {w: "blk.{i}.ffn_up.weight"}, attrs: {out: two_e}}
      - {op: act, in: u, out: a, attrs: {fn: silu}}
      - {op: linear, id: ffn_down, in: a, out: m, w: {w: "blk.{i}.ffn_down.weight"}, attrs: {out: n_embd}}
      - {op: add, in: [x, m], out: x}
  - {op: rms_norm, id: output_norm, in: x, out: xn, w: {g: output_norm.weight}, attrs: {eps: 1.0e-6}}
  - {op: linear, id: output, in: xn, out: logits, w: {w: {name: output.weight, optional: true, fallback: token_embd.weight}}, attrs: {out: n_vocab}}
"#;

pub fn toy_doc() -> Node {
    konyok_mdf::yaml::parse(TOY, &LIM).unwrap()
}

pub fn ti(ts: &[(&str, &[u64], GgmlType)]) -> TensorIndex {
    TensorIndex(
        ts.iter()
            .map(|(n, sh, t)| {
                let el: u64 = sh.iter().product();
                let bytes = if *t == GgmlType::F16 { 2 * el } else { 4 * el };
                (
                    n.to_string(),
                    TensorInfo {
                        ty: TensorTy {
                            shape: sh.to_vec(),
                            ggml: *t,
                        },
                        bytes,
                    },
                )
            })
            .collect(),
    )
}

pub fn words() -> MetaValue {
    MetaValue::Array(
        ["<s>", "a", "b", "c"]
            .iter()
            .map(|w| MetaValue::Str(w.to_string()))
            .collect(),
    )
}

/// The header of a two-layer toy of width `e` (16 tokens).
pub fn toy_ix(e: u64) -> SourceIx {
    let mut ts: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![16, e]),
        ("output_norm.weight".into(), vec![e]),
    ];
    for i in 0..2 {
        ts.push((format!("blk.{i}.ffn_norm.weight"), vec![e]));
        ts.push((format!("blk.{i}.ffn_up.weight"), vec![2 * e, e]));
        ts.push((format!("blk.{i}.ffn_down.weight"), vec![e, 2 * e]));
    }
    let v: Vec<(&str, &[u64], GgmlType)> = ts
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice(), GgmlType::F32))
        .collect();
    SourceIx {
        meta: Metadata(BTreeMap::from([
            ("general.architecture".into(), MetaValue::Str("toy".into())),
            ("toy.block_count".into(), MetaValue::UInt(2)),
            ("toy.embedding_length".into(), MetaValue::UInt(e)),
            ("tokenizer.ggml.tokens".into(), words()),
        ])),
        ti: ti(&v),
    }
}

/// The glue file: `a2c.weight` [12, 8] and `c2a.weight` [8, 12], f16.
pub fn glue_ix() -> SourceIx {
    SourceIx {
        meta: Metadata::default(),
        ti: ti(&[
            ("a2c.weight", &[12, 8], GgmlType::F16),
            ("c2a.weight", &[8, 12], GgmlType::F16),
        ]),
    }
}

/// Sources `a` (width 8), `b` (width 12) and the glue `g`.
pub fn srcs3() -> Sources {
    Sources(BTreeMap::from([
        ("a".to_string(), toy_ix(8)),
        ("b".to_string(), toy_ix(12)),
        ("g".to_string(), glue_ix()),
    ]))
}

/// A compose document over `a`, `b`, `g` with the given `compose` list (YAML flow items).
pub fn compose_doc(parts: &[&str]) -> Node {
    let text = format!(
        "mdf: 1\nopset: 1\nid: franken\nfamily: causal_lm\ntokenizer: a\nsources: {{a: {{path: a.gguf}}, b: {{path: b.gguf}}, g: {{path: glue.safetensors}}}}\ncompose:\n{}",
        parts
            .iter()
            .map(|p| format!("  - {p}\n"))
            .collect::<String>()
    );
    konyok_mdf::yaml::parse(&text, &LIM).unwrap()
}

/// Every taken source is the toy.
pub fn lookup(_id: &str, _ix: &SourceIx, _mdf: Option<&str>) -> Result<Node> {
    Ok(toy_doc())
}

/// `parts` composed over [`srcs3`].
pub fn composed(parts: &[&str]) -> Composed {
    link();
    konyok_mdf::compose::resolve(compose_doc(parts), &srcs3(), &lookup, &[], &LIM).unwrap()
}

/// The typed graph of each part (`konyok_ir::build::types` of `c.parts[src]`).
pub fn graphs(c: &Composed) -> BTreeMap<String, Graph> {
    link();
    c.parts
        .iter()
        .map(|(k, r)| (k.clone(), konyok_ir::build::types(r).unwrap()))
        .collect()
}

/// Example (c) in small: a(8) → linear + rms → b(12) → linear → a(8).
pub const EXAMPLE_C: [&str; 7] = [
    "{take: a.pre}",
    "{take: a.layers, range: [0, 1]}",
    "{adapt: linear, w: {name: a2c.weight, src: g}, to: b.n_embd, norm: rms}",
    "{take: b.layers, range: [0, 1]}",
    "{adapt: linear, w: {name: c2a.weight, src: g}, to: a.n_embd}",
    "{take: a.layers, range: [1, 2]}",
    "{take: a.post}",
];
