// SPDX-License-Identifier: Apache-2.0

//! Shared helpers of the M5 konyok-exec tests (5T1; H tasks never edit tests): GGUF rewriting
//! ([`fuse`], [`requant`]), tiny checkpoints of a chosen width, seeded glue, compose files, and
//! loading a model through the generic path (`MdfSources::open` → `GraphArch`). Test files declare
//! `mod common; mod m5;`.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::common::*;
use konyok_core::{Error, GgmlType, Result};
use konyok_graph::{CausalLm, LoadOptions, LoadRequest, Model, ModelArch};
use konyok_loader::MetaValue;
use konyok_loader::gguf::{GgufFile, GgufType, GgufValue, GgufWriter};
use konyok_loader::source::WeightSource;
use konyok_mdf::Limits;
use konyok_ops::NumericsProfile;
use konyok_quant::QuantFormat;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const LIM: Limits = Limits::DEFAULT;
/// The tiny byte-level vocabulary of konyok-testkit (`common::tiny`).
pub const VOCAB: usize = 277;

/// `refs` that resolves nothing (no `ref` source in these tests).
pub fn no_refs(r: &str) -> Result<PathBuf> {
    Err(Error::NotFound(format!("ref {r:?}: no puller in tests")))
}

/// The error of `r`; panics on `Ok` and on a stub's `not_yet`.
pub fn fails<T>(r: Result<T>) -> Error {
    match r {
        Ok(_) => panic!("expected an error, got Ok"),
        Err(e) => {
            assert!(!e.to_string().contains("not implemented yet"), "stub: {e}");
            e
        }
    }
}

pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

pub fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p
}

fn to_gguf(v: &MetaValue, t: Option<GgufType>) -> GgufValue {
    match (v, t) {
        (MetaValue::Array(a), _) => {
            let items: Vec<GgufValue> = a.iter().map(|x| to_gguf(x, None)).collect();
            let et = match items.first() {
                Some(GgufValue::Str(_)) => GgufType::Str,
                Some(GgufValue::F32(_)) => GgufType::F32,
                Some(GgufValue::Bool(_)) => GgufType::Bool,
                Some(GgufValue::I32(_)) => GgufType::I32,
                _ => GgufType::U32,
            };
            GgufValue::Array(et, items)
        }
        (MetaValue::Bool(b), _) => GgufValue::Bool(*b),
        (MetaValue::Str(s), _) => GgufValue::Str(s.clone()),
        (MetaValue::UInt(u), Some(GgufType::U64)) => GgufValue::U64(*u),
        (MetaValue::UInt(u), _) => u32::try_from(*u).map_or(GgufValue::U64(*u), GgufValue::U32),
        (MetaValue::Int(i), Some(GgufType::I64)) => GgufValue::I64(*i),
        (MetaValue::Int(i), _) => i32::try_from(*i).map_or(GgufValue::I64(*i), GgufValue::I32),
        (MetaValue::Float(f), Some(GgufType::F64)) => GgufValue::F64(*f),
        (MetaValue::Float(f), _) => GgufValue::F32(*f as f32),
    }
}

/// A copy of `src` (metadata with its GGUF types, every tensor) where `edit` may replace the
/// tensor list: `(name, row-major shape, type, bytes)`. Written to a fresh scratch file `name`.
type Ts = Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>;

fn rewrite(
    src: &Path,
    name: &str,
    meta: &dyn Fn(&mut konyok_loader::Metadata),
    edit: &dyn Fn(Ts) -> Ts,
) -> PathBuf {
    let f = GgufFile::open(src).unwrap();
    let mut m = f.metadata().clone();
    meta(&mut m);
    let mut w = GgufWriter::new();
    for (k, v) in &m.0 {
        let t = f.kv_type(k).map(|t| t.ty);
        w.kv(k, to_gguf(v, t));
    }
    let ts: Vec<_> = f
        .tensor_names()
        .into_iter()
        .map(|n| {
            let t = f.tensor(&n).unwrap();
            (
                n,
                t.shape.clone(),
                t.ggml_type.unwrap(),
                t.bytes.as_ref().to_vec(),
            )
        })
        .collect();
    for (n, shape, ty, data) in edit(ts) {
        w.tensor(&n, &shape, ty, data);
    }
    let dir = konyok_testkit::tiny::scratch_dir("m5-gguf");
    let out = dir.join(name);
    w.write(&out).unwrap();
    out
}

/// `gguf` with the tensors `parts` (one type, equal inner dims) replaced by one tensor `into`:
/// their rows in the order of `parts` (the fused layout a converter writes, e.g. Qwen4's
/// `attn_qkv_gate`).
pub fn fuse(gguf: &Path, parts: &[&str], into: &str) -> PathBuf {
    let stem = gguf.file_stem().unwrap().to_string_lossy();
    rewrite(gguf, &format!("{stem}+{into}.gguf"), &|_| {}, &|ts| {
        let mut out = Vec::new();
        let mut fused: Option<(Vec<usize>, GgmlType, Vec<u8>)> = None;
        let mut picked: BTreeMap<&str, (Vec<usize>, GgmlType, Vec<u8>)> = BTreeMap::new();
        for (n, shape, ty, data) in ts {
            match parts.iter().find(|p| **p == n) {
                Some(p) => {
                    picked.insert(p, (shape, ty, data));
                }
                None => out.push((n, shape, ty, data)),
            }
        }
        for p in parts {
            let (shape, ty, data) = picked.remove(p).unwrap_or_else(|| panic!("fuse: no {p}"));
            match &mut fused {
                None => fused = Some((shape, ty, data)),
                Some((fs, ft, fd)) => {
                    assert_eq!((&fs[1..], *ft), (&shape[1..], ty), "fuse: {p} differs");
                    fs[0] += shape[0];
                    fd.extend(data);
                }
            }
        }
        let (shape, ty, data) = fused.unwrap();
        out.push((into.to_string(), shape, ty, data));
        out
    })
}

/// Encode f32 rows as `to` (F32, F16 or Q8_0).
pub fn encode(vals: &[f32], to: GgmlType) -> Vec<u8> {
    match to {
        GgmlType::F32 => vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::F16 => vals
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => {
            let mut out = vec![0u8; vals.len() / 32 * 34];
            for (i, c) in vals.chunks(32).enumerate() {
                konyok_quant::formats::Q8_0
                    .encode_block(c, &mut out[i * 34..(i + 1) * 34])
                    .unwrap();
            }
            out
        }
        t => panic!("encode: {t:?}"),
    }
}

/// Decode a tensor of type `t` and row-major `shape` to f32 with the format's own decoder.
pub fn decode(t: GgmlType, bytes: &[u8], shape: &[usize]) -> Vec<f32> {
    let cols = *shape.last().unwrap();
    let rows: usize = shape[..shape.len() - 1].iter().product();
    let fmt = konyok_quant::format_for_ggml(t).unwrap();
    let rb = konyok_quant::row_bytes(fmt, cols).unwrap();
    (0..rows)
        .flat_map(|r| konyok_quant::decode_row(fmt, &bytes[r * rb..(r + 1) * rb], cols).unwrap())
        .collect()
}

/// `gguf` with tensor `name` decoded and stored as `to` (a requantised file: same values when
/// `to` holds the decoded values exactly, e.g. Q8_0 → F32).
pub fn requant(gguf: &Path, name: &str, to: GgmlType) -> PathBuf {
    let stem = gguf.file_stem().unwrap().to_string_lossy();
    let tag = format!("{stem}+{name}-{}.gguf", to.0);
    rewrite(gguf, &tag, &|_| {}, &|ts| {
        ts.into_iter()
            .map(|(n, shape, ty, data)| {
                if n == name {
                    let v = decode(ty, &data, &shape);
                    (n, shape, to, encode(&v, to))
                } else {
                    (n, shape, ty, data)
                }
            })
            .collect()
    })
}

/// `gguf` with the MDF `yaml` embedded (`konyok_mdf::embed::put`, `rev`).
pub fn embedded(gguf: &Path, yaml: &str, rev: u32) -> PathBuf {
    let stem = gguf.file_stem().unwrap().to_string_lossy();
    rewrite(
        gguf,
        &format!("{stem}+mdf{rev}.gguf"),
        &|m| konyok_mdf::embed::put(m, yaml, rev).unwrap(),
        &|ts| ts,
    )
}

/// The tiny checkpoint of `arch` (as `common::tiny`, f32) with residual width `e` and without
/// Prism metadata (only `general.*` and `<arch>.*` dims are kept).
pub fn tiny_e(arch: &str, e: u64) -> PathBuf {
    use konyok_loader::MetaValue as M;
    link();
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let yaml = konyok_mdf::MdfRegistry::require(arch).unwrap().def().yaml;
    let mut dims: Vec<(String, M)> = konyok_mdf::tiny::tiny_dims(arch)
        .unwrap()
        .into_iter()
        .filter(|(k, _)| k.starts_with("general.") || k.starts_with(&format!("{arch}.")))
        .map(|(k, v)| {
            if k == format!("{arch}.embedding_length") {
                (k, M::UInt(e))
            } else {
                (k, v)
            }
        })
        .collect();
    let (toks, types) = konyok_testkit::tiny::qwen35::vocab();
    let strs = |v: Vec<String>| M::Array(v.into_iter().map(M::Str).collect());
    let merges = konyok_testkit::tiny::qwen35::MERGES
        .iter()
        .map(|(a, b)| format!("{a} {b}"));
    dims.extend([
        ("tokenizer.ggml.model".to_string(), M::Str("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), M::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".to_string(), strs(toks)),
        (
            "tokenizer.ggml.token_type".to_string(),
            M::Array(types.into_iter().map(|t| M::Int(i64::from(t))).collect()),
        ),
        ("tokenizer.ggml.merges".to_string(), strs(merges.collect())),
        ("tokenizer.ggml.eos_token_id".to_string(), M::UInt(0)),
    ]);
    let dims: Vec<(&str, M)> = dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes = konyok_mdf::tiny::tiny_gguf(yaml, &dims, &|_| GgmlType::F32, 11).unwrap();
    let dir = konyok_testkit::tiny::scratch_dir(&format!("m5-{arch}-{e}"));
    let path = dir.join(format!("{arch}-e{e}.gguf"));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Seeded glue (5E10's layout): `a2c.weight` [c, a] and `c2a.weight` [a, c], f32, written as
/// safetensors at `out`.
pub fn glue(out: &Path, a: usize, c: usize, seed: u64) {
    use konyok_loader::safetensors::{StTensor, write_image};
    let t = |rows: usize, cols: usize, s: u64| StTensor {
        dtype: "F32".into(),
        shape: vec![rows, cols],
        data: encode(&seeded(rows * cols, s, 0.2), GgmlType::F32),
    };
    let ts = BTreeMap::from([
        ("a2c.weight".to_string(), t(c, a, seed)),
        ("c2a.weight".to_string(), t(a, c, seed + 1)),
    ]);
    std::fs::write(out, write_image(&ts, &BTreeMap::new()).unwrap()).unwrap();
}

/// A user compose file `name` in `dir`: `sources` as `(id, locator flow map)`, the tokenizer
/// owner, and the `compose` items (YAML flow).
pub fn compose_file(
    dir: &Path,
    name: &str,
    sources: &[(&str, &str)],
    tokenizer: &str,
    parts: &[String],
) -> PathBuf {
    let mut t = format!(
        "mdf: 1\nopset: 1\nid: {}\nfamily: causal_lm\ntokenizer: {tokenizer}\nsources:\n",
        name.trim_end_matches(".mdf.yaml")
    );
    for (id, loc) in sources {
        t.push_str(&format!("  {id}: {loc}\n"));
    }
    t.push_str("compose:\n");
    for p in parts {
        t.push_str(&format!("  - {p}\n"));
    }
    write(dir, name, &t)
}

/// `pre`, `layers [0, k)`, `layers [k, l)`, `post` of source `a`.
pub fn identity_parts(k: u32, l: u32) -> Vec<String> {
    vec![
        "{take: a.pre}".into(),
        format!("{{take: a.layers, range: [0, {k}]}}"),
        format!("{{take: a.layers, range: [{k}, {l}]}}"),
        "{take: a.post}".into(),
    ]
}

/// The identity composition of the checkpoint `gguf` at `k`, next to it.
pub fn identity_file(gguf: &Path, k: u32, l: u32) -> PathBuf {
    let dir = gguf.parent().unwrap();
    let rel = gguf.file_name().unwrap().to_string_lossy();
    compose_file(
        dir,
        &format!("ident{k}.mdf.yaml"),
        &[("a", &format!("{{path: {rel}}}"))],
        "a",
        &identity_parts(k, l),
    )
}

/// `MdfSources::open` of a user MDF file.
pub fn open_mdf(file: &Path) -> Arc<dyn WeightSource> {
    Arc::new(konyok_exec::sources::MdfSources::open(file, &no_refs, &LIM).unwrap())
}

pub fn opts(numerics: NumericsProfile) -> LoadOptions {
    LoadOptions {
        n_ctx: 256,
        numerics,
        ..LoadOptions::default()
    }
}

/// A model through `GraphArch { id: arch }` on `src` (5E07: `resolve` and `load` go through
/// `open::resolve`; a composed model takes its transforms from `MdfSources::transforms`, so the
/// request carries none).
pub fn load_src(arch: &'static str, src: Arc<dyn WeightSource>, o: &LoadOptions) -> Box<dyn Model> {
    let (device, caps) = dev();
    let g = konyok_exec::arch::GraphArch { id: arch };
    let req = LoadRequest {
        path: src.path(),
        source: src.clone(),
        resolved: g.resolve(src.as_ref()).unwrap(),
        transforms: BTreeMap::new(),
        device,
        caps,
        options: o,
    };
    g.load(req).unwrap()
}

/// The composed model of the user MDF `file` (sources opened by `MdfSources::open`).
pub fn load_composed(arch: &'static str, file: &Path, numerics: NumericsProfile) -> Box<dyn Model> {
    load_src(arch, open_mdf(file), &opts(numerics))
}

/// The built-in `arch` resolved on `gguf` with the patches `sets` (each `path=<yaml flow value>`,
/// as `--mdf-set`).
pub fn resolve_with(
    arch: &str,
    gguf: &Path,
    sets: &[&str],
) -> (Arc<dyn WeightSource>, konyok_mdf::Resolved) {
    link();
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(gguf).unwrap());
    let doc = konyok_mdf::yaml::parse(
        konyok_mdf::MdfRegistry::require(arch).unwrap().def().yaml,
        &LIM,
    )
    .unwrap();
    let srcs = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(src.as_ref()).unwrap(),
    );
    let over: Vec<_> = sets
        .iter()
        .map(|x| konyok_mdf::patch::parse_set(x, &LIM).unwrap())
        .collect();
    let r = konyok_mdf::resolve::resolve(doc, &srcs, &over, &LIM).unwrap();
    (src, r)
}

/// `GraphModel::load` of `r` on `src` (it reads `r`, not `req.resolved`, so no `GraphArch` and no
/// `compat` conversion is involved: the law tests exercise `Loader::raw` alone).
pub fn load_r(
    src: Arc<dyn WeightSource>,
    r: konyok_mdf::Resolved,
    numerics: NumericsProfile,
) -> Box<dyn Model> {
    let (device, caps) = dev();
    let o = opts(numerics);
    let req = LoadRequest {
        path: src.path(),
        source: src.clone(),
        resolved: konyok_loader::ResolvedArch {
            id: r.id.clone(),
            family: konyok_loader::arch::ModelFamily::CausalLm,
            hparams: BTreeMap::new(),
            tensors: BTreeMap::new(),
            layers: Vec::new(),
        },
        transforms: konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
        device,
        caps,
        options: &o,
    };
    Box::new(konyok_exec::GraphModel::load(req, r).unwrap())
}

/// Prefill (every row's logits), then `n` greedy decode steps: the logits of each step.
pub fn steps(lm: &dyn CausalLm, n_prompt: usize, n: usize) -> Vec<Vec<f32>> {
    let mut c = new_cache(lm);
    let ids = prompt(n_prompt, VOCAB);
    let mut out = forward(lm, &[(&ids, true)], &mut [&mut c]);
    for _ in 0..n {
        let last = out.last().unwrap();
        let next = argmax(&last[last.len() - VOCAB..]);
        out.extend(forward(lm, &[(&[next], false)], &mut [&mut c]));
    }
    out
}

/// Every step bit-equal.
pub fn same_steps(what: &str, a: &[Vec<f32>], b: &[Vec<f32>]) {
    assert_eq!(a.len(), b.len(), "{what}: steps");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(bits(x), bits(y), "{what}: step {i}");
    }
}

/// The number of layers of a resolved built-in on `gguf`.
pub fn n_layers(arch: &str, gguf: &Path) -> u32 {
    resolved(arch, gguf).1.kinds.len() as u32
}
