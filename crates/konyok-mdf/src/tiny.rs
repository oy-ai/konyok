// SPDX-License-Identifier: Apache-2.0

//! D4 (S). Tiny checkpoints generated from an MDF: tensor names come from resolving the document,
//! shapes from the brick attrs (the same rules as `Brick::infer`), values from a seeded generator.

use crate::resolved::{
    AttrVal, BoundWeight, Resolved, Sources, TensorIndex, TensorInfo, TensorTy, Val,
};
use crate::schema::Adapter;
use crate::{Limits, Node, resolve, yaml};
use konyok_core::{Error, GgmlType, Result};
use konyok_loader::gguf::{GgufType, GgufValue, GgufWriter};
use konyok_loader::{MetaValue, Metadata};
use std::collections::{BTreeMap, BTreeSet};

type Shape = Vec<u64>;

/// A GGUF image of a tiny model of `doc` (MDF YAML) with metadata `dims` (`general.architecture`,
/// `<a>.block_count` and `<a>.embedding_length` are required). Every tensor the graph names is
/// written, optional ones included. `fmt` picks each tensor's type; a tensor feeding several slots
/// (tied weights) must get one type. The vocabulary is `tokenizer.ggml.tokens` long, else 64.
/// The tensors listed in `tiny.omit` are neither probed as present nor written. `tiny.rows.<tensor>`
/// is the row count of a table that a hyper-parameter reads (`shape_of`) and the graph does not size.
pub fn tiny_gguf(
    doc: &str,
    dims: &[(&str, MetaValue)],
    fmt: &dyn Fn(&BoundWeight) -> GgmlType,
    seed: u64,
) -> Result<Vec<u8>> {
    let meta = Metadata(
        dims.iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    );
    let arch = meta.str("general.architecture")?.to_string();
    let e = meta.u64(&format!("{arch}.embedding_length"))?;
    let n_layer = meta.u64(&format!("{arch}.block_count"))?;
    let vocab = match meta.get("tokenizer.ggml.tokens") {
        Some(MetaValue::Array(t)) => t.len() as u64,
        _ => 64,
    };
    let omit: BTreeSet<String> = match meta.get("tiny.omit") {
        Some(MetaValue::Array(a)) => a
            .iter()
            .filter_map(|v| match v {
                MetaValue::Str(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => BTreeSet::new(),
    };
    let lim = Limits::DEFAULT;
    let node = yaml::parse(doc, &lim)?;
    let mut names: BTreeSet<String> = ["token_embd.weight".to_string()].into();
    for t in doc
        .split("has('")
        .skip(1)
        .filter_map(|s| s.split("')").next())
    {
        names.extend((0..n_layer).map(|i| t.replace("{i}", &i.to_string())));
    }
    names.extend(
        meta.0
            .keys()
            .filter_map(|k| k.strip_prefix("tiny.rows."))
            .map(String::from),
    );
    names.retain(|n| !omit.contains(n));
    let r = loop {
        let ti = TensorIndex(
            names
                .iter()
                .map(|n| {
                    let shape = if n == "token_embd.weight" {
                        vec![vocab, e]
                    } else if let Ok(rows) = meta.u64(&format!("tiny.rows.{n}")) {
                        vec![rows, 1]
                    } else {
                        vec![1]
                    };
                    let ty = TensorTy {
                        shape,
                        ggml: GgmlType::F32,
                    };
                    (n.clone(), TensorInfo { ty, bytes: 0 })
                })
                .collect(),
        );
        let src = Sources::main(meta.clone(), ti);
        let before = names.len();
        match resolve::resolve(node.clone(), &src, &[], &lim) {
            Ok(r) => {
                let own = |w: &BoundWeight| w.file.as_deref() == Some(w.declared.as_str());
                names.extend(
                    r.weights
                        .iter()
                        .filter(|w| w.optional && !own(w) && !omit.contains(&w.declared))
                        .map(|w| w.declared.clone()),
                );
                if names.len() == before {
                    break r;
                }
            }
            Err(Error::Format(m)) if m.starts_with("missing tensors: ") => {
                names.extend(m["missing tensors: ".len()..].split(", ").map(String::from));
                if names.len() == before {
                    return Err(Error::Format(m));
                }
            }
            Err(x) => return Err(x),
        }
    };
    let shapes = weight_shapes(&r, vocab, e)?;
    let mut tensors: BTreeMap<String, (Shape, GgmlType)> = BTreeMap::new();
    for w in &r.weights {
        let (Some(file), Some(shape)) = (&w.file, shapes.get(&(w.node, w.slot.clone()))) else {
            continue;
        };
        if omit.contains(file) {
            continue;
        }
        let want = (shape.clone(), fmt(w));
        match tensors.get(file) {
            Some(have) if *have != want => {
                return Err(Error::Format(format!(
                    "tensor {file:?} is bound with {have:?} and {want:?}"
                )));
            }
            _ => {
                tensors.insert(file.clone(), want);
            }
        }
    }
    let mut g = GgufWriter::new();
    for (k, v) in &meta.0 {
        g.kv(k, gguf_value(v)?);
    }
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for (name, (shape, ty)) in &tensors {
        let n: u64 = shape.iter().product();
        let (base, spread) = if shape.len() == 1 {
            (1.0, 0.1)
        } else {
            (0.0, 0.2)
        };
        let base = value_base(name, base);
        let vals: Vec<f32> = (0..n).map(|_| base + rng.uniform() * spread).collect();
        let cols = usize::try_from(shape.last().copied().unwrap_or(1)).unwrap_or(1);
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        g.tensor(name, &dims, *ty, encode(*ty, &vals, cols, name, &mut rng)?);
    }
    g.to_bytes()
}

/// Task TINY-A (H): the centre of the generated values of tensor `name` (`base`: 1.0 for vectors,
/// 0.0 for matrices; `spread` stays as it is). A real GGUF stores `ssm_a` = `-exp(A_log)` < 0;
/// with `+1 ± 0.1` the Gated DeltaNet decay `exp(a · softplus(..))` exceeds 1, so every tiny
/// qwen35 / qwen35moe prefill past about 58 tokens is NaN (plugin, graph and reference alike;
/// first non-finite tap `final_output` of layer 1).
///
/// Recipe (this function only): return `-1.0` when `name.ends_with("ssm_a")`, else `base`; delete
/// the `let _ = (.., Error::not_yet(..))` line. Nothing else changes (no other tensor moves, so
/// every other tiny checkpoint stays byte-identical).
///
fn value_base(name: &str, base: f32) -> f32 {
    if name.ends_with("ssm_a") { -1.0 } else { base }
}

/// Weight shapes and output width of an `hc_mix` node: a `sinkhorn` or `indep` gate over `lanes`
/// lanes of width `width`, or a low-rank mix of `rank` that adds an `inject` weight when `post`
/// is set. `rank` is read only for the low-rank kind.
fn hyper_mix_shapes(
    kind: &str,
    lanes: u64,
    width: u64,
    rank: Result<u64>,
    post: bool,
) -> Result<(Vec<(&'static str, Shape)>, Shape)> {
    let (l, d) = (lanes, width);
    let (m, weights) = match kind {
        "sinkhorn" => {
            let m = (l + 2) * l;
            (
                m,
                vec![("fn", vec![m, d]), ("base", vec![m]), ("scale", vec![3])],
            )
        }
        "indep" => (
            2 * l,
            vec![
                ("fn", vec![2 * l, d]),
                ("base", vec![2 * l]),
                ("scale", vec![2]),
            ],
        ),
        _ => {
            let r = rank?;
            let mut weights = vec![("norm", vec![d]), ("down", vec![r, d]), ("up", vec![d, r])];
            if post {
                weights.push(("inject", vec![l, d]));
            }
            (d + if post { l } else { 0 }, weights)
        }
    };
    Ok((weights, vec![m]))
}

/// The weight shapes of a `gdn`/`gdp` node: the `dt` and `a` gate weights of `v_heads`, and the
/// output `[v_heads, d]` for `gdn` or `[v_heads * v_dim]` for `gdp`. `attr` reads a `u64` attr of
/// the node, refusing with `Error::Format` when it is absent or not an integer.
fn gated_node_shapes(
    attr: &dyn Fn(&str) -> Result<u64>,
    gdp: bool,
) -> Result<(Vec<(&'static str, Shape)>, Shape)> {
    let v = attr("v_heads")?;
    let out = if gdp {
        vec![v * attr("v_dim")?]
    } else {
        vec![v, attr("d")?]
    };
    Ok((vec![("dt", vec![v]), ("a", vec![v])], out))
}

/// The weight shape of every (node, slot), by walking the nodes with the shape of each value
/// (`tokens` is value 0; shapes exclude the row dimension T).
fn weight_shapes(r: &Resolved, vocab: u64, e: u64) -> Result<BTreeMap<(usize, String), Shape>> {
    let mut vals: BTreeMap<u32, Shape> = BTreeMap::new();
    let mut out = BTreeMap::new();
    for (ni, n) in r.nodes.iter().enumerate() {
        let bad = |what: &str| Error::Format(format!("tiny: {} ({}): {what}", n.id, n.op));
        let attr = |k: &str| match n.attrs.iter().find(|(a, _)| a == k) {
            Some((_, AttrVal::Val(Val::Int(v)))) => u64::try_from(*v).map_err(|_| bad(k)),
            _ => Err(bad(&format!("attr {k}"))),
        };
        let opt = |k: &str| match n.attrs.iter().find(|(a, _)| a == k) {
            Some((_, AttrVal::Val(Val::Int(v)))) => u64::try_from(*v).ok(),
            _ => None,
        };
        let word = |k: &str| match n.attrs.iter().find(|(a, _)| a == k) {
            Some((_, AttrVal::Lit(w) | AttrVal::Val(Val::Str(w)))) => Some(w.as_str()),
            _ => None,
        };
        let flag = |k: &str, d: bool| match n.attrs.iter().find(|(a, _)| a == k) {
            Some((_, AttrVal::Val(Val::Bool(b)))) => *b,
            _ => d,
        };
        let input = |i: usize| {
            n.in_vals
                .get(i)
                .and_then(|v| vals.get(v))
                .cloned()
                .unwrap_or_default()
        };
        let first = input(0);
        let last = first.last().copied().unwrap_or(1);
        let cols: u64 = first.iter().product();
        let over = attr("over");
        let merged = n
            .attrs
            .iter()
            .any(|(a, v)| a == "merged" && matches!(v, AttrVal::Val(Val::Bool(true))));
        let (ws, y): (Vec<(&str, Shape)>, Shape) = match n.op.as_str() {
            "embed" => (
                vec![("table", vec![vocab, e])],
                opt("lanes").map_or(vec![e], |l| vec![l, e]),
            ),
            "linear" => {
                let g = opt("groups").filter(|g| *g > 0).unwrap_or(1);
                if !cols.is_multiple_of(g) {
                    return Err(bad("groups do not divide the input"));
                }
                (
                    vec![
                        ("w", vec![attr("out")?, cols / g]),
                        ("b", vec![attr("out")?]),
                    ],
                    vec![attr("out")?],
                )
            }
            "linear_id" => (
                vec![("bank", vec![attr("experts")?, attr("out")?, cols])],
                vec![attr("out")?],
            ),
            "rms_norm" | "l2_norm" | "layer_norm" => {
                let v = vec![over.unwrap_or(last)];
                (vec![("g", v.clone()), ("b", v)], first)
            }
            "scale" | "lerp" => (vec![("s", vec![over.unwrap_or(cols)])], first),
            "rope" if !n.weights.is_empty() => (vec![("freqs", vec![attr("n_rot")? / 2])], first),
            "combine" if !n.weights.is_empty() => (vec![("scale", vec![attr("experts")?])], first),
            "glu" if merged => (vec![], [&first[..first.len() - 1], &[last / 2]].concat()),
            "short_conv" => (vec![("k", vec![last, attr("taps")?])], first),
            "gdn" | "gdp" => gated_node_shapes(&attr, n.op == "gdp")?,
            "view" => {
                let heads = attr("heads")?;
                let stride = match opt("stride") {
                    Some(s) => s,
                    None => cols.checked_div(heads).ok_or_else(|| bad("heads"))?,
                };
                let width = match opt("width") {
                    Some(w) => w,
                    None => stride
                        .checked_sub(opt("off").unwrap_or(0))
                        .ok_or_else(|| bad("off"))?,
                };
                (vec![], vec![heads, width])
            }
            "hc_mix" => hyper_mix_shapes(
                word("kind").unwrap_or("sinkhorn"),
                first.first().copied().unwrap_or(1),
                cols,
                attr("rank"),
                flag("post", true),
            )?,
            "hc_collapse" => (vec![("norm", vec![cols])], vec![last]),
            "kv_compress" => {
                let (dim, i) = (attr("dim")?, opt("idx_dim").unwrap_or(0));
                let ws = vec![
                    ("w", vec![dim, last]),
                    ("gate", vec![dim, last]),
                    ("g", vec![dim]),
                    ("idx_k", vec![i, dim]),
                    ("idx_k_norm", vec![i]),
                ];
                (ws, vec![1])
            }
            "index" => {
                let (hd, d) = (attr("heads")? * attr("dim")?, attr("dim")?);
                let ws = vec![
                    ("q", vec![hd, last]),
                    (
                        "proj",
                        vec![attr("heads")?, input(1).last().copied().unwrap_or(1)],
                    ),
                    ("qn", vec![d]),
                    ("kn", vec![d]),
                ];
                (ws, first)
            }
            "attend" => (
                vec![("sinks", vec![first.first().copied().unwrap_or(1)])],
                first,
            ),
            "route" => (
                vec![("bias", vec![last]), ("bias_media", vec![last])],
                first,
            ),
            "concat" => {
                let w: u64 = n.in_vals.iter().filter_map(|v| vals.get(v)?.last()).sum();
                (
                    vec![],
                    [&first[..first.len().saturating_sub(1)], &[w]].concat(),
                )
            }
            "ngram_rows" => {
                let (d, r) = (
                    attr("dim")?,
                    (attr("n")?.saturating_sub(1)) * attr("heads")?,
                );
                let ws = vec![
                    ("table", vec![attr("rows")?, d]),
                    ("map", vec![opt("vocab").unwrap_or(0)]),
                ];
                (ws, vec![r * d])
            }
            "ngram_gate" => {
                let ws = if word("kind") == Some("conv") {
                    let v = vec![cols];
                    vec![
                        ("nk", v.clone()),
                        ("nq", v.clone()),
                        ("nc", v),
                        ("conv", vec![cols, attr("taps")?]),
                    ]
                } else {
                    vec![("g", first.clone())]
                };
                (ws, first)
            }
            "inject" => (
                ["start", "end", "newline"]
                    .map(|s| (s, input(1).last().map_or(vec![], |l| vec![*l])))
                    .to_vec(),
                input(1),
            ),
            "wave_embed" => (vec![], vec![attr("dim")?]),
            _ if n.weights.is_empty() => (vec![], first),
            _ => return Err(bad("no shape rule")),
        };
        for w in &n.weights {
            let (_, s) = ws
                .iter()
                .find(|(slot, _)| *slot == w.slot)
                .ok_or_else(|| bad(&format!("slot {}", w.slot)))?;
            let mut file = s.clone();
            match w.via.as_slice() {
                [] => {}
                [Adapter::Reshape(_)] => {}
                [Adapter::Concat(p)] if file[0] % (p.len() as u64 + 1) == 0 => {
                    file[0] /= p.len() as u64 + 1;
                }
                _ => return Err(bad("adapters are not supported")),
            }
            out.insert((ni, w.slot.clone()), file);
        }
        for v in &n.out_vals {
            vals.insert(*v, y.clone());
        }
    }
    Ok(out)
}

/// Seeded xorshift64*: stable across platforms.
struct Rng(u64);

impl Rng {
    /// Uniform in `[-1, 1)`.
    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let u = (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
        u * 2.0 - 1.0
    }
}

/// `vals` (rows of `cols`) in `ty`. A format without an encoder gets random blocks with a sane f16
/// scale first: 0.02 (the layout of Q2_0 and Prism's formats), or for the k-quants (no plugin here)
/// a `d` that keeps a value near 0.02: Q5_K `d, dmin` at 0 and 2 of 176 bytes (x = d·sc·q − dmin·m,
/// sc, m < 64, q < 32), Q6_K `d` at 208 of 210 (x = d·sc·q, |sc| <= 128, |q| <= 32).
fn encode(ty: GgmlType, vals: &[f32], cols: usize, name: &str, rng: &mut Rng) -> Result<Vec<u8>> {
    match ty {
        GgmlType::F32 => Ok(vals.iter().flat_map(|v| v.to_le_bytes()).collect()),
        GgmlType::F16 => Ok(vals
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect()),
        GgmlType::BF16 => Ok(vals
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect()),
        _ => {
            let f = konyok_quant::format_for_ggml(ty);
            let (be, bb, d_at, d) = match (ty.0, f) {
                (13, _) => (256, 176, 0, 0.04 / (63.0 * 31.0)),
                (14, _) => (256, 210, 208, 0.02 / (128.0 * 32.0)),
                (_, Ok(f)) => (f.block_elems(), f.block_bytes(), 0, 0.02),
                (_, Err(e)) => return Err(e),
            };
            let f = konyok_quant::format_for_ggml(ty).ok();
            if !cols.is_multiple_of(be) {
                return Err(Error::Format(format!(
                    "tiny: {name}: row of {cols} is not a multiple of {be}"
                )));
            }
            let mut out = vec![0u8; vals.len() / be * bb];
            for (x, o) in vals.chunks(be).zip(out.chunks_mut(bb)) {
                if !f.is_some_and(|f| f.encode_block(x, o).is_ok()) {
                    o.fill_with(|| (rng.uniform() * 128.0) as i8 as u8);
                    o[d_at..d_at + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    if ty.0 == 13 {
                        o[2..4].copy_from_slice(&half::f16::from_f32(0.02 / 63.0).to_le_bytes());
                    }
                }
            }
            Ok(out)
        }
    }
}

fn gguf_value(v: &MetaValue) -> Result<GgufValue> {
    Ok(match v {
        MetaValue::Bool(b) => GgufValue::Bool(*b),
        MetaValue::Int(i) => GgufValue::I64(*i),
        MetaValue::UInt(u) => u32::try_from(*u).map_or(GgufValue::U64(*u), GgufValue::U32),
        MetaValue::Float(f) => GgufValue::F32(*f as f32),
        MetaValue::Str(s) => GgufValue::Str(s.clone()),
        MetaValue::Array(a) => {
            let items = a.iter().map(gguf_value).collect::<Result<Vec<_>>>()?;
            let ty = match items.first() {
                Some(GgufValue::U32(_)) | None => GgufType::U32,
                Some(GgufValue::Str(_)) => GgufType::Str,
                Some(GgufValue::F32(_)) => GgufType::F32,
                Some(GgufValue::Bool(_)) => GgufType::Bool,
                Some(GgufValue::I64(_)) => GgufType::I64,
                _ => {
                    return Err(Error::Unsupported(
                        "tiny: metadata array element type".into(),
                    ));
                }
            };
            GgufValue::Array(ty, items)
        }
    })
}

/// The tiny dims kept as data (`models/tiny/<id>.dims.yaml`, W6-06): a flat YAML map of GGUF
/// metadata keys, `general.architecture` first; whole numbers are unsigned (negative ones signed),
/// decimals floats, lists arrays of scalars.
const DATA: [(&str, &str); 4] = [
    (
        "deepseek41",
        include_str!("../../../models/tiny/deepseek41.dims.yaml"),
    ),
    (
        "qwen4exp",
        include_str!("../../../models/tiny/qwen4exp.dims.yaml"),
    ),
    (
        "hy_v4",
        include_str!("../../../models/tiny/hy_v4.dims.yaml"),
    ),
    (
        "dory2",
        include_str!("../../../models/tiny/dory2.dims.yaml"),
    ),
];

fn dims_file(id: &str, text: &str) -> Result<Vec<(String, MetaValue)>> {
    let bad = |k: &str| {
        Error::Format(format!(
            "tiny dims {id}: {k}: want a scalar or a list of them"
        ))
    };
    let scalar = |k: &str, n: &Node| match n {
        Node::Bool(b) => Ok(MetaValue::Bool(*b)),
        Node::Int(i) => Ok(u64::try_from(*i).map_or(MetaValue::Int(*i), MetaValue::UInt)),
        Node::Float(f) => Ok(MetaValue::Float(*f)),
        Node::Str(s) => Ok(MetaValue::Str(s.clone())),
        _ => Err(bad(k)),
    };
    let Node::Map(kv) = yaml::parse(text, &Limits::DEFAULT)? else {
        return Err(Error::Format(format!("tiny dims {id}: want a map")));
    };
    kv.iter()
        .map(|(k, v)| {
            let v = match v {
                Node::Seq(items) => {
                    MetaValue::Array(items.iter().map(|n| scalar(k, n)).collect::<Result<_>>()?)
                }
                n => scalar(k, n)?,
            };
            Ok((k.clone(), v))
        })
        .collect()
}

/// Metadata of the tiny model of `arch` (`toyllama`, `qwen3`, `qwen35`, `qwen35moe`, `gemma4`,
/// `dory`; the last two for the semantic files, `tiny.omit` included): sizes keep
/// every matmul input a multiple of 64 (Q2_0 and Q8_0 rows). `qwen35` carries Prism Hadamard keys.
pub fn tiny_dims(arch: &str) -> Result<Vec<(String, MetaValue)>> {
    if let Some((_, text)) = DATA.iter().find(|(id, _)| *id == arch) {
        return dims_file(arch, text);
    }
    let (u, fl) = (|v: u64| MetaValue::UInt(v), |v: f64| MetaValue::Float(v));
    let moe = arch == "qwen35moe";
    let hybrid = arch.starts_with("qwen35");
    let (e, ff) = if hybrid { (128, 256) } else { (64, 128) };
    let mut kv: Vec<(&str, MetaValue)> = vec![
        (
            "block_count",
            u(match arch {
                "dory" => 8,
                _ if hybrid => 4,
                _ => 2,
            }),
        ),
        ("context_length", u(256)),
        ("embedding_length", u(e)),
        (
            "attention.head_count",
            u(if hybrid || arch == "gemma4" || arch == "dory" {
                4
            } else {
                2
            }),
        ),
        (
            "attention.head_count_kv",
            u(if hybrid || arch == "dory" { 2 } else { 1 }),
        ),
        ("attention.layer_norm_rms_epsilon", fl(1e-6)),
    ];
    if !moe {
        kv.push(("feed_forward_length", u(ff)));
    }
    match arch {
        "toyllama" => kv.push(("rope.freq_base", fl(1e4))),
        "qwen3" => kv.extend([
            ("attention.key_length", u(32)),
            ("attention.value_length", u(32)),
            ("rope.freq_base", fl(1e6)),
        ]),
        "qwen35" | "qwen35moe" => kv.extend([
            ("attention.key_length", u(32)),
            ("attention.value_length", u(32)),
            ("rope.freq_base", fl(1e7)),
            ("rope.dimension_count", u(16)),
            (
                "rope.dimension_sections",
                MetaValue::Array([3, 3, 2, 0].map(u).to_vec()),
            ),
            ("ssm.conv_kernel", u(4)),
            ("ssm.state_size", u(16)),
            ("ssm.group_count", u(2)),
            ("ssm.time_step_rank", u(4)),
            ("ssm.inner_size", u(64)),
            ("full_attention_interval", u(4)),
        ]),
        "gemma4" => {
            let b = MetaValue::Bool;
            kv.retain(|(k, _)| *k != "attention.head_count_kv");
            kv.extend([
                (
                    "attention.head_count_kv",
                    MetaValue::Array(vec![u(2), u(1)]),
                ),
                (
                    "attention.sliding_window_pattern",
                    MetaValue::Array(vec![b(true), b(false)]),
                ),
                ("attention.sliding_window", u(8)),
                ("attention.key_length", u(32)),
                ("attention.value_length", u(32)),
                ("attention.key_length_swa", u(16)),
                ("attention.value_length_swa", u(16)),
                ("rope.dimension_count", u(32)),
                ("rope.dimension_count_swa", u(16)),
                ("rope.freq_base", fl(1e6)),
                ("rope.freq_base_swa", fl(1e4)),
                ("final_logit_softcapping", fl(30.0)),
                ("expert_count", u(4)),
                ("expert_used_count", u(2)),
                ("expert_feed_forward_length", u(64)),
            ]);
        }
        "dory" => kv.extend([
            ("attention.key_length", u(16)),
            ("attention.value_length", u(16)),
            ("attention.sliding_window", u(4)),
            ("rope.dimension_count", u(16)),
            ("rope.freq_base", fl(1e4)),
            ("rope.freq_base_2", fl(1e6)),
            (
                "rope.profile",
                MetaValue::Array([2, 1, 1, 1, 2, 1, 1, 1].map(u).to_vec()),
            ),
            ("input_layer_count", u(2)),
            ("recurrent_layer_count", u(4)),
            ("output_layer_count", u(2)),
            ("num_loops", u(2)),
            ("layer_pattern", MetaValue::Str("S-*-S-*-".into())),
            ("init_std", fl(1.0)),
            ("alpha_init", fl(0.1)),
            ("gate_init", fl(1.0)),
        ]),
        _ => return Err(Error::Unsupported(format!("tiny dims: {arch}"))),
    }
    if moe {
        kv.extend([
            ("expert_count", u(4)),
            ("expert_used_count", u(2)),
            ("expert_feed_forward_length", u(64)),
            ("expert_shared_feed_forward_length", u(64)),
        ]);
    }
    let mut out = vec![(
        "general.architecture".to_string(),
        MetaValue::Str(arch.into()),
    )];
    out.extend(kv.into_iter().map(|(k, v)| (format!("{arch}.{k}"), v)));
    if arch == "gemma4" {
        let omit = MetaValue::Str("blk.1.attn_v.weight".into());
        out.push(("tiny.omit".into(), MetaValue::Array(vec![omit])));
    }
    if arch == "qwen35" {
        out.extend(prism(e, ff));
    }
    Ok(out)
}

/// Prism Hadamard keys of the dense tiny qwen35 (4 layers, attention at 3), as bonsai writes them:
/// every matmul weight is folded, explicit signs for the widths `e`, 64 (GDN inner) and `ff`.
fn prism(e: u64, ff: u64) -> Vec<(String, MetaValue)> {
    let s = |v: &str| MetaValue::Str(v.into());
    let mut names = vec!["output.weight".to_string()];
    for i in 0..4 {
        let mix: &[&str] = if i == 3 {
            &["attn_q", "attn_k", "attn_v", "attn_output"]
        } else {
            &["attn_qkv", "attn_gate", "ssm_out"]
        };
        names.extend(
            mix.iter()
                .chain(&["ffn_down", "ffn_gate", "ffn_up"])
                .map(|k| format!("blk.{i}.{k}.weight")),
        );
    }
    let widths = [e, 64, ff];
    let mut rng = Rng(0x5157);
    let signs = (0..widths.iter().sum::<u64>())
        .map(|_| MetaValue::Int(if rng.uniform() < 0.0 { -1 } else { 1 }))
        .collect();
    let strs = |v: Vec<String>| MetaValue::Array(v.into_iter().map(MetaValue::Str).collect());
    [
        ("version", MetaValue::UInt(1)),
        ("block_size", MetaValue::UInt(64)),
        ("transform", s("normalized-sylvester-walsh-hadamard")),
        ("axis", s("input-last-dimension")),
        ("sign_mode", s("explicit")),
        ("weight_names", strs(names)),
        (
            "sign_widths",
            MetaValue::Array(widths.map(|w| MetaValue::Int(w as i64)).to_vec()),
        ),
        ("sign_values", MetaValue::Array(signs)),
        (
            "inverse_weight_names",
            strs(vec!["token_embd.weight".into()]),
        ),
        ("gdn_v_grouped", MetaValue::Bool(true)),
    ]
    .into_iter()
    .map(|(k, v)| (format!("prism.hadamard.{k}"), v))
    .collect()
}
