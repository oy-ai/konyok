// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). The grammar of  §2.1 as
//! serde types (every map `deny_unknown_fields`), plus the token, expression and path trees.
//!
//! Text → [`crate::node::Node`] ([`crate::yaml::parse`]) → [`Mdf`] ([`from_node`]). Expressions
//! stay text ([`ExprText`]) until expansion parses them with [`crate::expr::parse`].

use crate::node::Node;
use konyok_core::{Error, Result};
use schemars::JsonSchema;
use serde::de::{self, DeserializeOwned, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::marker::PhantomData;

/// The schema major this engine reads (`mdf: 1`, GGUF `konyok.mdf.version`).
pub const MDF_VERSION: u32 = 1;
/// The brick opset this engine implements (`opset: 1`, GGUF `konyok.mdf.opset`).
pub const OPSET: u32 = 1;
/// Brick ids of opset 1 (§2.2 B01–B21). An `op` outside this list is `Unsupported`.
pub const OPSET1: &[&str] = &[
    "embed",
    "linear",
    "linear_id",
    "route",
    "combine",
    "rms_norm",
    "layer_norm",
    "l2_norm",
    "act",
    "glu",
    "gate",
    "add",
    "scale",
    "lerp",
    "softcap",
    "id",
    "view",
    "rope",
    "kv_append",
    "attend",
    "short_conv",
    "gdn",
    "gdp",
    "select_rows",
    "argmax",
    "accept",
    "sample",
    "hadamard",
    "hc_mix",
    "hc_collapse",
    "hc_post",
    "kv_compress",
    "index",
    "ngram_rows",
    "ngram_gate",
    "adapt",
    "markov_head",
    "patch_embed",
    "pixel_merge",
    "inject",
    "port",
    "concat",
    "wave_embed",
];

/// M1-03. `Node` → `serde_json::Value` (maps in order) → [`Mdf`] by serde, then the checks serde
/// cannot express:
/// * `mdf == MDF_VERSION` and `opset == OPSET`, else `Unsupported` naming the field and value;
/// * `id`, source ids, hparam and derive names, block names and block state ids are [`is_id`];
///   an hparam name that is also a derive name is an error;
/// * every [`Source`] (in `sources` and in `attach`) sets exactly one of `path`, `ref`,
///   `sibling`, `shards: true`, `self: true`;
/// * every `op` (graph and blocks, through `layers`, `switch`, `repeat`, `if`) is in [`OPSET1`],
///   else `Unsupported` naming the op;
/// * every `use` names a block of `blocks`;
/// * `family: causal_lm` with an empty `graph` and empty `compose` is an error;
/// * `preprocess` is present if and only if `family: vision`;
/// * at most one `attach` of kind `mtp` and at most one of kind `drafter`.
///
/// The value checks of `spec` and `preprocess` are not here: they run after layering
/// ([`crate::spec::effective`], [`crate::preprocess::check`]).
///
/// Every failure other than the two `Unsupported` cases is `Error::Format`.
pub fn from_node(n: &Node) -> Result<Mdf> {
    if !matches!(n, Node::Map(_)) {
        return Err(Error::Format("an MDF document must be a map".into()));
    }
    for (field, want) in [("mdf", MDF_VERSION), ("opset", OPSET)] {
        if let Some(got) = n.get(field).and_then(Node::as_i64)
            && got != i64::from(want)
        {
            return Err(Error::Unsupported(format!(
                "{field}: {got} (this engine reads {want})"
            )));
        }
    }
    let m: Mdf = decode(n)?;
    let bad = |what: &str, name: &str| Error::Format(format!("{what} {name:?} is not an Id"));
    if !is_id(&m.id) {
        return Err(bad("id", &m.id));
    }
    for (k, _) in m.sources.iter() {
        if !is_id(k) {
            return Err(bad("source id", k));
        }
    }
    for (k, _) in m.hparams.iter() {
        if !is_id(k) {
            return Err(bad("hparam name", k));
        }
        if m.derive.get(k).is_some() {
            return Err(Error::Format(format!(
                "{k:?} is both an hparam and a derive name"
            )));
        }
    }
    for (k, _) in m.derive.iter() {
        if !is_id(k) {
            return Err(bad("derive name", k));
        }
    }
    for (k, b) in m.blocks.iter() {
        if !is_id(k) {
            return Err(bad("block name", k));
        }
        for (s, _) in b.state.iter() {
            if !is_id(s) {
                return Err(bad("state id", s));
            }
        }
    }
    for (k, s) in m.sources.iter() {
        check_source(&format!("sources.{k}"), s)?;
    }
    let (mut mtp, mut drafter) = (0, 0);
    for (k, a) in m.attach.iter() {
        check_source(&format!("attach.{k}.src"), &a.src)?;
        match a.kind {
            AttachKind::Mtp => mtp += 1,
            AttachKind::Drafter => drafter += 1,
            _ => {}
        }
    }
    if mtp > 1 || drafter > 1 {
        return Err(Error::Format(format!(
            "attach: at most one of kind mtp and one of kind drafter (found {mtp} mtp, {drafter} drafter)"
        )));
    }
    check_stmts(&m.graph, &m)?;
    for (_, b) in m.blocks.iter() {
        check_stmts(&b.body, &m)?;
    }
    if m.family == Family::CausalLm && m.graph.is_empty() && m.compose.is_empty() {
        return Err(Error::Format(
            "family causal_lm needs a graph or a compose".into(),
        ));
    }
    match (m.family == Family::Vision, m.preprocess.is_some()) {
        (true, false) => Err(Error::Format("family vision needs preprocess".into())),
        (false, true) => Err(Error::Format(
            "preprocess is only allowed in family vision".into(),
        )),
        _ => Ok(m),
    }
}

fn check_source(at: &str, s: &Source) -> Result<()> {
    let set = [
        s.path.is_some(),
        s.reference.is_some(),
        s.sibling.is_some(),
        s.shards == Some(true),
        s.this == Some(true),
    ]
    .iter()
    .filter(|b| **b)
    .count();
    if set == 1 {
        Ok(())
    } else {
        Err(Error::Format(format!(
            "{at}: exactly one of path, ref, sibling, shards: true, self: true must be set (found {set})"
        )))
    }
}

fn check_stmts(v: &[Stmt], m: &Mdf) -> Result<()> {
    for s in v {
        match s {
            Stmt::Op(o) => {
                if !OPSET1.contains(&o.op.as_str()) {
                    return Err(Error::Unsupported(format!(
                        "op {:?} is not in opset 1",
                        o.op
                    )));
                }
            }
            Stmt::Use(u) => {
                if m.blocks.get(&u.block).is_none() {
                    return Err(Error::Format(format!("use of unknown block {:?}", u.block)));
                }
            }
            Stmt::Layers(b) | Stmt::LayerRange { body: b, .. } => check_stmts(b, m)?,
            Stmt::Switch(sw) => {
                for (_, b) in sw.iter() {
                    check_stmts(b, m)?;
                }
            }
            Stmt::Repeat(r) => check_stmts(&r.body, m)?,
            Stmt::If(i) => {
                check_stmts(&i.then, m)?;
                check_stmts(&i.els, m)?;
            }
        }
    }
    Ok(())
}

/// M1-03. `Node` → `serde_json::Value` → `T` (no extra checks). `Error::Format` with serde's
/// message on failure. Used for quirks and patches, which are decoded before the whole document.
pub fn decode<T: DeserializeOwned>(n: &Node) -> Result<T> {
    let v = serde_json::to_value(n).map_err(|e| Error::Format(e.to_string()))?;
    serde_json::from_value(v).map_err(|e| Error::Format(e.to_string()))
}

/// An `Id`: `[A-Za-z_][A-Za-z0-9_]*`, 1..=64 bytes.
pub fn is_id(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 64
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

/// A map that keeps document order (`derive` is evaluated in order). Keys are unique.
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(inline)]
pub struct OrdMap<T>(
    #[schemars(with = "std::collections::BTreeMap<String, T>")] pub Vec<(String, T)>,
);

impl<T> Default for OrdMap<T> {
    fn default() -> Self {
        OrdMap(Vec::new())
    }
}

impl<T> OrdMap<T> {
    pub fn get(&self, key: &str) -> Option<&T> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &T)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<T: Serialize> Serialize for OrdMap<T> {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = s.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            m.serialize_entry(k, v)?;
        }
        m.end()
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for OrdMap<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for V<T> {
            type Value = OrdMap<T>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<OrdMap<T>, A::Error> {
                let mut v: Vec<(String, T)> = Vec::new();
                while let Some((k, x)) = a.next_entry::<String, T>()? {
                    if v.iter().any(|(y, _)| *y == k) {
                        return Err(de::Error::custom(format!("duplicate key {k:?}")));
                    }
                    v.push((k, x));
                }
                Ok(OrdMap(v))
            }
        }
        d.deserialize_map(V(PhantomData))
    }
}

/// Expression source text (2.1 `Expr`). A YAML int, float or bool is accepted and kept as its
/// text (`4`, `0.5`, `true`), so `count: 4` and `count: L` are both expressions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
#[schemars(extend("type" = ["string", "number", "boolean"]))]
pub struct ExprText(pub String);

impl<'de> Deserialize<'de> for ExprText {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        match Node::deserialize(d)? {
            Node::Str(s) => Ok(ExprText(s)),
            Node::Int(v) => Ok(ExprText(v.to_string())),
            Node::Float(v) => Ok(ExprText(format!("{v:?}"))),
            Node::Bool(v) => Ok(ExprText(v.to_string())),
            other => Err(de::Error::custom(format!(
                "expected an expression, got {other:?}"
            ))),
        }
    }
}

/// `Id | [Id]` → a list.
fn one_or_many<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(s) => vec![s],
        OneOrMany::Many(v) => v,
    })
}

/// A model definition (2.1 `Mdf`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mdf {
    pub mdf: u32,
    pub opset: u32,
    pub id: String,
    #[serde(default)]
    pub rev: Option<u32>,
    pub family: Family,
    #[serde(rename = "match", default)]
    #[schemars(
        with = "serde_json::Value",
        extend(
            "description" = "konyok_loader::arch::ArchMatch",
            "type" = "object",
            "additionalProperties" = false,
            "properties" = {
                "gguf_architecture": {"type": "array", "items": {"type": "string"}},
                "hf_model_type": {"type": "array", "items": {"type": "string"}},
                "metadata_equals": {"type": "object"},
                "requires_keys": {"type": "array", "items": {"type": "string"}}
            }
        )
    )]
    pub matcher: Option<konyok_loader::arch::ArchMatch>,
    #[serde(default)]
    pub sources: OrdMap<Source>,
    #[serde(default)]
    pub tokenizer: Option<String>,
    #[serde(default)]
    pub hparams: OrdMap<HParam>,
    #[serde(default)]
    pub derive: OrdMap<ExprText>,
    #[serde(default)]
    pub require: Vec<ExprText>,
    #[serde(default)]
    pub kinds: Option<Kinds>,
    #[serde(default)]
    pub blocks: OrdMap<Block>,
    #[serde(default)]
    pub graph: Vec<Stmt>,
    #[serde(default)]
    pub compose: Vec<Part>,
    #[serde(default)]
    pub attach: OrdMap<Attach>,
    #[serde(default)]
    pub quirks: Vec<Quirk>,
    /// Speculation policy (every field optional; layered, see [`SpecPatch`]).
    #[serde(default)]
    pub spec: Option<SpecPatch>,
    /// Host image preprocessing; required for and only allowed in `family: vision`.
    #[serde(default)]
    pub preprocess: Option<Preprocess>,
    /// LA-TAPS: the canonical activation tap names this model emits (the names of
    /// `konyok_graph::ActivationTap::tap` calls; llama.cpp callback names, konyok-exec `taps::TAPS` and
    /// the lifts' own taps), any layer. Absent: every tap the executor produces (no filter).
    #[serde(default)]
    pub taps: Option<Vec<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    CausalLm,
    Encoder,
    Drafter,
    Vision,
}

/// Every reserved input name (read-only): [`Family::inputs`] of each family. `tokens` / `image`
/// are SSA value 0; `media` / `media_pos` (S5 fallback, NV2) follow the written values
/// ([`crate::expand::ssa`]).
pub const INPUTS: &[&str] = &["tokens", "image", "media", "media_pos"];

impl Family {
    /// The reserved input, SSA value 0: `image` (a preprocessed image `pix[H,W,3]`) in a vision
    /// graph, else `tokens` (`ids[T]`).
    pub fn input(self) -> &'static str {
        match self {
            Family::Vision => "image",
            _ => "tokens",
        }
    }

    /// Every reserved input a graph of this family may read, [`Family::input`] first: a vision
    /// graph reads `image`; any other also `media` (the attached encoder's rows, `a[M,E]`) and
    /// `media_pos` (their grid positions, `pos[M,4]`), which `inject` takes (S5 fallback, NV2).
    pub fn inputs(self) -> &'static [&'static str] {
        match self {
            Family::Vision => &["image"],
            _ => &["tokens", "media", "media_pos"],
        }
    }

    /// The reserved output: `rows` (the encoder rows `inject` takes) in a vision graph, else
    /// `logits`.
    pub fn output(self) -> &'static str {
        match self {
            Family::Vision => "rows",
            _ => "logits",
        }
    }
}

/// Where tensors come from (2.1 `Source`). Exactly one locator is set ([`from_node`] checks).
#[derive(Debug, Clone, PartialEq, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Source {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(rename = "ref", default)]
    pub reference: Option<String>,
    #[serde(default)]
    pub sibling: Option<String>,
    #[serde(default)]
    pub shards: Option<bool>,
    /// The model's own file (Qwen4's in-file MTP head `blk.{L}.nextn.*`).
    #[serde(rename = "self", default)]
    pub this: Option<bool>,
    #[serde(default)]
    pub mdf: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
}

/// A hyper-parameter (2.1 `HParam`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum HParam {
    /// Read from metadata; `key` may hold `{a}` (= `general.architecture`).
    Key {
        key: String,
        #[serde(rename = "type", default)]
        ty: Option<HType>,
        #[serde(default)]
        #[schemars(with = "Option<serde_json::Value>")]
        default: Option<Node>,
        #[serde(default)]
        min: Option<f64>,
        #[serde(default)]
        max: Option<f64>,
        #[serde(default)]
        len: Option<[u64; 2]>,
        #[serde(default)]
        per_layer: bool,
        /// A set value (`--mdf-set hparams.<id>.value=V` on this form): it wins over the
        /// metadata and `default`; `type` and the bounds still apply.
        #[serde(default)]
        #[schemars(with = "Option<serde_json::Value>")]
        value: Option<Node>,
        /// The source whose metadata holds `key` (default `main`; an attached part: `host`, whose
        /// `general.architecture` is then `{a}`).
        #[serde(default)]
        src: Option<String>,
    },
    /// Dimension `dim` of a tensor's row-major shape. `src` (default `main`) names the source
    /// that holds the tensor (an attached part: `host`); `default` is the value when the tensor
    /// (or the source) is absent, else that is an error.
    ShapeOf {
        shape_of: String,
        dim: u32,
        #[serde(default)]
        src: Option<String>,
        #[serde(default)]
        #[schemars(with = "Option<serde_json::Value>")]
        default: Option<Node>,
    },
    /// A literal.
    Value {
        #[schemars(with = "serde_json::Value")]
        value: Node,
    },
}

/// `uint | int | float | bool | str | [uint] | [int] | [float]` (also `[bool]`, `[str]` parse;
/// [`crate::hparam::read`] rejects them).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum HType {
    Scalar(ScalarTy),
    List([ScalarTy; 1]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScalarTy {
    Uint,
    Int,
    Float,
    Bool,
    Str,
}

/// Per-layer kinds (2.1 `Kinds`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Kinds {
    pub count: ExprText,
    pub of: KindsOf,
}

#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum KindsOf {
    /// Every layer is this kind.
    Uniform(String),
    /// Layer `i` is `kind` when `i % period == phase.rem_euclid(period)`, else `otherwise`.
    Periodic {
        period: ExprText,
        phase: ExprText,
        kind: String,
        otherwise: String,
    },
    /// Metadata bool array at `key` (`{a}` allowed), one per layer.
    FromBools {
        key: String,
        if_true: String,
        if_false: String,
    },
    /// Metadata int array at `key`: layer `i` is `kind` when `i` is in it, else `otherwise`.
    FromList {
        key: String,
        kind: String,
        otherwise: String,
    },
    /// Metadata string at `key`: char `i` names the kind of layer `i` through `map`.
    FromChars { key: String, map: OrdMap<String> },
}

/// A reusable block (2.1 `Block`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Block {
    #[serde(rename = "in")]
    pub ins: Vec<String>,
    #[serde(rename = "out")]
    pub outs: Vec<String>,
    #[serde(default)]
    pub state: OrdMap<State>,
    pub body: Vec<Stmt>,
}

/// Block state (2.1 `State`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum State {
    Kv {
        heads: ExprText,
        dim: ExprText,
        #[serde(default)]
        round: Option<Round>,
    },
    Recurrent {
        window: ExprText,
        cells: ExprText,
    },
    Rows {
        width: ExprText,
        #[serde(default)]
        elem: RowsElem,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Round {
    Q8_0,
}

/// Element type of a `rows` state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RowsElem {
    #[default]
    F32,
    F16,
    U32,
}

/// A statement (2.1 `Stmt`), told apart by its first-class key: `op`, `use`, `layers`, `switch`,
/// `repeat`, `if`.
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(untagged)]
pub enum Stmt {
    Op(Op),
    Use(Use),
    #[schemars(
        with = "serde_json::Value",
        extend(
            "type" = "object",
            "properties" = {"layers": {"type": "array", "items": {"$ref": "#/$defs/Stmt"}}},
            "required" = ["layers"],
            "additionalProperties" = false
        )
    )]
    Layers(Vec<Stmt>),
    /// `{layers: [Stmt], range: [lo, hi]}`: the body once per layer `lo..hi`; several allowed.
    #[schemars(
        with = "serde_json::Value",
        extend(
            "type" = "object",
            "properties" = {
                "layers": {"type": "array", "items": {"$ref": "#/$defs/Stmt"}},
                "range": {"type": "array", "items": {"$ref": "#/$defs/ExprText"}, "minItems": 2, "maxItems": 2}
            },
            "required" = ["layers", "range"],
            "additionalProperties" = false
        )
    )]
    LayerRange {
        body: Vec<Stmt>,
        lo: ExprText,
        hi: ExprText,
    },
    /// Kind → statements; only inside `layers`.
    #[schemars(
        with = "serde_json::Value",
        extend(
            "type" = "object",
            "properties" = {"switch": {
                "type": "object",
                "additionalProperties": {"type": "array", "items": {"$ref": "#/$defs/Stmt"}}
            }},
            "required" = ["switch"],
            "additionalProperties" = false
        )
    )]
    Switch(OrdMap<Vec<Stmt>>),
    /// `repeat` is [`Repeat`] inlined (tests/schema_json.rs checks they agree).
    #[schemars(
        with = "serde_json::Value",
        extend(
            "type" = "object",
            "properties" = {"repeat": {
                "description": "`{repeat: {n, as, do}}`.",
                "type": "object",
                "properties": {
                    "n": {"$ref": "#/$defs/ExprText"},
                    "as": {"type": "string"},
                    "do": {"type": "array", "items": {"$ref": "#/$defs/Stmt"}}
                },
                "additionalProperties": false,
                "required": ["n", "as", "do"]
            }},
            "required" = ["repeat"],
            "additionalProperties" = false
        )
    )]
    Repeat(Repeat),
    If(If),
}

impl<'de> Deserialize<'de> for Stmt {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde_json::Value as J;
        let v = J::deserialize(d)?;
        let J::Object(m) = &v else {
            return Err(de::Error::custom("a statement must be a map"));
        };
        let has = |k: &str| m.contains_key(k);
        let e = |x: serde_json::Error| de::Error::custom(x.to_string());
        if has("op") {
            return serde_json::from_value(v).map(Stmt::Op).map_err(e);
        }
        if has("use") {
            return serde_json::from_value(v).map(Stmt::Use).map_err(e);
        }
        if has("layers") {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct L {
                layers: Vec<Stmt>,
                range: Option<(ExprText, ExprText)>,
            }
            return serde_json::from_value::<L>(v)
                .map(|l| match l.range {
                    None => Stmt::Layers(l.layers),
                    Some((lo, hi)) => Stmt::LayerRange {
                        body: l.layers,
                        lo,
                        hi,
                    },
                })
                .map_err(e);
        }
        if has("switch") {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct S {
                switch: OrdMap<Vec<Stmt>>,
            }
            return serde_json::from_value::<S>(v)
                .map(|s| Stmt::Switch(s.switch))
                .map_err(e);
        }
        if has("repeat") {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct R {
                repeat: Repeat,
            }
            return serde_json::from_value::<R>(v)
                .map(|r| Stmt::Repeat(r.repeat))
                .map_err(e);
        }
        if has("if") {
            return serde_json::from_value(v).map(Stmt::If).map_err(e);
        }
        let keys: Vec<&String> = m.keys().collect();
        Err(de::Error::custom(format!(
            "a statement needs one of op, use, layers, switch, repeat, if; got keys {keys:?}"
        )))
    }
}

/// One brick application (2.1 `Node`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Op {
    pub op: String,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "in", default, deserialize_with = "one_or_many")]
    #[schemars(extend("type" = ["string", "array"]))]
    pub ins: Vec<String>,
    #[serde(rename = "out", default, deserialize_with = "one_or_many")]
    #[schemars(extend("type" = ["string", "array"]))]
    pub outs: Vec<String>,
    /// Attr → literal or expression text (2.1: a string is an expression where the brick
    /// declares the attr numeric or boolean).
    #[serde(default)]
    #[schemars(with = "OrdMap<serde_json::Value>")]
    pub attrs: OrdMap<Node>,
    /// Weight slot → tensor.
    #[serde(default)]
    pub w: OrdMap<TensorSpec>,
    /// A state id of the enclosing block.
    #[serde(default)]
    pub state: Option<String>,
}

/// `{use: block, in, out, scope?}`.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Use {
    #[serde(rename = "use")]
    pub block: String,
    #[serde(rename = "in")]
    pub ins: Vec<String>,
    #[serde(rename = "out")]
    pub outs: Vec<String>,
    /// Template; prefixes the sites of the block's weights and names the instance.
    #[serde(default)]
    pub scope: Option<String>,
}

/// `{repeat: {n, as, do}}`.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Repeat {
    pub n: ExprText,
    #[serde(rename = "as")]
    pub var: String,
    #[serde(rename = "do")]
    pub body: Vec<Stmt>,
}

/// `{if, then, else?}`.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct If {
    #[serde(rename = "if")]
    pub cond: ExprText,
    pub then: Vec<Stmt>,
    #[serde(rename = "else", default)]
    pub els: Vec<Stmt>,
}

/// A weight reference (2.1 `Tensor`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum TensorSpec {
    Name(String),
    Full(TensorFull),
}

#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TensorFull {
    pub name: String,
    #[serde(default)]
    pub src: Option<String>,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub fallback: Option<String>,
    #[serde(default)]
    pub via: Vec<Adapter>,
    #[serde(default)]
    pub site: Option<String>,
}

impl TensorSpec {
    /// The full form (a bare name is `{name}`).
    pub fn full(&self) -> TensorFull {
        match self {
            TensorSpec::Name(n) => TensorFull {
                name: n.clone(),
                src: None,
                optional: false,
                fallback: None,
                via: Vec::new(),
                site: None,
            },
            TensorSpec::Full(f) => f.clone(),
        }
    }
}

/// A layout adapter (2.1 `Adapter`, 2.5).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Adapter {
    Split {
        axis: u32,
        sizes: Vec<ExprText>,
        take: u32,
    },
    Concat(Vec<TensorSpec>),
    Permute(Vec<u32>),
    Transpose(bool),
    Reshape(Vec<ExprText>),
    Dequant(DequantTo),
    Scale(Box<TensorSpec>),
    Transform(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DequantTo {
    F32,
    F16,
    Q8_0,
}

/// A compose part (2.1 `Part`, 2.4).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Part {
    Take {
        take: String,
        #[serde(default)]
        range: Option<[ExprText; 2]>,
    },
    Adapt {
        adapt: AdaptKind,
        #[serde(default)]
        w: Option<TensorSpec>,
        #[serde(default)]
        to: Option<ExprText>,
        #[serde(default)]
        norm: Option<NormKind>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdaptKind {
    Identity,
    Linear,
    Pad,
    Slice,
    Lanes,
    Vocab,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NormKind {
    Rms,
}

/// An attachment (2.1 `Attach`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Attach {
    pub kind: AttachKind,
    pub src: Source,
    #[serde(default)]
    pub mdf: Option<String>,
    #[serde(default)]
    pub taps: Vec<ExprText>,
    /// The host value each `port` node of the attached graph reads: the `port` node's id to the
    /// value's name; a name written several times means its last write. Only `drafter` and `mtp`.
    #[serde(default)]
    pub ports: OrdMap<String>,
    /// Options of the attachment's protocol (checked by the attach plugin, not the schema).
    #[serde(default)]
    #[schemars(with = "OrdMap<serde_json::Value>")]
    pub opts: OrdMap<Node>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AttachKind {
    Drafter,
    Mtp,
    Vision,
    Lora,
}

/// A quirk (2.1 `Quirk`, 2.5).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Quirk {
    pub id: String,
    pub when: Pred,
    #[serde(rename = "do")]
    pub patches: Vec<Patch>,
}

/// A predicate over the main source's header (2.1 `Pred`).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Pred {
    /// Every metadata key (`{a}` allowed) equals its value.
    MetaEq(#[schemars(with = "OrdMap<serde_json::Value>")] OrdMap<Node>),
    /// Every metadata key's value is one of its list.
    MetaIn(#[schemars(with = "OrdMap<Vec<serde_json::Value>>")] OrdMap<Vec<Node>>),
    HasTensor(String),
    NoTensor(String),
    /// Every tensor (template) exists and its ggml type name is in its list.
    Fmt(OrdMap<Vec<String>>),
    All(Vec<Pred>),
    Any(Vec<Pred>),
    Not(Box<Pred>),
}

/// An edit of the document tree (2.1 `Patch`, 2.3 layering).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Patch {
    Set {
        #[serde(rename = "set")]
        path: String,
        #[schemars(with = "serde_json::Value")]
        to: Node,
    },
    Remove {
        #[serde(rename = "remove")]
        path: String,
    },
    InsertAfter {
        #[serde(rename = "insert_after")]
        path: String,
        #[schemars(with = "serde_json::Value")]
        value: Node,
    },
    RenameTensor {
        rename_tensor: Rename,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Rename {
    pub from: String,
    pub to: String,
}

/// `seg ('.' seg)*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Path(pub Vec<Seg>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Seg {
    /// A map key.
    Key(String),
    /// `key[id]`: in the sequence at map key `key`, the element whose `id` (else `op`) equals `id`.
    Elem { key: String, id: String },
}

/// A token of `E`.
#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Int(i64),
    Float(f64),
    Bool(bool),
    /// `'...'` (quotes stripped; no escapes; the content is a template).
    Str(String),
    Ident(String),
    /// One of `|| && == != <= >= < > + - * / % ! ( ) [ ] , .`
    Punct(&'static str),
}

/// A parsed expression.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Int(i64),
    Float(f64),
    Bool(bool),
    /// A `'...'` template.
    Str(String),
    /// An hparam, derive, loop variable or `i`.
    Var(String),
    /// `src.hparam`.
    Field(String, String),
    /// `name[E]`.
    Index(String, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// One of the functions `F`.
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

/// The function names of `F`.
pub const FUNCTIONS: &[&str] = &[
    "min", "max", "div_ceil", "len", "if", "has", "has_key", "contains", "last_le", "pow", "slice",
    "at",
];

/// Speculation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpecMode {
    Off,
    /// The model's own MTP head (`attach` kind `mtp`).
    Mtp,
    /// A separate drafter model (`attach` kind `drafter`).
    Drafter,
    /// Prompt-lookup / suffix n-gram drafts (no attachment).
    Ngram,
    /// The best loaded source: drafter, else mtp, else ngram.
    Auto,
}

/// The `spec` section as written (§2.8; the plan's `Spec`): every field optional, so each layer
/// (engine default < MDF layers 0–6 < request) sets only what it changes.
/// [`crate::spec::effective`] folds a list of them into a [`crate::resolved::Spec`].
#[derive(Debug, Clone, PartialEq, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpecPatch {
    #[serde(default)]
    pub mode: Option<SpecMode>,
    /// Most draft tokens per verify (≤ 7: a verify is at most 8 rows).
    #[serde(default)]
    pub n_max: Option<u32>,
    /// A shorter draft is not verified; a plain decode step runs.
    #[serde(default)]
    pub n_min: Option<u32>,
    /// Draft length and on / off chosen per cycle from measured times and acceptance.
    #[serde(default)]
    pub adaptive: Option<bool>,
    /// A draft is cut at the first token whose acceptance probability is below it.
    #[serde(default)]
    pub p_min: Option<f64>,
}

/// Host image preprocessing of a `family: vision` MDF (§2.9). Numeric fields are expressions over
/// the hparams (an mmproj GGUF carries `clip.vision.patch_size`, `.image_mean`, ...).
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Preprocess {
    /// Pixels per patch side.
    pub patch: ExprText,
    /// Spatial merge factor per side (`pixel_merge`); default 1.
    #[serde(default)]
    pub merge: Option<ExprText>,
    pub plan: PlanKind,
    #[serde(default)]
    pub min_pixels: Option<ExprText>,
    #[serde(default)]
    pub max_pixels: Option<ExprText>,
    /// Most image tokens (encoder output rows) of one image.
    #[serde(default)]
    pub max_tokens: Option<ExprText>,
    pub resize: Resize,
    /// `smart_resize` rounds the scaled sides with ties to even (Qwen); default away from zero
    /// (gemma4).
    #[serde(default)]
    pub half_even: bool,
    /// `tiles` (and the side of `fixed`).
    #[serde(default)]
    pub tiles: Option<Tiles>,
    pub normalize: Normalize,
}

/// The registered host function that plans the target grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlanKind {
    /// Min-pixel upscale, token cap, contain-resize and centred pad (deepseek41v).
    PadGrid,
    /// Both sides rounded to multiples of `patch * merge` inside `[min_pixels, max_pixels]` (Qwen).
    SmartResize,
    /// One size (`tiles.size` square).
    Fixed,
    /// At most `tiles.max` crops of `tiles.size`, plus an overview.
    Tiles,
}

#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Resize {
    pub filter: Filter,
    /// Pad colour (RGB) of `pad_grid`.
    #[serde(default)]
    pub pad: Option<[u8; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Filter {
    PillowBicubic,
    Bicubic,
    Bilinear,
}

#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Tiles {
    pub size: ExprText,
    pub max: ExprText,
    #[serde(default)]
    pub overview: bool,
}

#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Normalize {
    /// `V3`: `[N, N, N]` or an hparam of 3 floats.
    pub mean: V3,
    pub std: V3,
    #[serde(default)]
    pub round: Option<RoundTo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RoundTo {
    Bf16,
}

/// `[N, N, N]` (each an expression) or one expression yielding a list of 3 numbers.
#[derive(Debug, Clone, PartialEq, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum V3 {
    List(Vec<ExprText>),
    One(ExprText),
}
