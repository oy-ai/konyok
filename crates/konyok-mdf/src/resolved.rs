// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). The data that flows between the resolution steps
//! (values, hparams, tensor index, expansion context, flat nodes, bound weights) and their output
//! [`Resolved`], plus the layering and registry types.

use crate::limits::Limits;
use crate::schema::{
    Adapter, AttachKind, Family, Filter, Mdf, PlanKind, Round, RowsElem, SpecMode,
};
use konyok_core::{Error, GgmlType, Plugin, Result, declare_registry};
use konyok_loader::Metadata;
use std::collections::BTreeMap;

/// An expression or hparam value.
#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Int(i64),
    /// Always finite.
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<Val>),
}

impl Val {
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Val::Int(v) => Some(*v),
            _ => None,
        }
    }
    /// Int or float as f64.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Val::Int(v) => Some(*v as f64),
            Val::Float(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Val::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Val::Str(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_list(&self) -> Option<&[Val]> {
        match self {
            Val::List(v) => Some(v),
            _ => None,
        }
    }
    /// A scalar or list node as a value (`Null` and maps have none).
    pub fn from_node(n: &crate::node::Node) -> Option<Val> {
        use crate::node::Node;
        match n {
            Node::Int(v) => Some(Val::Int(*v)),
            Node::Float(v) => Some(Val::Float(*v)),
            Node::Bool(v) => Some(Val::Bool(*v)),
            Node::Str(v) => Some(Val::Str(v.clone())),
            Node::Seq(v) => v
                .iter()
                .map(Val::from_node)
                .collect::<Option<_>>()
                .map(Val::List),
            Node::Null | Node::Map(_) => None,
        }
    }
    /// The text a template substitutes for this value: ints in decimal, strings as is.
    pub fn tmpl_text(&self) -> Option<String> {
        match self {
            Val::Int(v) => Some(v.to_string()),
            Val::Str(s) => Some(s.clone()),
            _ => None,
        }
    }
}

/// What an expression can see.
pub trait Env {
    /// An hparam, derive, loop variable or `i`.
    fn var(&self, name: &str) -> Option<Val>;
    /// `src.hparam` of another source (compose; none in M1).
    fn field(&self, _src: &str, _name: &str) -> Option<Val> {
        None
    }
    /// Whether the main source has this (expanded) tensor.
    fn has_tensor(&self, _name: &str) -> bool {
        false
    }
    /// Whether the main source's metadata has this (expanded) key (`has_key`).
    fn has_key(&self, _key: &str) -> bool {
        false
    }
    /// Expand a template (`has('blk.{i}.x')`) with the variables in scope.
    fn expand(&self, tmpl: &str) -> Result<String>;
    /// The file type of a tensor (for `concat` and `scale` adapters).
    fn tensor_ty(&self, _name: &str) -> Option<TensorTy> {
        None
    }
}

/// A plain environment: variables, plus optional tensors (tests, small callers).
#[derive(Debug, Clone, Default)]
pub struct VarEnv {
    pub vars: Vec<(String, Val)>,
    pub tensors: TensorIndex,
}

impl VarEnv {
    pub fn new(vars: &[(&str, Val)]) -> Self {
        VarEnv {
            vars: vars
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
            tensors: TensorIndex::default(),
        }
    }
}

impl Env for VarEnv {
    fn var(&self, name: &str) -> Option<Val> {
        self.vars
            .iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    }
    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.0.contains_key(name)
    }
    fn expand(&self, tmpl: &str) -> Result<String> {
        let texts: Vec<(String, String)> = self
            .vars
            .iter()
            .filter_map(|(k, v)| v.tmpl_text().map(|t| (k.clone(), t)))
            .collect();
        let refs: Vec<(&str, &str)> = texts
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        crate::template::expand(tmpl, &refs)
    }
    fn tensor_ty(&self, name: &str) -> Option<TensorTy> {
        self.tensors.0.get(name).map(|i| i.ty.clone())
    }
}

/// Resolved hyper-parameters (hparams, then derives), by name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HParams(pub BTreeMap<String, Val>);

impl HParams {
    pub fn get(&self, name: &str) -> Option<&Val> {
        self.0.get(name)
    }
}

impl Env for HParams {
    fn var(&self, name: &str) -> Option<Val> {
        self.0.get(name).cloned()
    }
    fn expand(&self, tmpl: &str) -> Result<String> {
        crate::template::expand(tmpl, &[])
    }
}

/// A tensor's file type: row-major shape (GGUF `ne` reversed) and ggml type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorTy {
    pub shape: Vec<u64>,
    pub ggml: GgmlType,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub ty: TensorTy,
    /// Stored bytes.
    pub bytes: u64,
}

/// Every tensor of a source, by name (headers only).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TensorIndex(pub BTreeMap<String, TensorInfo>);

impl TensorIndex {
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.0.get(name)
    }
    pub fn contains(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
}

/// One source's header: metadata and tensor index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SourceIx {
    pub meta: Metadata,
    pub ti: TensorIndex,
}

/// Sources by id; `main` is the model file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sources(pub BTreeMap<String, SourceIx>);

impl Sources {
    /// Only `main`.
    pub fn main(meta: Metadata, ti: TensorIndex) -> Sources {
        let mut m = BTreeMap::new();
        m.insert("main".to_string(), SourceIx { meta, ti });
        Sources(m)
    }
}

/// Expanded tensor name → the name in the file, consulted before the exact name (2.3 (2)).
pub type Aliases = BTreeMap<String, String>;

/// Where a node sits relative to the `layers` statement (2.1: `pre`, `layers`, `post`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Segment {
    #[default]
    Pre,
    Layers,
    Post,
}

/// An attr after expansion.
#[derive(Debug, Clone, PartialEq)]
pub enum AttrVal {
    /// A YAML number or bool, or a string that evaluated as an expression.
    Val(Val),
    /// A string kept as text: a bare identifier that is not a variable in scope (`silu`,
    /// `causal`), or text that does not lex as an expression (`window:4096`).
    Lit(String),
}

/// A weight slot of a node before binding: templates expanded, adapters as written.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightRef {
    pub slot: String,
    /// The expanded tensor name.
    pub name: String,
    /// Source id (default `main`).
    pub src: String,
    pub optional: bool,
    /// Expanded fallback name.
    pub fallback: Option<String>,
    pub via: Vec<Adapter>,
    /// Stable site (2.3 (6)): `layers.<i>.` (inside `layers`) + scope chain + `.` + the tensor's
    /// `site`, else the node id, + `.<slot>` when the node has more than one weight slot and no
    /// explicit `site` was given. Outside `layers` there is no `layers.<i>.` prefix.
    pub site: String,
}

/// One brick application after expansion.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatNode {
    /// The `id`, else the op name.
    pub id: String,
    pub op: String,
    pub segment: Segment,
    /// The layer instance ([`Cx::layer_inst`]).
    pub layer: Option<u32>,
    /// The layer's kind (inside `layers`).
    pub kind: Option<String>,
    /// Scope chain of the enclosing `use` instances (`""` at top level).
    pub scope: String,
    /// Value names read, after `use` renaming (see [`Cx::read`]).
    pub ins: Vec<String>,
    /// Value names written, after `use` renaming (see [`Cx::write`]).
    pub outs: Vec<String>,
    /// SSA value ids of `ins` / `outs`, set by [`crate::expand::ssa`] (empty before).
    pub in_vals: Vec<u32>,
    pub out_vals: Vec<u32>,
    pub attrs: Vec<(String, AttrVal)>,
    pub weights: Vec<WeightRef>,
    /// Qualified state id ([`StateDecl::id`]).
    pub state: Option<String>,
}

/// A state instance (2.1 `State`, evaluated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateTy {
    Kv {
        heads: u64,
        dim: u64,
        round: Option<Round>,
    },
    Recurrent {
        window: u64,
        cells: u64,
    },
    Rows {
        width: u64,
        elem: RowsElem,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateDecl {
    /// `[<layer instance>.]<instance>.<state id>` (e.g. `3.attn.kv`).
    pub id: String,
    /// The layer instance ([`Cx::layer_inst`]).
    pub layer: Option<u32>,
    pub ty: StateTy,
}

/// A weight after binding (2.3).
#[derive(Debug, Clone, PartialEq)]
pub struct BoundWeight {
    /// Index of the node in [`Resolved::nodes`].
    pub node: usize,
    pub slot: String,
    pub site: String,
    /// The layer instance (the node's [`FlatNode::layer`]).
    pub layer: Option<u32>,
    pub src: String,
    /// The expanded name as declared.
    pub declared: String,
    /// The file tensor used (alias, declared or fallback); `None` = optional and absent.
    pub file: Option<String>,
    /// Its file type.
    pub ty: Option<TensorTy>,
    pub optional: bool,
    pub fallback: Option<String>,
    pub via: Vec<Adapter>,
}

/// One `use` instance (the root frame has `inst == ""`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Frame {
    /// Value-name prefix: `""` at the root, else the parent's prefix + `/` (if not root) + the
    /// expanded `scope` or, without one, the block id (`attn`, `moe/shared`).
    pub inst: String,
    /// Site scope chain: the parent's chain + `.` + the expanded `scope`; a `use` without
    /// `scope` keeps the parent's chain.
    pub scope: String,
    /// Visible name → concrete value name.
    pub bind: BTreeMap<String, String>,
    /// Block-local state id → qualified id.
    pub states: BTreeMap<String, String>,
}

/// The expansion context (M1-18..21, M1-47).
#[derive(Debug)]
pub struct Cx<'a> {
    pub mdf: &'a Mdf,
    pub hp: &'a HParams,
    pub ti: &'a TensorIndex,
    pub lim: Limits,
    /// `general.architecture` (template `{a}`).
    pub arch: String,
    /// One kind per layer.
    pub kinds: Vec<String>,
    pub nodes: Vec<FlatNode>,
    pub states: Vec<StateDecl>,
    pub segment: Segment,
    /// The file's layer (`{i}`, `kind`, `switch`, the site prefix `layers.<i>.`).
    pub layer: Option<u32>,
    /// The current layer instance (a ranged `layers` may take a file layer more than once).
    pub inst: Option<u32>,
    /// Layer instances expanded so far.
    pub insts: u32,
    /// Loop variables, innermost last.
    pub vars: Vec<(String, Val)>,
    /// `frames[0]` is the root (binds the family's inputs, [`Family::inputs`]).
    pub frames: Vec<Frame>,
    /// The main source's metadata (`has_key`); `None` from [`Cx::new`], set by the resolver.
    pub meta: Option<&'a Metadata>,
}

impl<'a> Cx<'a> {
    pub fn new(
        mdf: &'a Mdf,
        hp: &'a HParams,
        ti: &'a TensorIndex,
        lim: Limits,
        arch: &str,
        kinds: Vec<String>,
    ) -> Self {
        let mut root = Frame::default();
        for &input in mdf.family.inputs() {
            root.bind.insert(input.into(), input.into());
        }
        Cx {
            mdf,
            hp,
            ti,
            lim,
            arch: arch.to_string(),
            kinds,
            nodes: Vec::new(),
            states: Vec::new(),
            segment: Segment::Pre,
            layer: None,
            inst: None,
            insts: 0,
            vars: Vec::new(),
            frames: vec![root],
            meta: None,
        }
    }

    /// The layer instance of [`FlatNode::layer`], [`StateDecl::layer`] and state ids: `inst`,
    /// else the file layer (plain `layers`).
    pub fn layer_inst(&self) -> Option<u32> {
        self.inst.or(self.layer)
    }

    fn top(&self) -> &Frame {
        &self.frames[self.frames.len() - 1]
    }

    /// The concrete name a read of `name` sees in the innermost frame; a name the frame does not
    /// bind is an error (a block sees only its `in` names and what it wrote).
    pub fn read(&self, name: &str) -> Result<String> {
        self.top().bind.get(name).cloned().ok_or_else(|| {
            Error::Format(format!(
                "undefined value {name:?}{}",
                if self.top().inst.is_empty() {
                    String::new()
                } else {
                    format!(" in block instance {:?}", self.top().inst)
                }
            ))
        })
    }

    /// Bind `name` in the innermost frame to a fresh concrete name (`<inst>/<name>`, or `name` at
    /// the root) and return it.
    pub fn write(&mut self, name: &str) -> String {
        let n = self.frames.len() - 1;
        let f = &mut self.frames[n];
        let c = if f.inst.is_empty() {
            name.to_string()
        } else {
            format!("{}/{name}", f.inst)
        };
        f.bind.insert(name.to_string(), c.clone());
        c
    }

    /// Bind `name` in the innermost frame to an existing concrete name (a `use` binding its
    /// caller's `out` names to the block's results).
    pub fn bind(&mut self, name: &str, concrete: &str) {
        let n = self.frames.len() - 1;
        self.frames[n]
            .bind
            .insert(name.to_string(), concrete.to_string());
    }

    /// Enter a `use` instance.
    pub fn enter(&mut self, f: Frame) {
        self.frames.push(f);
    }

    /// Leave the innermost instance (`None` at the root).
    pub fn leave(&mut self) -> Option<Frame> {
        if self.frames.len() > 1 {
            self.frames.pop()
        } else {
            None
        }
    }

    /// The innermost frame.
    pub fn frame(&self) -> &Frame {
        self.top()
    }

    /// Nesting of `use` instances (0 at the root).
    pub fn use_depth(&self) -> usize {
        self.frames.len() - 1
    }

    /// Append a node; more than `lim.max_nodes` nodes is an error (V4).
    pub fn push(&mut self, n: FlatNode) -> Result<()> {
        if self.nodes.len() >= self.lim.max_nodes {
            return Err(Error::Format(format!(
                "graph exceeds {} nodes",
                self.lim.max_nodes
            )));
        }
        self.nodes.push(n);
        Ok(())
    }

    /// The qualified id of block-local state `id`, innermost frame first.
    pub fn state(&self, id: &str) -> Result<String> {
        self.frames
            .iter()
            .rev()
            .find_map(|f| f.states.get(id).cloned())
            .ok_or_else(|| Error::Format(format!("unknown state {id:?}")))
    }

    /// Template variables in scope: `i` (inside `layers`), `a`, `s` (scope chain), loop variables
    /// (ints in decimal, strings as is).
    pub fn tmpl_vars(&self) -> Vec<(String, String)> {
        let mut v = Vec::new();
        if let Some(i) = self.layer {
            v.push(("i".to_string(), i.to_string()));
        }
        v.push(("a".to_string(), self.arch.clone()));
        v.push(("s".to_string(), self.top().scope.clone()));
        for (k, x) in &self.vars {
            if let Some(t) = x.tmpl_text() {
                v.push((k.clone(), t));
            }
        }
        v
    }
}

impl Env for Cx<'_> {
    /// Loop variables (innermost first), then `i`, then hparams and derives.
    fn var(&self, name: &str) -> Option<Val> {
        if let Some((_, v)) = self.vars.iter().rev().find(|(k, _)| k == name) {
            return Some(v.clone());
        }
        if name == "i" {
            return self.layer.map(|i| Val::Int(i64::from(i)));
        }
        self.hp.get(name).cloned()
    }
    fn has_tensor(&self, name: &str) -> bool {
        self.ti.contains(name)
    }
    fn has_key(&self, key: &str) -> bool {
        self.meta.is_some_and(|m| m.get(key).is_some())
    }
    fn expand(&self, tmpl: &str) -> Result<String> {
        let vars = self.tmpl_vars();
        let refs: Vec<(&str, &str)> = vars.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        crate::template::expand(tmpl, &refs)
    }
    fn tensor_ty(&self, name: &str) -> Option<TensorTy> {
        self.ti.get(name).map(|i| i.ty.clone())
    }
}

/// The effective speculation policy (`mode` is never `Auto`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spec {
    pub mode: SpecMode,
    pub n_max: u32,
    pub n_min: u32,
    pub adaptive: bool,
    pub p_min: f64,
}

impl Spec {
    /// The engine default layer: speculation off, today's n-gram lengths.
    pub const DEFAULT: Spec = Spec {
        mode: SpecMode::Off,
        n_max: 3,
        n_min: 1,
        adaptive: false,
        p_min: 0.0,
    };
}

impl Default for Spec {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Which draft sources are loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Attached {
    pub mtp: bool,
    pub drafter: bool,
}

impl Attached {
    /// The sources an MDF declares (`attach` kinds `mtp`, `drafter`); before loading, the
    /// resolver treats declared as loaded.
    pub fn declared(m: &Mdf) -> Attached {
        let has = |k: AttachKind| m.attach.iter().any(|(_, a)| a.kind == k);
        Attached {
            mtp: has(AttachKind::Mtp),
            drafter: has(AttachKind::Drafter),
        }
    }
}

/// `preprocess` evaluated against the hparams and checked (§2.9).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreGeom {
    pub plan: PlanKind,
    pub patch: u32,
    /// 1 when absent.
    pub merge: u32,
    /// 0 when absent.
    pub min_pixels: u64,
    /// `lim.max_pixels` when absent.
    pub max_pixels: u64,
    /// `lim.max_image_tokens` when absent.
    pub max_tokens: u64,
    pub filter: Filter,
    pub pad: Option<[u8; 3]>,
    /// `tiles.size` (0 without `tiles`).
    pub tile_size: u32,
    /// `tiles.max` (0 without `tiles`).
    pub tile_max: u32,
    pub overview: bool,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub round_bf16: bool,
    /// `smart_resize` rounds ties to even (`Preprocess::half_even`).
    pub half_even: bool,
}

/// An MDF resolved against a source's header (§3 `Resolved`).
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub id: String,
    pub family: Family,
    pub rev: u32,
    pub hparams: HParams,
    pub kinds: Vec<String>,
    pub nodes: Vec<FlatNode>,
    pub weights: Vec<BoundWeight>,
    pub states: Vec<StateDecl>,
    /// Ids of the applied quirks, in order.
    pub applied: Vec<String>,
    /// sha256 (hex) of the final document (after patches and quirks) as compact JSON.
    pub sha256: String,
    pub spec: Spec,
    pub preprocess: Option<PreGeom>,
    /// `Mdf::taps` (LA-TAPS): the canonical tap names, `None` = no filter.
    pub taps: Option<Vec<String>>,
}

impl Resolved {
    /// The reserved inputs ([`Family::inputs`]) with their value ids: the family's input (value
    /// 0) always, `media` / `media_pos` when a node reads them ([`crate::expand::ssa`]).
    pub fn inputs(&self) -> Vec<(&'static str, u32)> {
        let mut out = vec![(self.family.input(), 0)];
        for &name in &self.family.inputs()[1..] {
            let id = self.nodes.iter().find_map(|n| {
                n.ins
                    .iter()
                    .zip(&n.in_vals)
                    .find(|(i, _)| *i == name)
                    .map(|(_, &v)| v)
            });
            if let Some(v) = id {
                out.push((name, v));
            }
        }
        out
    }
}

/// An MDF embedded in a GGUF (`konyok.mdf*` keys).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Embedded {
    pub yaml: String,
    pub version: u32,
    pub opset: u32,
    pub rev: u32,
    pub sha256: String,
}

/// A compiled-in MDF (`mdf_model!`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinMdf {
    pub id: &'static str,
    pub rev: u32,
    pub yaml: &'static str,
}

/// The registry entry trait of compiled-in MDFs.
pub trait MdfDef: Plugin {
    fn def(&self) -> &BuiltinMdf;
}

impl Plugin for BuiltinMdf {
    fn id(&self) -> &'static str {
        self.id
    }
}

impl MdfDef for BuiltinMdf {
    fn def(&self) -> &BuiltinMdf {
        self
    }
}

declare_registry!(
    /// Every compiled-in MDF (crate konyok-models, `models/*.mdf.yaml`).
    pub MdfRegistry => dyn MdfDef
);

/// A compiled-in `plan.lock` (M6 6P02, `lock_model!`): `models/locks/<mdf id>.<device class>.lock`
/// of the workspace. `id` is the file stem (`<mdf id>.<device class>`); `text` the lock as written
/// (format and parser: `konyok_plan::lock`; the choice: `konyok_exec::lock::pick`). It lives here, beside
/// [`MdfRegistry`], because crate konyok-models (which registers both) sits below konyok-plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinLock {
    pub id: &'static str,
    pub text: &'static str,
}

/// The registry entry trait of compiled-in locks.
pub trait LockDef: Plugin {
    fn def(&self) -> &BuiltinLock;
}

impl Plugin for BuiltinLock {
    fn id(&self) -> &'static str {
        self.id
    }
}

impl LockDef for BuiltinLock {
    fn def(&self) -> &BuiltinLock {
        self
    }
}

declare_registry!(
    /// Every compiled-in `plan.lock` (crate konyok-models, `models/locks/*.lock`).
    pub LockRegistry => dyn LockDef
);

/// `mdf.embedded` (2.3 layer 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddedPolicy {
    /// Use the embedded MDF when no built-in matches or its `rev` is higher.
    #[default]
    PreferRev,
    /// Never use an embedded MDF.
    Deny,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Builtin,
    Embedded,
    Sidecar,
}

/// The MDF text chosen by [`crate::layering::select`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chosen {
    pub yaml: String,
    pub origin: Origin,
    /// `false` for an embedded MDF (V9: only `shards` and `sibling` sources).
    pub trusted: bool,
}
