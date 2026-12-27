// SPDX-License-Identifier: Apache-2.0

//! Declarative architecture descriptions.
//!
//! An [`ArchSpec`] is TOML embedded in a model plugin (`include_str!("../arch/<id>.toml")`). It says:
//! * how to recognise the architecture from [`Metadata`] (`[match]`);
//! * where each hyper-parameter lives (`[hparams]`, keys may use `{arch}` = `general.architecture`);
//! * the per-layer block kinds (`[layers]`), e.g. "every 4th layer is full attention, the rest GDN";
//! * the tensor-name template of every logical weight, globally (`[tensors]`) and per block kind
//!   (`[blocks.<kind>]`, `{i}` = layer index; `[blocks."*"]` applies to every kind).
//!
//! [`ArchSpec::resolve`] turns spec + metadata into a [`ResolvedArch`]: concrete hparam values, the
//! kind of every layer and the concrete tensor names, before any weight is touched — so a bad file
//! fails at load with a message naming the missing key/tensor, not deep inside a forward pass.
//!
//! See `plugins/konyok-model-qwen35/arch/qwen35.toml` for a complete example and ARCHITECTURE.md §6.

use crate::source::{MetaValue, Metadata, WeightSource};
use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Largest layer count a file may declare. Checked before anything is allocated per layer: the
/// count comes from the file, and `vec![..; 2^40]` would abort the process (not unwind). The largest
/// real models have ~100 layers.
pub const MAX_LAYERS: usize = 4096;

/// What kind of model the spec describes (decides which L3 capability the plugin exposes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    CausalLm,
    Encoder,
}

/// Detection rules. The spec matches when (any `gguf_architecture` / `hf_model_type` value matches,
/// or both lists are empty) AND every `metadata_equals` pair holds AND every `requires_keys` key
/// exists. A spec with no condition at all never matches.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchMatch {
    /// Values of GGUF `general.architecture`.
    #[serde(default)]
    pub gguf_architecture: Vec<String>,
    /// Values of HF `config.json` `model_type` (metadata key `hf.config.model_type`).
    #[serde(default)]
    pub hf_model_type: Vec<String>,
    /// Metadata key = value pairs that must all hold (e.g. `"hf.encoder.config.model_type" = "modernbert"`).
    #[serde(default)]
    pub metadata_equals: BTreeMap<String, MetaValue>,
    /// Metadata keys that must ALL be present (e.g. Laya's `hf.rl_agent_config.head_layers`).
    #[serde(default)]
    pub requires_keys: Vec<String>,
}

/// Where a hyper-parameter comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HParamSpec {
    /// Metadata key; `{arch}` is replaced by `general.architecture`.
    pub key: String,
    /// Value when the key is absent; absent + no default = load error.
    #[serde(default)]
    pub default: Option<MetaValue>,
}

/// An integer that is either literal, the name of an hparam, or an hparam minus another one
/// (`{ param = "n_layer", minus = "n_layer_nextn" }`: GGUF `block_count` counts the in-file
/// NextN/MTP blocks, which are not part of the main layer stack).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum IntOrParam {
    Int(i64),
    Param(String),
    Diff { param: String, minus: String },
}

/// Per-layer block kinds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum LayerKinds {
    /// Every layer is `kind`.
    Uniform { kind: String },
    /// Layer `i` is `kind` when `i % period == phase`, else `otherwise`. A negative phase counts
    /// from the end of the period (qwen35: period = full_attention_interval, phase = -1, i.e. layers
    /// 3, 7, 11, ...; ModernBERT: period = global_attn_every_n_layers, phase = 0).
    Periodic {
        period: IntOrParam,
        phase: IntOrParam,
        kind: String,
        otherwise: String,
    },
    /// A metadata array of booleans, one per layer.
    FromBools {
        key: String,
        if_true: String,
        if_false: String,
    },
}

/// The layer stack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerSpec {
    /// Number of layers: literal or hparam name.
    pub count: IntOrParam,
    pub kinds: LayerKinds,
}

/// A tensor reference in the spec.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TensorRef {
    Name(String),
    Full {
        name: String,
        #[serde(default)]
        optional: bool,
        /// Name to use when `name` is absent (tied embeddings: `output.weight` -> `token_embd.weight`).
        #[serde(default)]
        fallback: Option<String>,
    },
}

/// A complete architecture description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchSpec {
    pub id: String,
    #[serde(default)]
    pub description: String,
    pub family: ModelFamily,
    #[serde(rename = "match")]
    pub matcher: ArchMatch,
    #[serde(default)]
    pub hparams: BTreeMap<String, HParamSpec>,
    pub layers: LayerSpec,
    #[serde(default)]
    pub tensors: BTreeMap<String, TensorRef>,
    /// `kind -> logical name -> template`; kind `"*"` applies to every layer.
    #[serde(default)]
    pub blocks: BTreeMap<String, BTreeMap<String, TensorRef>>,
}

/// A tensor reference after template expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTensor {
    pub name: String,
    pub optional: bool,
    pub fallback: Option<String>,
}

/// One layer after resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLayer {
    pub index: usize,
    pub kind: String,
    /// logical name -> concrete tensor.
    pub tensors: BTreeMap<String, ResolvedTensor>,
}

/// Spec + metadata, before touching weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedArch {
    pub id: String,
    pub family: ModelFamily,
    pub hparams: BTreeMap<String, MetaValue>,
    pub tensors: BTreeMap<String, ResolvedTensor>,
    pub layers: Vec<ResolvedLayer>,
}

impl ResolvedTensor {
    /// The file tensor this reference resolves to among `names`: the name itself, else the
    /// fallback; `Ok(None)` for an absent optional tensor; `Err` naming the tensor otherwise.
    pub fn locate<'a>(
        &'a self,
        names: &std::collections::BTreeSet<String>,
    ) -> Result<Option<&'a str>> {
        if names.contains(&self.name) {
            return Ok(Some(&self.name));
        }
        if let Some(f) = &self.fallback
            && names.contains(f)
        {
            return Ok(Some(f));
        }
        if self.optional {
            return Ok(None);
        }
        Err(Error::Format(match &self.fallback {
            Some(f) => format!("tensor {:?} (or fallback {f:?}) missing", self.name),
            None => format!("tensor {:?} missing", self.name),
        }))
    }
}

impl ResolvedArch {
    /// Every tensor the spec names, `(logical site, reference)`: globals first (logical name), then
    /// per layer (`layers.<i>.<logical>`).
    pub fn all_tensors(&self) -> Vec<(String, &ResolvedTensor)> {
        let mut v: Vec<(String, &ResolvedTensor)> =
            self.tensors.iter().map(|(k, t)| (k.clone(), t)).collect();
        for l in &self.layers {
            for (k, t) in &l.tensors {
                v.push((format!("layers.{}.{k}", l.index), t));
            }
        }
        v
    }

    /// Check that every non-optional tensor the spec names exists in `source` (directly or via its
    /// fallback). The error lists every missing tensor.
    pub fn check_tensors(&self, source: &dyn WeightSource) -> Result<()> {
        let names: std::collections::BTreeSet<String> = source.tensor_names().into_iter().collect();
        let missing: Vec<String> = self
            .all_tensors()
            .into_iter()
            .filter_map(|(_, t)| t.locate(&names).err().map(|e| e.to_string()))
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(Error::Format(format!(
                "{}: {} spec tensor(s) missing from {}: {}",
                self.id,
                missing.len(),
                source.path().display(),
                missing.join("; ")
            )))
        }
    }

    /// An integer hparam.
    pub fn hp_u64(&self, name: &str) -> Result<u64> {
        self.hparams
            .get(name)
            .and_then(MetaValue::as_u64)
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: hparam {name:?} missing or not an integer",
                    self.id
                ))
            })
    }

    /// A float hparam.
    pub fn hp_f64(&self, name: &str) -> Result<f64> {
        self.hparams
            .get(name)
            .and_then(MetaValue::as_f64)
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: hparam {name:?} missing or not a number",
                    self.id
                ))
            })
    }
}

impl ArchSpec {
    /// Parse a TOML spec.
    pub fn from_toml(text: &str) -> Result<ArchSpec> {
        toml::from_str(text).map_err(|e| Error::Format(format!("arch spec: {e}")))
    }

    /// Whether this spec describes the model with `meta` (see [`ArchMatch`]).
    pub fn matches(&self, meta: &Metadata) -> bool {
        let m = &self.matcher;
        if m.gguf_architecture.is_empty()
            && m.hf_model_type.is_empty()
            && m.metadata_equals.is_empty()
            && m.requires_keys.is_empty()
        {
            return false;
        }
        let arch_ok = meta
            .get("general.architecture")
            .and_then(MetaValue::as_str)
            .is_some_and(|a| m.gguf_architecture.iter().any(|x| x == a));
        let hf_ok = meta
            .get("hf.config.model_type")
            .and_then(MetaValue::as_str)
            .is_some_and(|t| m.hf_model_type.iter().any(|x| x == t));
        let lists_empty = m.gguf_architecture.is_empty() && m.hf_model_type.is_empty();
        (lists_empty || arch_ok || hf_ok)
            && m.metadata_equals
                .iter()
                .all(|(k, v)| meta.get(k).is_some_and(|m| m.loose_eq(v)))
            && m.requires_keys.iter().all(|k| meta.get(k).is_some())
    }

    /// Resolve against `meta`. See the module docs.
    pub fn resolve(&self, meta: &Metadata) -> Result<ResolvedArch> {
        let arch = meta
            .get("general.architecture")
            .and_then(MetaValue::as_str)
            .or_else(|| self.matcher.gguf_architecture.first().map(String::as_str))
            .unwrap_or(self.id.as_str())
            .to_string();

        let mut hparams = BTreeMap::new();
        for (name, spec) in &self.hparams {
            let key = spec.key.replace("{arch}", &arch);
            let v = match (meta.get(&key), &spec.default) {
                (Some(v), _) => v.clone(),
                (None, Some(d)) => d.clone(),
                (None, None) => {
                    return Err(Error::Format(format!(
                        "{}: hparam {name:?} needs metadata key {key:?}",
                        self.id
                    )));
                }
            };
            hparams.insert(name.clone(), v);
        }

        let param = |p: &str| -> Result<i64> {
            hparams
                .get(p)
                .and_then(MetaValue::as_u64)
                .and_then(|v| i64::try_from(v).ok())
                .ok_or_else(|| Error::Format(format!("{}: hparam {p:?} not an integer", self.id)))
        };
        let int = |x: &IntOrParam| -> Result<i64> {
            match x {
                IntOrParam::Int(v) => Ok(*v),
                IntOrParam::Param(p) => param(p),
                IntOrParam::Diff { param: p, minus } => {
                    let (a, b) = (param(p)?, param(minus)?);
                    if b > a {
                        return Err(Error::Format(format!(
                            "{}: {p:?} = {a} < {minus:?} = {b}",
                            self.id
                        )));
                    }
                    Ok(a - b)
                }
            }
        };
        let n_layers = usize::try_from(int(&self.layers.count)?)
            .ok()
            .filter(|&n| n <= MAX_LAYERS)
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: layer count must be 0..={MAX_LAYERS} (file metadata is untrusted)",
                    self.id
                ))
            })?;

        let kinds: Vec<String> = match &self.layers.kinds {
            LayerKinds::Uniform { kind } => vec![kind.clone(); n_layers],
            LayerKinds::Periodic {
                period,
                phase,
                kind,
                otherwise,
            } => {
                let period = int(period)?;
                if period <= 0 {
                    return Err(Error::Format(format!("{}: layer period {period}", self.id)));
                }
                let phase = int(phase)?.rem_euclid(period);
                (0..n_layers as i64)
                    .map(|i| {
                        if i % period == phase {
                            kind.clone()
                        } else {
                            otherwise.clone()
                        }
                    })
                    .collect()
            }
            LayerKinds::FromBools {
                key,
                if_true,
                if_false,
            } => {
                let key = key.replace("{arch}", &arch);
                let arr = meta
                    .get(&key)
                    .and_then(MetaValue::as_array)
                    .ok_or_else(|| {
                        Error::Format(format!("{}: {key:?} is not an array", self.id))
                    })?;
                if arr.len() < n_layers {
                    return Err(Error::Format(format!(
                        "{}: {key:?} shorter than the layer count",
                        self.id
                    )));
                }
                arr.iter()
                    .take(n_layers)
                    .map(|v| match v.as_bool() {
                        Some(true) => Ok(if_true.clone()),
                        Some(false) => Ok(if_false.clone()),
                        None => Err(Error::Format(format!(
                            "{}: {key:?} holds a non-bool",
                            self.id
                        ))),
                    })
                    .collect::<Result<_>>()?
            }
        };

        let expand = |t: &TensorRef, i: Option<usize>| -> ResolvedTensor {
            let sub = |s: &str| {
                let s = s.replace("{arch}", &arch);
                match i {
                    Some(i) => s.replace("{i}", &i.to_string()),
                    None => s,
                }
            };
            match t {
                TensorRef::Name(n) => ResolvedTensor {
                    name: sub(n),
                    optional: false,
                    fallback: None,
                },
                TensorRef::Full {
                    name,
                    optional,
                    fallback,
                } => ResolvedTensor {
                    name: sub(name),
                    optional: *optional,
                    fallback: fallback.as_deref().map(sub),
                },
            }
        };

        let tensors = self
            .tensors
            .iter()
            .map(|(k, t)| (k.clone(), expand(t, None)))
            .collect();

        let common = self.blocks.get("*");
        let mut layers = Vec::with_capacity(n_layers);
        for (i, kind) in kinds.into_iter().enumerate() {
            let own = self.blocks.get(&kind).ok_or_else(|| {
                Error::Format(format!(
                    "{}: layer {i} has kind {kind:?} with no [blocks.{kind}]",
                    self.id
                ))
            })?;
            let mut t = BTreeMap::new();
            for (k, r) in common.into_iter().flatten().chain(own) {
                t.insert(k.clone(), expand(r, Some(i)));
            }
            layers.push(ResolvedLayer {
                index: i,
                kind,
                tensors: t,
            });
        }

        Ok(ResolvedArch {
            id: self.id.clone(),
            family: self.family,
            hparams,
            tensors,
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: &str = r#"
id = "toy"
family = "causal_lm"
[match]
gguf_architecture = ["toy"]
[hparams]
n_layer = { key = "{arch}.block_count" }
period = { key = "{arch}.full_attention_interval", default = 4 }
[layers]
count = "n_layer"
kinds = { periodic = { period = "period", phase = -1, kind = "attn", otherwise = "lin" } }
[tensors]
tok_embd = "token_embd.weight"
output = { name = "output.weight", optional = true, fallback = "token_embd.weight" }
[blocks."*"]
norm = "blk.{i}.attn_norm.weight"
[blocks.attn]
wq = "blk.{i}.attn_q.weight"
[blocks.lin]
qkv = "blk.{i}.attn_qkv.weight"
"#;

    fn meta() -> Metadata {
        let mut m = Metadata::default();
        m.0.insert("general.architecture".into(), MetaValue::Str("toy".into()));
        m.0.insert("toy.block_count".into(), MetaValue::UInt(8));
        m
    }

    #[test]
    fn resolves_periodic_layout() {
        let spec = ArchSpec::from_toml(SPEC).unwrap();
        assert!(spec.matches(&meta()));
        let r = spec.resolve(&meta()).unwrap();
        let kinds: Vec<&str> = r.layers.iter().map(|l| l.kind.as_str()).collect();
        assert_eq!(
            kinds,
            ["lin", "lin", "lin", "attn", "lin", "lin", "lin", "attn"]
        );
        assert_eq!(r.layers[3].tensors["wq"].name, "blk.3.attn_q.weight");
        assert_eq!(r.layers[3].tensors["norm"].name, "blk.3.attn_norm.weight");
        assert!(!r.layers[2].tensors.contains_key("wq"));
        assert_eq!(
            r.tensors["output"].fallback.as_deref(),
            Some("token_embd.weight")
        );
        assert_eq!(r.hp_u64("period").unwrap(), 4);
    }

    #[test]
    fn missing_hparam_is_a_clear_error() {
        let spec = ArchSpec::from_toml(SPEC).unwrap();
        let err = spec.resolve(&Metadata::default()).unwrap_err().to_string();
        assert!(err.contains("block_count"), "{err}");
    }

    #[test]
    fn unknown_fields_are_rejected() {
        assert!(ArchSpec::from_toml(&format!("{SPEC}\n[bogus]\nx = 1\n")).is_err());
    }
}
