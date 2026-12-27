// SPDX-License-Identifier: Apache-2.0

//! `prism_hadamard`: Prism's folded Walsh-Hadamard weights (`prism.hadamard.*` GGUF keys).
//!
//! Semantics (llama.cpp-hh `src/llama-model.cpp` ~L1196 / ~L1951 and `src/llama-graph.cpp`
//! `build_lora_mm`, `build_inp_embd`), reproduced check for check:
//! * `version` must be 1, `transform` `normalized-sylvester-walsh-hadamard`, `axis`
//!   `input-last-dimension`, `sign_mode` `identity` or `explicit`, `block_size` a power of two;
//!   `weight_names` non-empty. Any other value is a load error, never silently ignored — and,
//!   stricter than the oracle, so is any `prism.hadamard.*` key this plugin does not know (a new key
//!   could change the math).
//! * `sign_mode = explicit`: `sign_widths` (non-empty, each a positive multiple of `block_size`)
//!   partition `sign_values` (every value ±1, lengths summing exactly); a weight of input width `w`
//!   uses the vector of width `w` (missing = error).
//! * `weight_names`: weights stored *folded*; each must be a matmul weight the graph routes through
//!   `konyok_graph::Linear` (`output.weight` or `blk.N.<kind>.weight` with kind in llama.cpp's verified
//!   list), exist, and have an input width divisible by `block_size`. Before multiplying, the input
//!   activation becomes `H_block(signs ⊙ perm(x))` ([`InputTransform::Hadamard`]); one transform
//!   result is shared by every folded weight reading the same activation (the graph memoises it).
//! * `gdn_v_grouped` (optional bool): for `.ssm_out.` weights the input features are regrouped from
//!   tiled `[rep][n_k][hd]` to grouped `[n_k][rep][hd]` first, with `n_v = {arch}.ssm.time_step_rank`,
//!   `n_k = {arch}.ssm.group_count`, `hd = width / n_v`, `rep = n_v / n_k` (only when `rep > 1`).
//! * `inverse_weight_names` (optional, only `token_embd.weight`): rows stored in the latent basis;
//!   after the lookup apply `h = signs ⊙ H_block(row)` ([`InputTransform::InverseHadamardAfterLookup`]).
//!   A name in both lists is an error.
//!
//! Numerics note (review 11-04): on the ggml CPU path the transform is a dedicated FWHT op
//! (`ggml_compute_forward_fwht`, reached via `GGML_HINT_SRC0_IS_HADAMARD`), not a matmul; the
//! GgmlCpu profile reproduces that op's order (konyok-ops `fwht_blocks`).

use konyok_core::{Error, Plugin, Result, register};
use konyok_loader::source::{MetaValue, Metadata, WeightSource};
use konyok_loader::transform::{InputTransform, TransformRegistry, WeightTransform};
use std::collections::BTreeMap;

/// Every `prism.hadamard.*` key version 1 defines.
pub const KNOWN_KEYS: [&str; 10] = [
    "prism.hadamard.version",
    "prism.hadamard.block_size",
    "prism.hadamard.transform",
    "prism.hadamard.axis",
    "prism.hadamard.sign_mode",
    "prism.hadamard.weight_names",
    "prism.hadamard.sign_widths",
    "prism.hadamard.sign_values",
    "prism.hadamard.inverse_weight_names",
    "prism.hadamard.gdn_v_grouped",
];

/// Matmul weight kinds llama.cpp-hh verified to go through the Hadamard-aware matmul helper.
const FOLDABLE_KINDS: [&str; 17] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_qkv",
    "attn_gate",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_gate_up_exps",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "ssm_out",
];

/// `llama-model.cpp` `is_foldable_weight`.
pub fn is_foldable_weight(name: &str) -> bool {
    if name == "output.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return false;
    }
    let Some(kind) = rest[digits..].strip_prefix('.') else {
        return false;
    };
    FOLDABLE_KINDS
        .iter()
        .any(|k| kind.strip_suffix(".weight") == Some(k))
}

/// Prism `prism.hadamard` v1.
#[derive(Debug)]
pub struct PrismHadamard;

impl Plugin for PrismHadamard {
    fn id(&self) -> &'static str {
        "prism_hadamard"
    }
    fn description(&self) -> &'static str {
        "Prism folded Walsh-Hadamard weights (prism.hadamard.version = 1)"
    }
}

fn err(msg: impl Into<String>) -> Error {
    Error::Format(format!("prism.hadamard: {}", msg.into()))
}

fn strings(meta: &Metadata, key: &str, required: bool) -> Result<Vec<String>> {
    match meta.get(key) {
        None if !required => Ok(Vec::new()),
        None => Err(err(format!("{key} missing"))),
        Some(v) => v
            .as_array()
            .ok_or_else(|| err(format!("{key} is not an array")))?
            .iter()
            .map(|x| {
                x.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| err(format!("{key} holds a non-string")))
            })
            .collect(),
    }
}

fn ints(meta: &Metadata, key: &str) -> Result<Vec<i64>> {
    meta.require(key)?
        .as_array()
        .ok_or_else(|| err(format!("{key} is not an array")))?
        .iter()
        .map(|x| match x {
            MetaValue::Int(i) => Ok(*i),
            MetaValue::UInt(u) => i64::try_from(*u).map_err(|_| err(format!("{key}: {u}"))),
            _ => Err(err(format!("{key} holds a non-integer"))),
        })
        .collect()
}

fn string(meta: &Metadata, key: &str) -> Result<String> {
    Ok(meta.str(key)?.to_string())
}

/// The input width (`ne[0]`, the last row-major dimension) of a weight.
fn input_width(source: &dyn WeightSource, name: &str) -> Result<usize> {
    let t = source
        .tensor(name)
        .map_err(|e| err(format!("weight {name:?}: {e}")))?;
    t.shape
        .last()
        .copied()
        .ok_or_else(|| err(format!("weight {name:?} has no dimensions")))
}

impl WeightTransform for PrismHadamard {
    fn detect(&self, meta: &Metadata) -> bool {
        meta.0.keys().any(|k| k.starts_with("prism.hadamard."))
    }

    /// Explicit signs are kept per input width; a repeated width overwrites the earlier vector, as in
    /// llama.cpp.
    fn plan(&self, source: &dyn WeightSource) -> Result<BTreeMap<String, InputTransform>> {
        let meta = source.metadata();
        if let Some(k) = meta
            .0
            .keys()
            .find(|k| k.starts_with("prism.hadamard.") && !KNOWN_KEYS.contains(&k.as_str()))
        {
            return Err(err(format!("unknown key {k:?}")));
        }
        let version = meta.u64("prism.hadamard.version")?;
        if version != 1 {
            return Err(Error::Unsupported(format!(
                "prism.hadamard.version {version}"
            )));
        }
        let block = meta.u64("prism.hadamard.block_size")?;
        if block == 0 || !block.is_power_of_two() {
            return Err(err(format!("invalid block_size {block}")));
        }
        let block = usize::try_from(block).map_err(|_| err("block_size too large"))?;
        for (key, want) in [
            (
                "prism.hadamard.transform",
                "normalized-sylvester-walsh-hadamard",
            ),
            ("prism.hadamard.axis", "input-last-dimension"),
        ] {
            let v = string(meta, key)?;
            if v != want {
                return Err(Error::Unsupported(format!("{key} {v:?}")));
            }
        }
        let sign_mode = string(meta, "prism.hadamard.sign_mode")?;
        let explicit = match sign_mode.as_str() {
            "identity" => false,
            "explicit" => true,
            other => {
                return Err(Error::Unsupported(format!(
                    "prism.hadamard.sign_mode {other:?}"
                )));
            }
        };
        let weight_names = strings(meta, "prism.hadamard.weight_names", true)?;
        if weight_names.is_empty() {
            return Err(err("weight_names is empty"));
        }

        let mut signs: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        if explicit {
            let widths = ints(meta, "prism.hadamard.sign_widths")?;
            let values = ints(meta, "prism.hadamard.sign_values")?;
            if widths.is_empty() {
                return Err(err("sign_mode is explicit but sign_widths is empty"));
            }
            let mut off = 0usize;
            for w in widths {
                let wu = usize::try_from(w)
                    .ok()
                    .filter(|&wu| wu > 0 && wu % block == 0 && off + wu <= values.len())
                    .ok_or_else(|| err(format!("invalid sign width {w}")))?;
                let v = values
                    .get(off..off + wu)
                    .ok_or_else(|| err(format!("invalid sign width {w}")))?;
                let vec: Vec<f32> = v
                    .iter()
                    .map(|&s| match s {
                        1 => Ok(1.0f32),
                        -1 => Ok(-1.0f32),
                        _ => Err(err("sign values must be +/-1")),
                    })
                    .collect::<Result<_>>()?;
                signs.insert(wu, vec);
                off += wu;
            }
            if off != values.len() {
                return Err(err("sign_values length mismatch"));
            }
        }

        let grouped = match meta.get("prism.hadamard.gdn_v_grouped") {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| err("gdn_v_grouped is not a bool"))?,
        };
        let arch = meta.str("general.architecture").unwrap_or_default();

        let sign_for = |name: &str, width: usize| -> Result<Option<Vec<f32>>> {
            if !explicit {
                return Ok(None);
            }
            signs
                .get(&width)
                .cloned()
                .map(Some)
                .ok_or_else(|| err(format!("no sign vector for width {width} ({name})")))
        };

        let mut plan = BTreeMap::new();
        for name in &weight_names {
            if !is_foldable_weight(name) {
                return Err(err(format!(
                    "weight {name:?} is not on a verified Hadamard-aware matmul path"
                )));
            }
            let width = input_width(source, name)?;
            if width % block != 0 {
                return Err(err(format!(
                    "block size {block} does not divide input dimension {width} for {name}"
                )));
            }
            let grouped_perm = if grouped && name.contains(".ssm_out.") {
                let n_v = meta.u64(&format!("{arch}.ssm.time_step_rank"))? as usize;
                let n_k = meta.u64(&format!("{arch}.ssm.group_count"))? as usize;
                if n_k == 0 || n_v == 0 || !n_v.is_multiple_of(n_k) || !width.is_multiple_of(n_v) {
                    return Err(err(format!("bad GDN head geometry for {name}")));
                }
                let rep = n_v / n_k;
                (rep > 1).then_some((width / n_v, n_k, rep))
            } else {
                None
            };
            let t = InputTransform::Hadamard {
                block,
                signs: sign_for(name, width)?,
                grouped_perm,
            };
            if plan.insert(name.clone(), t).is_some() {
                return Err(err(format!("duplicate weight {name}")));
            }
        }

        for name in strings(meta, "prism.hadamard.inverse_weight_names", false)? {
            if name != "token_embd.weight" {
                return Err(err(format!(
                    "weight {name:?} is not a verified inverse-after-lookup table"
                )));
            }
            if plan.contains_key(&name) {
                return Err(err(format!("duplicate inverse weight {name}")));
            }
            let width = input_width(source, &name)?;
            if width % block != 0 {
                return Err(err(format!(
                    "block size {block} does not divide input dimension {width} for {name}"
                )));
            }
            let t = InputTransform::InverseHadamardAfterLookup {
                block,
                signs: sign_for(&name, width)?,
            };
            plan.insert(name, t);
        }
        Ok(plan)
    }
}

register!(TransformRegistry, PrismHadamard);

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_core::{DType, SharedBytes};
    use konyok_loader::source::RawTensor;
    use std::path::Path;

    /// A metadata + shapes-only weight source.
    #[derive(Debug, Default)]
    struct Fake {
        meta: Metadata,
        shapes: BTreeMap<String, Vec<usize>>,
    }

    impl WeightSource for Fake {
        fn format(&self) -> &'static str {
            "fake"
        }
        fn path(&self) -> &Path {
            Path::new("fake")
        }
        fn metadata(&self) -> &Metadata {
            &self.meta
        }
        fn tensor_names(&self) -> Vec<String> {
            self.shapes.keys().cloned().collect()
        }
        fn tensor(&self, name: &str) -> Result<RawTensor> {
            let shape = self
                .shapes
                .get(name)
                .ok_or_else(|| Error::NotFound(name.into()))?;
            Ok(RawTensor {
                name: name.into(),
                dtype: DType::F32,
                ggml_type: None,
                shape: shape.clone(),
                bytes: SharedBytes::from_vec(vec![]),
            })
        }
        fn weights_sha256(&self) -> Result<String> {
            Ok(String::new())
        }
    }

    fn put(m: &mut Metadata, k: &str, v: MetaValue) {
        m.0.insert(k.into(), v);
    }

    fn strs(v: &[&str]) -> MetaValue {
        MetaValue::Array(v.iter().map(|s| MetaValue::Str((*s).into())).collect())
    }

    fn ints(v: &[i64]) -> MetaValue {
        MetaValue::Array(v.iter().map(|&s| MetaValue::Int(s)).collect())
    }

    /// d = 8, GDN v width 8 = n_v 4 x hd 2, n_k 2 (rep 2), ffn 16, block 4.
    fn fake() -> Fake {
        let mut f = Fake::default();
        let m = &mut f.meta;
        put(m, "general.architecture", MetaValue::Str("qwen35".into()));
        put(m, "qwen35.ssm.time_step_rank", MetaValue::UInt(4));
        put(m, "qwen35.ssm.group_count", MetaValue::UInt(2));
        put(m, "prism.hadamard.version", MetaValue::UInt(1));
        put(m, "prism.hadamard.block_size", MetaValue::UInt(4));
        put(
            m,
            "prism.hadamard.transform",
            MetaValue::Str("normalized-sylvester-walsh-hadamard".into()),
        );
        put(
            m,
            "prism.hadamard.axis",
            MetaValue::Str("input-last-dimension".into()),
        );
        put(
            m,
            "prism.hadamard.sign_mode",
            MetaValue::Str("explicit".into()),
        );
        put(
            m,
            "prism.hadamard.weight_names",
            strs(&[
                "output.weight",
                "blk.0.attn_qkv.weight",
                "blk.0.ssm_out.weight",
                "blk.0.ffn_down.weight",
            ]),
        );
        put(m, "prism.hadamard.sign_widths", ints(&[8, 16]));
        let mut vals = vec![1i64, -1, 1, 1, -1, -1, 1, -1];
        vals.extend(std::iter::repeat_n(-1, 16));
        put(m, "prism.hadamard.sign_values", ints(&vals));
        put(
            m,
            "prism.hadamard.inverse_weight_names",
            strs(&["token_embd.weight"]),
        );
        put(m, "prism.hadamard.gdn_v_grouped", MetaValue::Bool(true));
        for (n, s) in [
            ("output.weight", vec![32, 8]),
            ("token_embd.weight", vec![32, 8]),
            ("blk.0.attn_qkv.weight", vec![24, 8]),
            ("blk.0.ssm_out.weight", vec![8, 8]),
            ("blk.0.ffn_down.weight", vec![8, 16]),
        ] {
            f.shapes.insert(n.into(), s);
        }
        f
    }

    #[test]
    fn plans_every_weight_with_its_width_signs() {
        let f = fake();
        assert!(PrismHadamard.detect(&f.meta));
        let p = PrismHadamard.plan(&f).unwrap();
        assert_eq!(p.len(), 5);
        let InputTransform::Hadamard {
            block,
            signs,
            grouped_perm,
        } = &p["blk.0.ssm_out.weight"]
        else {
            panic!()
        };
        assert_eq!(*block, 4);
        assert_eq!(&signs.as_deref().unwrap()[..3], &[1.0, -1.0, 1.0]);
        assert_eq!(*grouped_perm, Some((2, 2, 2)));
        let InputTransform::Hadamard {
            signs,
            grouped_perm,
            ..
        } = &p["blk.0.ffn_down.weight"]
        else {
            panic!()
        };
        assert_eq!(signs.as_deref().unwrap().len(), 16);
        assert_eq!(*grouped_perm, None);
        let InputTransform::InverseHadamardAfterLookup { block, signs } = &p["token_embd.weight"]
        else {
            panic!()
        };
        assert_eq!((*block, signs.as_deref().unwrap().len()), (4, 8));
        let a = match &p["output.weight"] {
            InputTransform::Hadamard { signs, .. } => signs.clone().unwrap(),
            _ => panic!(),
        };
        let b = match &p["blk.0.attn_qkv.weight"] {
            InputTransform::Hadamard { signs, .. } => signs.clone().unwrap(),
            _ => panic!(),
        };
        assert_eq!(a, b, "weights of one width get the same vector");
        assert_eq!(&a[..3], &[1.0, -1.0, 1.0]);
    }

    #[test]
    fn identity_mode_has_no_signs() {
        let mut f = fake();
        put(
            &mut f.meta,
            "prism.hadamard.sign_mode",
            MetaValue::Str("identity".into()),
        );
        let p = PrismHadamard.plan(&f).unwrap();
        assert!(p.values().all(|t| matches!(
            t,
            InputTransform::Hadamard { signs: None, .. }
                | InputTransform::InverseHadamardAfterLookup { signs: None, .. }
        )));
    }

    #[test]
    fn everything_unknown_or_inconsistent_is_an_error() {
        type Mutation = Box<dyn Fn(&mut Fake)>;
        let cases: Vec<(&str, Mutation)> = vec![
            (
                "version",
                Box::new(|f| put(&mut f.meta, "prism.hadamard.version", MetaValue::UInt(2))),
            ),
            (
                "block",
                Box::new(|f| put(&mut f.meta, "prism.hadamard.block_size", MetaValue::UInt(6))),
            ),
            (
                "transform",
                Box::new(|f| {
                    put(
                        &mut f.meta,
                        "prism.hadamard.transform",
                        MetaValue::Str("dct".into()),
                    )
                }),
            ),
            (
                "axis",
                Box::new(|f| {
                    put(
                        &mut f.meta,
                        "prism.hadamard.axis",
                        MetaValue::Str("output".into()),
                    )
                }),
            ),
            (
                "mode",
                Box::new(|f| {
                    put(
                        &mut f.meta,
                        "prism.hadamard.sign_mode",
                        MetaValue::Str("random".into()),
                    )
                }),
            ),
            (
                "unknown key",
                Box::new(|f| put(&mut f.meta, "prism.hadamard.seed", MetaValue::UInt(1))),
            ),
            (
                "empty names",
                Box::new(|f| put(&mut f.meta, "prism.hadamard.weight_names", strs(&[]))),
            ),
            (
                "not foldable",
                Box::new(|f| {
                    put(
                        &mut f.meta,
                        "prism.hadamard.weight_names",
                        strs(&["blk.0.attn_norm.weight"]),
                    );
                    f.shapes.insert("blk.0.attn_norm.weight".into(), vec![8]);
                }),
            ),
            (
                "missing tensor",
                Box::new(|f| {
                    f.shapes.remove("blk.0.ffn_down.weight");
                }),
            ),
            (
                "width",
                Box::new(|f| {
                    f.shapes.insert("blk.0.ffn_down.weight".into(), vec![8, 6]);
                }),
            ),
            (
                "no signs for width",
                Box::new(|f| {
                    f.shapes.insert("blk.0.ffn_down.weight".into(), vec![8, 12]);
                }),
            ),
            (
                "sign value",
                Box::new(|f| put(&mut f.meta, "prism.hadamard.sign_values", ints(&[2; 24]))),
            ),
            (
                "sign length",
                Box::new(|f| put(&mut f.meta, "prism.hadamard.sign_values", ints(&[1; 25]))),
            ),
            (
                "sign width",
                Box::new(|f| put(&mut f.meta, "prism.hadamard.sign_widths", ints(&[6, 18]))),
            ),
            (
                "empty widths",
                Box::new(|f| put(&mut f.meta, "prism.hadamard.sign_widths", ints(&[]))),
            ),
            (
                "inverse name",
                Box::new(|f| {
                    put(
                        &mut f.meta,
                        "prism.hadamard.inverse_weight_names",
                        strs(&["output.weight"]),
                    )
                }),
            ),
            (
                "dup",
                Box::new(|f| {
                    put(
                        &mut f.meta,
                        "prism.hadamard.weight_names",
                        strs(&["output.weight", "output.weight"]),
                    )
                }),
            ),
            (
                "gdn geometry",
                Box::new(|f| put(&mut f.meta, "qwen35.ssm.group_count", MetaValue::UInt(3))),
            ),
            (
                "grouped type",
                Box::new(|f| {
                    put(
                        &mut f.meta,
                        "prism.hadamard.gdn_v_grouped",
                        MetaValue::UInt(1),
                    )
                }),
            ),
        ];
        for (what, mutate) in cases {
            let mut f = fake();
            mutate(&mut f);
            assert!(PrismHadamard.plan(&f).is_err(), "{what} accepted");
        }
    }

    #[test]
    fn foldable_names() {
        assert!(is_foldable_weight("output.weight"));
        assert!(is_foldable_weight("blk.12.ffn_gate.weight"));
        assert!(is_foldable_weight("blk.0.ssm_out.weight"));
        assert!(!is_foldable_weight("blk.0.ssm_out.bias"));
        assert!(!is_foldable_weight("blk..ffn_gate.weight"));
        assert!(!is_foldable_weight("blk.1.attn_norm.weight"));
        assert!(!is_foldable_weight("token_embd.weight"));
        assert!(!is_foldable_weight("blk.1x.ffn_up.weight"));
    }
}
