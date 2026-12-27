// SPDX-License-Identifier: Apache-2.0

//! `konyok inspect <path>`: detect and resolve a model's architecture without loading weights.
//! Owner: task storage.
//!
//! Prints (JSON): the reader and tensor census, the detected architecture with its hparams and
//! per-kind layer indices, whether every tensor the spec names is present (missing ones listed —
//! inspect reports, it does not fail), the weight-transform plan summary, and the tokenizer the
//! registry builds. `--sha256` adds `weights_sha256` (hashes every weight file: seconds per GB).

use konyok_core::Result;
use konyok_loader::WeightSource;
use konyok_loader::transform::InputTransform;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub fn inspect(path: &std::path::Path, sha256: bool) -> Result<Value> {
    let source = konyok_loader::open_weights(path)?;
    let src: &dyn WeightSource = source.as_ref();
    let names = src.tensor_names();
    let mut by_dtype: BTreeMap<String, usize> = BTreeMap::new();
    for n in &names {
        let key = match src.tensor(n) {
            Ok(t) => match t.dtype {
                konyok_core::DType::Quant(q) => q.as_str().to_string(),
                d => format!("{d:?}").to_lowercase(),
            },
            Err(_) => "unsupported".to_string(),
        };
        *by_dtype.entry(key).or_default() += 1;
    }

    let arch = konyok_graph::detect_arch(src.metadata())?;
    let spec = arch.spec()?;
    let resolved = spec.resolve(src.metadata())?;
    let mut layer_kinds: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for l in &resolved.layers {
        layer_kinds
            .entry(l.kind.as_str())
            .or_default()
            .push(l.index);
    }
    let present: BTreeSet<String> = names.iter().cloned().collect();
    let all = resolved.all_tensors();
    let mut missing = Vec::new();
    let mut absent_optional = 0usize;
    for (site, t) in &all {
        match t.locate(&present) {
            Ok(Some(_)) => {}
            Ok(None) => absent_optional += 1,
            Err(_) => missing.push(format!("{site} = {}", t.name)),
        }
    }

    let transforms = match konyok_loader::transform::plan_all(src) {
        Ok(plan) => {
            let (mut fwd, mut inv, mut grouped) = (0usize, Vec::new(), 0usize);
            let mut blocks = BTreeSet::new();
            let mut widths = BTreeSet::new();
            for (name, t) in &plan {
                match t {
                    InputTransform::Hadamard {
                        block,
                        signs,
                        grouped_perm,
                    } => {
                        fwd += 1;
                        blocks.insert(*block);
                        widths.extend(signs.as_ref().map(|s| s.len()));
                        grouped += usize::from(grouped_perm.is_some());
                    }
                    InputTransform::InverseHadamardAfterLookup { block, signs } => {
                        blocks.insert(*block);
                        widths.extend(signs.as_ref().map(|s| s.len()));
                        inv.push(name.clone());
                    }
                }
            }
            json!({
                "applies": konyok_loader::transform::TransformRegistry::all()
                    .into_iter()
                    .filter(|t| t.detect(src.metadata()))
                    .map(konyok_core::Plugin::id)
                    .collect::<Vec<_>>(),
                "input_transforms": fwd,
                "grouped_permutations": grouped,
                "inverse_after_lookup": inv,
                "blocks": blocks,
                "sign_widths": widths,
            })
        }
        Err(e) => json!({ "error": e.to_string() }),
    };

    let tokenizer = match konyok_tokenizer::tokenizer_with_factory(src) {
        Ok((id, t)) => json!({
            "factory": id,
            "vocab_size": t.vocab_size(),
            "special": t.special(),
            "chat_template": t.chat_template().is_some(),
        }),
        Err(e) => json!({ "error": e.to_string() }),
    };

    let mut out = json!({
        "path": path.display().to_string(),
        "format": src.format(),
        "tensors": { "count": names.len(), "by_dtype": by_dtype },
        "arch": konyok_core::Plugin::id(arch),
        "family": resolved.family,
        "n_layers": resolved.layers.len(),
        "layer_kinds": layer_kinds,
        "hparams": resolved.hparams,
        "spec_tensors": {
            "named": all.len(),
            "absent_optional": absent_optional,
            "missing": missing,
        },
        "transforms": transforms,
        "tokenizer": tokenizer,
    });
    if sha256 && let Some(o) = out.as_object_mut() {
        o.insert("weights_sha256".into(), json!(src.weights_sha256()?));
    }
    Ok(out)
}
