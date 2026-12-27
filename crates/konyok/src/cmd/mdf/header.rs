// SPDX-License-Identifier: Apache-2.0

//! M1-34 (H). `konyok mdf header --model <gguf> [--out <file>]`.

use super::MdfArgs;
use konyok_core::{Error, Result};
use konyok_loader::MetaValue;
use konyok_loader::source::sha256_hex;
use serde_json::{Map, Value, json};

/// Arrays longer than this (tokenizer vocabularies) are replaced by their length and hash.
const LONG_ARRAY: usize = 1024;

/// M1-34. One JSON object (pretty), to `--out` or stdout:
/// `{"format": <reader id>, "metadata": {<key>: <value>}, "tensors": {<name>: {"shape": [..], "type": <ggml type id>,
///   "bytes": n}}}`. Metadata values as JSON (`MetaValue` serialises untagged); an array of more
/// than 1024 elements (tokenizer vocabularies) is replaced by
/// `{"len": n, "sha256": <hex of its compact JSON>}`. Tensors from [`konyok_mdf::tensors::index`].
/// Both objects are sorted by key. `--model` missing → `InvalidInput`.
pub fn header(args: &MdfArgs) -> Result<()> {
    let path = args
        .model
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("header needs --model <gguf>".into()))?;
    let src = konyok_loader::open_weights(path)?;

    let mut metadata = Map::new();
    for (k, v) in &src.metadata().0 {
        metadata.insert(k.clone(), metadata_json(v)?);
    }
    let index = konyok_mdf::tensors::index(src.as_ref())?;
    let mut tensors = Map::new();
    for (name, info) in &index.0 {
        tensors.insert(
            name.clone(),
            json!({
                "shape": info.ty.shape,
                "type": info.ty.ggml.0,
                "bytes": info.bytes,
            }),
        );
    }
    let doc = json!({"format": src.format(), "metadata": metadata, "tensors": tensors});

    let mut text = serde_json::to_string_pretty(&doc)
        .map_err(|e| Error::Format(format!("header JSON: {e}")))?;
    text.push('\n');
    match &args.out {
        Some(out) => {
            std::fs::write(out, text)
                .map_err(|e| Error::io(format!("write {}", out.display()), e))?;
        }
        None => print!("{text}"),
    }
    Ok(())
}

/// One metadata value as JSON, with long arrays summarised.
fn metadata_json(v: &MetaValue) -> Result<Value> {
    match v {
        MetaValue::Array(a) if a.len() > LONG_ARRAY => {
            let compact = serde_json::to_string(a)
                .map_err(|e| Error::Format(format!("metadata array: {e}")))?;
            Ok(json!({"len": a.len(), "sha256": sha256_hex(compact.as_bytes())}))
        }
        other => {
            serde_json::to_value(other).map_err(|e| Error::Format(format!("metadata value: {e}")))
        }
    }
}
