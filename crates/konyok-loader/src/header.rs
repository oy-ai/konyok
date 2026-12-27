// SPDX-License-Identifier: Apache-2.0

//! Header-only weight sources: a [`WeightSource`] reduced to its metadata, tensor index and
//! weight digest, serialised as JSON. Tensor bytes are not carried (every `tensor()` returns empty
//! bytes) and tokenizer arrays (`tokenizer.*`) are replaced by their length and sha256, so a header
//! is small enough to commit as a fixture and to resolve an MDF against without reading weights.

use crate::source::{
    MetaValue, Metadata, RawTensor, WeightSource, indexed_source_methods, sha256_hex,
};
use konyok_core::{DType, Error, GgmlType, Result as R, SharedBytes};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Schema version of the JSON document.
pub const VERSION: u32 = 1;

/// Metadata keys under this prefix whose value is an array are digested, not kept.
const TOKENIZER_PREFIX: &str = "tokenizer.";

/// Length and sha256 (lower-case hex) of a metadata array that is not carried in the header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayDigest {
    pub len: usize,
    pub sha256: String,
}

/// One tensor of the index: everything except its bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorHeader {
    pub dtype: DType,
    /// The on-disk GGUF type, if the source is GGUF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ggml_type: Option<GgmlType>,
    pub shape: Vec<usize>,
}

/// A weight source rebuilt from its header. Tensor bytes are empty.
#[derive(Debug, Clone)]
pub struct HeaderSource {
    path: PathBuf,
    format: &'static str,
    metadata: Metadata,
    array_digests: BTreeMap<String, ArrayDigest>,
    tensors: BTreeMap<String, TensorHeader>,
    weights_sha256: String,
}

impl HeaderSource {
    /// Digests of the tokenizer arrays that were removed from [`WeightSource::metadata`].
    pub fn array_digests(&self) -> &BTreeMap<String, ArrayDigest> {
        &self.array_digests
    }

    /// The tensor index entry of `name`, without touching any bytes.
    pub fn tensor_header(&self, name: &str) -> Option<&TensorHeader> {
        self.tensors.get(name)
    }
}

impl WeightSource for HeaderSource {
    fn format(&self) -> &'static str {
        self.format
    }

    indexed_source_methods!();

    fn tensor(&self, name: &str) -> R<RawTensor> {
        let t = self.tensors.get(name).ok_or_else(|| {
            Error::NotFound(format!("tensor {name:?} in header {}", self.path.display()))
        })?;
        Ok(RawTensor {
            name: name.to_string(),
            dtype: t.dtype,
            ggml_type: t.ggml_type,
            shape: t.shape.clone(),
            bytes: SharedBytes::from_vec(Vec::new()),
        })
    }

    fn weights_sha256(&self) -> R<String> {
        Ok(self.weights_sha256.clone())
    }
}

/// The JSON document. Unknown fields are rejected so a typo cannot silently drop data.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Doc {
    version: u32,
    format: String,
    path: String,
    weights_sha256: String,
    metadata: Metadata,
    array_digests: BTreeMap<String, ArrayDigest>,
    tensors: BTreeMap<String, TensorHeader>,
}

/// Serialise the header of `src` as pretty JSON. Deterministic: keys are sorted.
///
/// Only headers are read: `weights_sha256` stays empty, and the document carries the file name, not
/// the path, so a fixture does not depend on where the checkpoint lives.
pub fn to_json(src: &dyn WeightSource) -> R<String> {
    let mut metadata = Metadata::default();
    let mut array_digests = BTreeMap::new();
    for (k, v) in &src.metadata().0 {
        match v {
            MetaValue::Array(a) if k.starts_with(TOKENIZER_PREFIX) => {
                let text = serde_json::to_string(a)
                    .map_err(|e| Error::Format(format!("header: array {k:?}: {e}")))?;
                array_digests.insert(
                    k.clone(),
                    ArrayDigest {
                        len: a.len(),
                        sha256: sha256_hex(text.as_bytes()),
                    },
                );
            }
            _ => {
                metadata.0.insert(k.clone(), v.clone());
            }
        }
    }
    let mut tensors = BTreeMap::new();
    for name in src.tensor_names() {
        let t = src.tensor(&name)?;
        tensors.insert(
            name,
            TensorHeader {
                dtype: t.dtype,
                ggml_type: t.ggml_type,
                shape: t.shape,
            },
        );
    }
    let doc = Doc {
        version: VERSION,
        format: src.format().to_string(),
        path: src
            .path()
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        weights_sha256: String::new(),
        metadata,
        array_digests,
        tensors,
    };
    serde_json::to_string_pretty(&doc).map_err(|e| Error::Format(format!("header: {e}")))
}

/// Parse a header written by [`to_json`].
pub fn from_json(text: &str) -> R<HeaderSource> {
    let doc: Doc =
        serde_json::from_str(text).map_err(|e| Error::Format(format!("header json: {e}")))?;
    if doc.version != VERSION {
        return Err(Error::Unsupported(format!(
            "header version {} (this build reads {VERSION})",
            doc.version
        )));
    }
    let format = match doc.format.as_str() {
        "gguf" => "gguf",
        "gguf_shards" => "gguf_shards",
        "safetensors" => "safetensors",
        other => return Err(Error::Format(format!("header: unknown format {other:?}"))),
    };
    Ok(HeaderSource {
        path: PathBuf::from(doc.path),
        format,
        metadata: doc.metadata,
        array_digests: doc.array_digests,
        tensors: doc.tensors,
        weights_sha256: doc.weights_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_core::ErrorKind;
    use std::path::Path;

    /// A hand-built source: no writer, no mmap.
    #[derive(Debug)]
    struct Tiny {
        path: PathBuf,
        metadata: Metadata,
        tensors: BTreeMap<String, TensorHeader>,
    }

    impl WeightSource for Tiny {
        fn format(&self) -> &'static str {
            "gguf"
        }
        indexed_source_methods!();
        fn tensor(&self, name: &str) -> R<RawTensor> {
            let t = self
                .tensors
                .get(name)
                .ok_or_else(|| Error::NotFound(name.to_string()))?;
            Ok(RawTensor {
                name: name.to_string(),
                dtype: t.dtype,
                ggml_type: t.ggml_type,
                shape: t.shape.clone(),
                bytes: SharedBytes::from_vec(vec![0u8; 8]),
            })
        }
        fn weights_sha256(&self) -> R<String> {
            Ok(sha256_hex(b"weights"))
        }
    }

    fn tiny() -> Tiny {
        let mut metadata = Metadata::default();
        let m = &mut metadata.0;
        m.insert(
            "general.architecture".into(),
            MetaValue::Str("llama".into()),
        );
        m.insert("llama.block_count".into(), MetaValue::UInt(2));
        m.insert("llama.rope.freq_base".into(), MetaValue::Float(10000.0));
        m.insert("llama.flag".into(), MetaValue::Bool(true));
        m.insert(
            "tokenizer.ggml.tokens".into(),
            MetaValue::Array(vec![
                MetaValue::Str("<s>".into()),
                MetaValue::Str("a".into()),
            ]),
        );
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "token_embd.weight".to_string(),
            TensorHeader {
                dtype: DType::F16,
                ggml_type: Some(GgmlType::F16),
                shape: vec![4, 2],
            },
        );
        tensors.insert(
            "blk.0.attn_q.weight".to_string(),
            TensorHeader {
                dtype: DType::F32,
                ggml_type: Some(GgmlType::F32),
                shape: vec![2, 2],
            },
        );
        Tiny {
            path: PathBuf::from("/models/tiny.gguf"),
            metadata,
            tensors,
        }
    }

    #[test]
    fn round_trip_keeps_index_and_metadata() {
        let src = tiny();
        let text = to_json(&src).unwrap();
        let h = from_json(&text).unwrap();

        assert_eq!(h.format(), "gguf");
        assert_eq!(h.path(), Path::new("tiny.gguf"));
        assert_eq!(h.weights_sha256().unwrap(), "");
        assert_eq!(h.tensor_names(), src.tensor_names());
        for name in src.tensor_names() {
            let a = src.tensor(&name).unwrap();
            let b = h.tensor(&name).unwrap();
            assert_eq!(
                (a.dtype, a.ggml_type, a.shape),
                (b.dtype, b.ggml_type, b.shape)
            );
            assert!(
                b.bytes.is_empty(),
                "header tensor {name} must carry no bytes"
            );
        }
        assert!(
            h.metadata()
                .get("llama.block_count")
                .is_some_and(|v| v.loose_eq(&MetaValue::UInt(2)))
        );
        assert_eq!(
            h.metadata()
                .get("general.architecture")
                .and_then(|v| v.as_str()),
            Some("llama")
        );
        assert_eq!(h.metadata().get("llama.flag"), Some(&MetaValue::Bool(true)));
        assert_eq!(
            h.metadata().get("llama.rope.freq_base"),
            Some(&MetaValue::Float(10000.0))
        );
    }

    #[test]
    fn tokenizer_array_is_digested_not_kept() {
        let src = tiny();
        let h = from_json(&to_json(&src).unwrap()).unwrap();

        assert!(h.metadata().get("tokenizer.ggml.tokens").is_none());
        let d = &h.array_digests()["tokenizer.ggml.tokens"];
        assert_eq!(d.len, 2);
        let arr = match &src.metadata().0["tokenizer.ggml.tokens"] {
            MetaValue::Array(a) => a.clone(),
            _ => unreachable!(),
        };
        let expect = sha256_hex(serde_json::to_string(&arr).unwrap().as_bytes());
        assert_eq!(d.sha256, expect);
    }

    #[test]
    fn output_is_deterministic() {
        let src = tiny();
        assert_eq!(to_json(&src).unwrap(), to_json(&src).unwrap());
    }

    #[test]
    fn missing_tensor_is_not_found() {
        let h = from_json(&to_json(&tiny()).unwrap()).unwrap();
        assert_eq!(h.tensor("nope").unwrap_err().kind(), ErrorKind::NotFound);
    }

    #[test]
    fn rejects_unknown_field_and_bad_version() {
        let text = to_json(&tiny()).unwrap();
        let extra = text.replacen('{', "{\"surprise\": 1,", 1);
        assert_eq!(from_json(&extra).unwrap_err().kind(), ErrorKind::Format);
        let v2 = text.replacen("\"version\": 1", "\"version\": 2", 1);
        assert_eq!(from_json(&v2).unwrap_err().kind(), ErrorKind::Unsupported);
    }
}
