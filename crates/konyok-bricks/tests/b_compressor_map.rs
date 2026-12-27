// SPDX-License-Identifier: Apache-2.0

//! The GGUF importer's tensor-name mapping and the fail-fast slot check, on synthetic files.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{Error, GgmlType, Result, SharedBytes};
use konyok_loader::gguf::{
    GgufFile, GgufWriter, RequiredSlot, TensorNameMap, canonical_tensor_name, check_required_slots,
};
use konyok_loader::source::{Metadata, RawTensor, WeightSource};
use std::path::Path;

const FLOATS: [f32; 4] = [0., 1., 2., 3.];
fn add_tensor(writer: &mut GgufWriter, name: &str, shape: &[usize]) {
    let data: Vec<u8> = FLOATS.into_iter().flat_map(f32::to_le_bytes).collect();
    writer.tensor(name, shape, GgmlType::F32, data);
}

/// The norm tensor keeps the declared spelling, the kv tensor uses the `layers` prefix and the
/// gate tensor drops the weight-marker segment; `with_gate = false` drops the gate entirely.
fn synthetic_file(with_gate: bool) -> GgufFile {
    let mut writer = GgufWriter::new();
    add_tensor(&mut writer, "layers.0.attn_compressor_kv.weight", &[2, 2]);
    if with_gate {
        add_tensor(&mut writer, "blk.0.attn_compressor_gate", &[2, 2]);
    }
    add_tensor(&mut writer, "blk.0.attn_compressor_norm.weight", &[4]);
    let bytes = writer.to_bytes().unwrap();
    GgufFile::from_bytes(Path::new("model.gguf"), SharedBytes::from_vec(bytes)).unwrap()
}

fn compressor_slots() -> [RequiredSlot<'static>; 3] {
    [
        RequiredSlot::new("707", "gate", "blk.0.attn_compressor_gate.weight"),
        RequiredSlot::new("707", "w", "blk.0.attn_compressor_kv.weight"),
        RequiredSlot::new("707", "g", "blk.0.attn_compressor_norm.weight"),
    ]
}

#[test]
fn compressor_gate_resolves_through_the_generic_mapping() {
    let file = synthetic_file(true);
    let map = file.tensor_name_map();
    let gate = "blk.0.attn_compressor_gate";
    assert_eq!(map.resolve("blk.0.attn_compressor_gate.weight"), Some(gate));
    let kv = "layers.0.attn_compressor_kv.weight";
    assert_eq!(map.resolve("blk.0.attn_compressor_kv.weight"), Some(kv));
    assert_eq!(map.resolve("blk.1.attn_compressor_gate.weight"), None);
    assert_eq!(canonical_tensor_name("layers.7.gate.weights"), "blk.7.gate");
    let ambiguous = TensorNameMap::new(["blk.2.gate.weight", "blk.2.gate_w"]);
    assert_eq!(
        ambiguous.resolve("blk.2.gate.weight"),
        Some("blk.2.gate.weight")
    );
    assert_eq!(ambiguous.resolve("blk.2.gate"), None);
}

#[test]
fn compressor_slot_check_fails_fast_on_a_missing_slot() {
    check_required_slots(&synthetic_file(true), &compressor_slots()).unwrap();
    let error = check_required_slots(&synthetic_file(false), &compressor_slots()).unwrap_err();
    assert!(matches!(error, Error::NotFound(_)));
    let text = error.to_string();
    assert!(text.contains("707") && text.contains("gate"), "{text}");
}

/// A source that refuses every tensor read: the check must answer from names alone.
#[derive(Debug)]
struct NamesOnly(Vec<String>, Metadata);

impl WeightSource for NamesOnly {
    fn format(&self) -> &'static str {
        "names"
    }
    fn path(&self) -> &Path {
        Path::new("model.gguf")
    }
    fn metadata(&self) -> &Metadata {
        &self.1
    }
    fn tensor_names(&self) -> Vec<String> {
        self.0.clone()
    }
    fn tensor(&self, _name: &str) -> Result<RawTensor> {
        Err(Error::NotFound("tensor bytes streamed".into()))
    }
    fn weights_sha256(&self) -> Result<String> {
        Ok(String::new())
    }
}

#[test]
fn compressor_slot_check_reads_names_only() {
    let source = NamesOnly(synthetic_file(true).tensor_names(), Metadata::default());
    check_required_slots(&source, &compressor_slots()).unwrap();
}
