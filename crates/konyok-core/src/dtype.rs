// SPDX-License-Identifier: Apache-2.0

//! Element and storage types.
//!
//! [`DType`] is the *logical* type of a stored tensor: either a plain element type or a block-quantised
//! format identified by its quant-format plugin id. [`GgmlType`] is the on-disk GGUF type id; the
//! mapping GGUF id -> quant plugin lives in the `konyok-quant` registry (each format declares its
//! `ggml_type`), so new formats need no change here.

use serde::{Deserialize, Serialize};

/// The GGUF/ggml tensor type id as stored on disk (`ggml_type` in ggml.h).
///
/// Known ids used by M1 (llama.cpp-hh `ggml/include/ggml.h`): F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30,
/// Q2_0 = 42 (upstream, group 64). Vendor ids (Prism PQ2_0 = 142) are declared by their plugin crates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GgmlType(pub u32);

impl GgmlType {
    pub const F32: GgmlType = GgmlType(0);
    pub const F16: GgmlType = GgmlType(1);
    pub const Q8_0: GgmlType = GgmlType(8);
    pub const BF16: GgmlType = GgmlType(30);
    pub const Q2_0: GgmlType = GgmlType(42);
}

/// Logical storage type of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    F32,
    F16,
    BF16,
    I32,
    I64,
    U8,
    U32,
    Bool,
    /// A block-quantised format, by `konyok-quant` plugin id (`"q8_0"`, `"q2_0"`, `"pq2_0"`).
    Quant(QuantId),
}

/// A quant-format plugin id stored inline (Copy, at most 15 ASCII bytes).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuantId {
    len: u8,
    bytes: [u8; 15],
}

impl QuantId {
    /// `None` when `id` is longer than 15 bytes or not ASCII.
    pub const fn new(id: &str) -> Option<QuantId> {
        let b = id.as_bytes();
        if b.len() > 15 || !id.is_ascii() {
            return None;
        }
        let mut bytes = [0u8; 15];
        let mut i = 0;
        while i < b.len() {
            bytes[i] = b[i];
            i += 1;
        }
        Some(QuantId {
            len: b.len() as u8,
            bytes,
        })
    }

    pub fn as_str(&self) -> &str {
        let n = (self.len as usize).min(15);
        std::str::from_utf8(&self.bytes[..n]).unwrap_or("")
    }
}

impl std::fmt::Debug for QuantId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_str())
    }
}

impl Serialize for QuantId {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for QuantId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        QuantId::new(&s).ok_or_else(|| serde::de::Error::custom(format!("bad quant id {s:?}")))
    }
}

impl DType {
    /// `DType::Quant` from a plugin id; `None` if the id is not a valid [`QuantId`].
    pub const fn quant(id: &str) -> Option<DType> {
        match QuantId::new(id) {
            Some(q) => Some(DType::Quant(q)),
            None => None,
        }
    }
}

impl DType {
    /// Bytes per element for plain types; `None` for quantised formats (ask the quant plugin).
    pub const fn element_size(self) -> Option<usize> {
        match self {
            DType::F32 | DType::I32 | DType::U32 => Some(4),
            DType::F16 | DType::BF16 => Some(2),
            DType::I64 => Some(8),
            DType::U8 | DType::Bool => Some(1),
            DType::Quant(_) => None,
        }
    }

    /// True for block-quantised formats.
    pub const fn is_quantized(self) -> bool {
        matches!(self, DType::Quant(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(DType::F16.element_size(), Some(2));
        let q = DType::quant("q2_0").unwrap();
        assert_eq!(q.element_size(), None);
        assert!(q.is_quantized());
        assert!(DType::quant("a-very-long-quant-name").is_none());
        let j = serde_json::to_string(&q).unwrap();
        assert_eq!(j, r#"{"quant":"q2_0"}"#);
        assert_eq!(serde_json::from_str::<DType>(&j).unwrap(), q);
    }
}
