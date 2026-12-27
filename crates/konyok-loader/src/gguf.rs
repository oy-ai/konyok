// SPDX-License-Identifier: Apache-2.0

//! GGUF reader (v2/v3, little-endian) and writer.
//!
//! Format (ggml `docs/gguf.md`, `ggml/src/gguf.cpp`): magic `GGUF`, u32 version, u64 n_tensors,
//! u64 n_kv; KV pairs (string key, u32 type, value; arrays carry u32 elem type + u64 len); tensor
//! infos (name, u32 n_dims, u64 ne[n_dims], u32 ggml_type, u64 offset); data section aligned to
//! `general.alignment` (default 32). Strings are u64 length + UTF-8 bytes.
//!
//! Every count, length and offset is untrusted: it is checked against the bytes that remain before
//! anything is allocated or sliced, so a truncated or corrupted file is an `Err`, never a panic or an
//! out-of-memory abort. The checks mirror ggml's own loader (`gguf_init_from_file_impl`): duplicate
//! keys or tensor names, `n_dims > 4`, element-count overflow, a row size that is not a multiple of
//! the block size, misaligned offsets and tensors that are not laid out back to back (padded to the
//! alignment) are all rejected. Tensor types are resolved through the `konyok-quant` registry, so a
//! vendor format registered by a plugin (Prism PQ2_0, type 142) is read like any other; a type no
//! plugin knows is listed but [`WeightSource::tensor`] refuses it.
//!
//! [`GgufWriter`] writes the same format (tiny test models in `konyok-testkit`, adapter export).

use crate::mmap::map_file;
use crate::source::{
    FormatReader, FormatRegistry, MetaValue, Metadata, Place, RawTensor, WeightSource,
    indexed_source_methods,
};
use konyok_core::{DType, Error, GgmlType, Plugin, Result, SharedBytes, register};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// GGUF magic bytes.
pub const MAGIC: &[u8; 4] = b"GGUF";
/// Default data alignment when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// ggml's `GGML_MAX_DIMS`.
pub const MAX_DIMS: usize = 4;
/// Longest metadata key accepted (ggml: 64 KiB).
pub const MAX_KEY_LEN: usize = 64 * 1024;
/// Longest tensor name accepted. ggml's `GGML_MAX_NAME` is 64 (names must be shorter); we allow
/// a little more so files written by other tools still open, but a name can never be huge.
pub const MAX_TENSOR_NAME_LEN: usize = 256;
/// Most tensors a file may declare (real models have a few thousand).
pub const MAX_TENSORS: usize = 1 << 20;
/// Most metadata keys a file may declare.
pub const MAX_KV: usize = 1 << 20;
/// Most elements in one metadata array (the largest real arrays are tokenizer vocabularies and
/// merge lists, ~1M entries).
pub const MAX_ARRAY_ELEMS: usize = 16 << 20;
/// Upper bound on the in-memory size of all parsed metadata. Every value is charged
/// `size_of::<MetaValue>()` plus its string bytes *before* it is allocated, so a file of 1-byte
/// array elements cannot inflate 32x into an out-of-memory abort.
pub const MAX_METADATA_BYTES: usize = 512 << 20;

/// An untrusted name (key, tensor name) for an error message: at most 64 characters, with control
/// characters and quotes escaped, so a hostile file cannot inject newlines or ANSI escapes into logs.
pub fn escape_name(s: &str) -> String {
    const MAX: usize = 64;
    let mut out = String::from("\"");
    for (i, c) in s.chars().enumerate() {
        if i == MAX {
            out.push_str("...");
            break;
        }
        out.extend(c.escape_debug());
    }
    out.push('"');
    out
}

/// A GGUF value type (`enum gguf_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    Str,
    Array,
    U64,
    I64,
    F64,
}

impl GgufType {
    /// From the on-disk id.
    pub fn from_u32(v: u32) -> Option<GgufType> {
        Some(match v {
            0 => GgufType::U8,
            1 => GgufType::I8,
            2 => GgufType::U16,
            3 => GgufType::I16,
            4 => GgufType::U32,
            5 => GgufType::I32,
            6 => GgufType::F32,
            7 => GgufType::Bool,
            8 => GgufType::Str,
            9 => GgufType::Array,
            10 => GgufType::U64,
            11 => GgufType::I64,
            12 => GgufType::F64,
            _ => return None,
        })
    }

    /// The on-disk id.
    pub fn as_u32(self) -> u32 {
        match self {
            GgufType::U8 => 0,
            GgufType::I8 => 1,
            GgufType::U16 => 2,
            GgufType::I16 => 3,
            GgufType::U32 => 4,
            GgufType::I32 => 5,
            GgufType::F32 => 6,
            GgufType::Bool => 7,
            GgufType::Str => 8,
            GgufType::Array => 9,
            GgufType::U64 => 10,
            GgufType::I64 => 11,
            GgufType::F64 => 12,
        }
    }

    /// Smallest encoded size of one value (strings: the u64 length; arrays: type + length).
    fn min_size(self) -> usize {
        match self {
            GgufType::U8 | GgufType::I8 | GgufType::Bool => 1,
            GgufType::U16 | GgufType::I16 => 2,
            GgufType::U32 | GgufType::I32 | GgufType::F32 => 4,
            GgufType::U64 | GgufType::I64 | GgufType::F64 | GgufType::Str => 8,
            GgufType::Array => 12,
        }
    }
}

/// The type of one metadata key as stored (arrays also record their element type).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvType {
    pub ty: GgufType,
    pub elem: Option<GgufType>,
}

/// One tensor-info record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    /// ggml order: `ne[0]` is the fastest (row) dimension.
    pub ne: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Offset relative to the start of the data section.
    pub offset: u64,
    /// Bytes of the tensor data, when the type is known to the quant registry or is a plain
    /// integer/float type.
    pub n_bytes: Option<u64>,
}

impl GgufTensorInfo {
    /// Row-major shape (`ne` reversed). The parser guarantees every dimension is >= 1 and that
    /// their product fits in an `i64`, so any sub-product fits too.
    pub fn shape(&self) -> Vec<usize> {
        self.ne
            .iter()
            .rev()
            .map(|&d| usize::try_from(d).unwrap_or(usize::MAX))
            .collect()
    }
}

/// A plain (non-block) ggml type outside the quant registry: (dtype, element bytes). The ids are
/// I8 24, I16 25, I32 26, I64 27 and F64 28; I8, I16 and F64 have no [`DType`].
fn plain_int_type(t: GgmlType) -> Option<(Option<DType>, u64)> {
    match t.0 {
        24 => Some((None, 1)),
        25 => Some((None, 2)),
        26 => Some((Some(DType::I32), 4)),
        27 => Some((Some(DType::I64), 8)),
        28 => Some((None, 8)),
        _ => None,
    }
}

/// (block elements, block bytes, dtype) of a ggml type, if any plugin knows it.
fn type_layout(t: GgmlType) -> Option<(u64, u64, Option<DType>)> {
    if let Some((dt, b)) = plain_int_type(t) {
        return Some((1, b, dt));
    }
    let f = konyok_quant::format_for_ggml(t).ok()?;
    let dt = match t {
        GgmlType::F32 => DType::F32,
        GgmlType::F16 => DType::F16,
        GgmlType::BF16 => DType::BF16,
        _ => DType::quant(f.id())?,
    };
    Some((f.block_elems() as u64, f.block_bytes() as u64, Some(dt)))
}

/// Bounds-checked little-endian reader over the header.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
    /// Bytes of in-memory metadata still allowed ([`MAX_METADATA_BYTES`]).
    budget: usize,
}

impl<'a> Cursor<'a> {
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                Error::Format(format!(
                    "truncated reading {what} at byte {} (need {n}, have {})",
                    self.pos,
                    self.remaining()
                ))
            })?;
        let s = self.buf.get(self.pos..end).unwrap_or(&[]);
        self.pos = end;
        Ok(s)
    }

    fn arr<const N: usize>(&mut self, what: &str) -> Result<[u8; N]> {
        let s = self.take(N, what)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr(what)?))
    }

    fn u64(&mut self, what: &str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr(what)?))
    }

    /// A count that will drive an allocation: at least `min_each` bytes per element must remain.
    fn count(&mut self, min_each: usize, what: &str) -> Result<usize> {
        let n = self.u64(what)?;
        let n = usize::try_from(n).map_err(|_| Error::Format(format!("{what} {n} too large")))?;
        if n.saturating_mul(min_each.max(1)) > self.remaining() {
            return Err(Error::Format(format!(
                "{what} {n} exceeds the {} bytes left in the header",
                self.remaining()
            )));
        }
        Ok(n)
    }

    /// Charge `n` bytes of in-memory metadata against the budget.
    fn charge(&mut self, n: usize, what: &str) -> Result<()> {
        self.budget = self.budget.checked_sub(n).ok_or_else(|| {
            Error::Format(format!(
                "{what}: metadata exceeds the {MAX_METADATA_BYTES}-byte limit"
            ))
        })?;
        Ok(())
    }

    fn string(&mut self, what: &str) -> Result<String> {
        self.string_max(usize::MAX, what)
    }

    /// A string of at most `max` bytes. The borrowed bytes are validated, then copied (the same
    /// result as `String::from_utf8` on a copy): validating a fresh copy of symbolic length would
    /// make the Kani proofs intractable.
    fn string_max(&mut self, max: usize, what: &str) -> Result<String> {
        let n = self.count(1, what)?;
        if n > max {
            return Err(Error::Format(format!(
                "{what}: length {n} exceeds the limit of {max}"
            )));
        }
        let b = self.take(n, what)?;
        std::str::from_utf8(b)
            .map(str::to_owned)
            .map_err(|_| Error::Format(format!("{what} is not valid UTF-8")))
    }

    fn scalar(&mut self, ty: GgufType, what: &str) -> Result<MetaValue> {
        Ok(match ty {
            GgufType::U8 => MetaValue::UInt(u64::from(self.arr::<1>(what)?[0])),
            GgufType::I8 => MetaValue::Int(i64::from(i8::from_le_bytes(self.arr(what)?))),
            GgufType::U16 => MetaValue::UInt(u64::from(u16::from_le_bytes(self.arr(what)?))),
            GgufType::I16 => MetaValue::Int(i64::from(i16::from_le_bytes(self.arr(what)?))),
            GgufType::U32 => MetaValue::UInt(u64::from(self.u32(what)?)),
            GgufType::I32 => MetaValue::Int(i64::from(i32::from_le_bytes(self.arr(what)?))),
            GgufType::F32 => MetaValue::Float(f64::from(f32::from_le_bytes(self.arr(what)?))),
            GgufType::Bool => match self.arr::<1>(what)?[0] {
                0 => MetaValue::Bool(false),
                1 => MetaValue::Bool(true),
                v => return Err(Error::Format(format!("{what}: bool byte {v}"))),
            },
            GgufType::Str => {
                let s = self.string(what)?;
                self.charge(s.len(), what)?;
                MetaValue::Str(s)
            }
            GgufType::U64 => MetaValue::UInt(self.u64(what)?),
            GgufType::I64 => MetaValue::Int(i64::from_le_bytes(self.arr(what)?)),
            GgufType::F64 => MetaValue::Float(f64::from_le_bytes(self.arr(what)?)),
            GgufType::Array => {
                return Err(Error::Format(format!(
                    "{what}: nested arrays are not supported"
                )));
            }
        })
    }

    fn value(&mut self, ty: GgufType, what: &str) -> Result<(MetaValue, KvType)> {
        if ty != GgufType::Array {
            return Ok((self.scalar(ty, what)?, KvType { ty, elem: None }));
        }
        let et = self.u32(what)?;
        let elem = GgufType::from_u32(et)
            .ok_or_else(|| Error::Format(format!("{what}: unknown array element type {et}")))?;
        if elem == GgufType::Array {
            return Err(Error::Format(format!(
                "{what}: nested arrays are not supported"
            )));
        }
        let n = self.count(elem.min_size(), what)?;
        if n > MAX_ARRAY_ELEMS {
            return Err(Error::Format(format!(
                "{what}: array of {n} elements exceeds the limit of {MAX_ARRAY_ELEMS}"
            )));
        }
        self.charge(n.saturating_mul(size_of::<MetaValue>()), what)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.scalar(elem, what)?);
        }
        Ok((
            MetaValue::Array(v),
            KvType {
                ty,
                elem: Some(elem),
            },
        ))
    }
}

/// A parsed GGUF file (header parsed eagerly, data zero-copy).
pub struct GgufFile {
    path: PathBuf,
    bytes: SharedBytes,
    version: u32,
    metadata: Metadata,
    kv_types: BTreeMap<String, KvType>,
    tensors: BTreeMap<String, GgufTensorInfo>,
    alignment: u64,
    data_offset: usize,
    sha256: OnceLock<String>,
    name_map: OnceLock<TensorNameMap>,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("path", &self.path)
            .field("version", &self.version)
            .field("n_kv", &self.metadata.0.len())
            .field("n_tensors", &self.tensors.len())
            .finish()
    }
}

impl GgufFile {
    /// Map and parse `path`.
    pub fn open(path: &Path) -> Result<GgufFile> {
        let bytes = map_file(path)?;
        Self::from_bytes(path, bytes)
    }

    /// Parse an in-memory image (`path` is only used in messages and by [`WeightSource::path`]).
    pub fn from_bytes(path: &Path, bytes: SharedBytes) -> Result<GgufFile> {
        Self::parse(path, bytes)
            .map_err(|e| Error::Format(format!("gguf {}: {}", path.display(), strip_kind(&e))))
    }

    /// Parse a mapped file. A metadata-only file (the first shard of a split model) may end right
    /// after its header, before the padding to the data section.
    fn parse(path: &Path, bytes: SharedBytes) -> Result<GgufFile> {
        let buf = bytes.as_slice();
        let mut c = Cursor {
            buf,
            pos: 0,
            budget: MAX_METADATA_BYTES,
        };
        let (version, n_tensors, n_kv) = header(&mut c)?;

        let mut metadata = Metadata::default();
        let mut kv_types = BTreeMap::new();
        for i in 0..n_kv {
            let key = c.string_max(MAX_KEY_LEN, &format!("key #{i}"))?;
            c.charge(key.len().saturating_add(size_of::<MetaValue>()), "metadata")?;
            let kname = format!("key {}", escape_name(&key));
            let t = c.u32(&kname)?;
            let ty = GgufType::from_u32(t)
                .ok_or_else(|| Error::Format(format!("{kname}: unknown value type {t}")))?;
            let (v, kt) = c.value(ty, &kname)?;
            if metadata.0.insert(key.clone(), v).is_some() {
                return Err(Error::Format(format!("duplicate {kname}")));
            }
            kv_types.insert(key, kt);
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(v) => {
                let a = match (v, kv_types.get("general.alignment").map(|k| k.ty)) {
                    (MetaValue::UInt(a), Some(GgufType::U32)) => *a,
                    _ => return Err(Error::Format("general.alignment must be a u32".into())),
                };
                if a == 0 || !a.is_power_of_two() {
                    return Err(Error::Format(format!(
                        "general.alignment {a} is not a power of two"
                    )));
                }
                a
            }
        };

        let mut infos: Vec<GgufTensorInfo> = Vec::with_capacity(n_tensors);
        let mut seen = BTreeMap::new();
        for i in 0..n_tensors {
            let t = tensor_info(&mut c, i)?;
            if seen.insert(t.name.clone(), i).is_some() {
                return Err(Error::Format(format!(
                    "duplicate tensor {}",
                    escape_name(&t.name)
                )));
            }
            infos.push(t);
        }

        let header_end = c.pos as u64;
        let data_offset = header_end
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| Error::Format("data offset overflows".into()))?;
        let data_len = match (buf.len() as u64).checked_sub(data_offset) {
            Some(n) => n,
            None if infos.is_empty() => 0,
            None => {
                return Err(Error::Format(format!(
                    "file of {} bytes ends before the data section at {data_offset}",
                    buf.len()
                )));
            }
        };

        check_layout(&infos, alignment, data_len)?;

        let data_offset = usize::try_from(data_offset)
            .map_err(|_| Error::Format("data offset too large".into()))?;
        Ok(GgufFile {
            path: path.to_path_buf(),
            bytes,
            version,
            metadata,
            kv_types,
            tensors: infos.into_iter().map(|t| (t.name.clone(), t)).collect(),
            alignment,
            data_offset,
            sha256: OnceLock::new(),
            name_map: OnceLock::new(),
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Byte offset of the data section in the file.
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// The stored type of a metadata key.
    pub fn kv_type(&self, key: &str) -> Option<KvType> {
        self.kv_types.get(key).copied()
    }

    /// Every tensor-info record, by name.
    pub fn tensor_infos(&self) -> &BTreeMap<String, GgufTensorInfo> {
        &self.tensors
    }

    /// The generic tensor-name mapping of this file ([`TensorNameMap`]).
    pub fn tensor_name_map(&self) -> &TensorNameMap {
        self.name_map
            .get_or_init(|| TensorNameMap::new(self.tensors.keys().cloned()))
    }
}

/// The canonical form of a tensor name: the layer prefix segment (`layers` is `blk`) and the
/// weight marker (`weight`, `weights`, `w`, trailing segment or `_`-joined suffix) are
/// normalized, uniformly for every name.
pub fn canonical_tensor_name(name: &str) -> String {
    let mut parts: Vec<&str> = name.split('.').collect();
    if parts.first() == Some(&"layers") {
        parts[0] = "blk";
    }
    let last = parts.last().copied();
    if parts.len() > 1 && matches!(last, Some("weight") | Some("weights") | Some("w")) {
        parts.pop();
    }
    let joined = parts.join(".");
    for marker in ["_weights", "_weight", "_w"] {
        if let Some(stripped) = joined.strip_suffix(marker) {
            return stripped.to_string();
        }
    }
    joined
}

/// Resolves declared tensor names against the names one source holds ([`canonical_tensor_name`]).
#[derive(Debug, Clone)]
pub struct TensorNameMap {
    names: BTreeSet<String>,
    by_canonical: BTreeMap<String, Vec<String>>,
}

impl TensorNameMap {
    /// Index the tensor names of one source.
    pub fn new(names: impl IntoIterator<Item = impl AsRef<str>>) -> Self {
        let names: BTreeSet<String> = names
            .into_iter()
            .map(|name| name.as_ref().to_string())
            .collect();
        let mut by_canonical: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for name in &names {
            by_canonical
                .entry(canonical_tensor_name(name))
                .or_default()
                .push(name.clone());
        }
        Self {
            names,
            by_canonical,
        }
    }

    /// The name the source holds for `declared`: the exact name first, else the unique match.
    pub fn resolve(&self, declared: &str) -> Option<&str> {
        if let Some(name) = self.names.get(declared) {
            return Some(name);
        }
        let hits = self.by_canonical.get(&canonical_tensor_name(declared));
        match hits.map(Vec::as_slice) {
            Some([one]) => Some(one.as_str()),
            _ => None,
        }
    }
}

/// One weight slot a model requires: the node that reads it, the slot and the declared tensor.
#[derive(Debug, Clone, Copy)]
pub struct RequiredSlot<'a> {
    pub node: &'a str,
    pub slot: &'a str,
    pub tensor: &'a str,
}

impl<'a> RequiredSlot<'a> {
    pub const fn new(node: &'a str, slot: &'a str, tensor: &'a str) -> Self {
        Self { node, slot, tensor }
    }
}

/// Fail fast before any weight byte is streamed: every required slot must resolve to a tensor of
/// `src`; the first miss aborts with an error naming the node and the slot. Only names are read.
pub fn check_required_slots(src: &dyn WeightSource, required: &[RequiredSlot<'_>]) -> Result<()> {
    let map = TensorNameMap::new(src.tensor_names());
    for entry in required {
        if map.resolve(entry.tensor).is_none() {
            return Err(Error::NotFound(format!(
                "node {}: no weight slot {:?}: tensor {:?} is not in {}",
                entry.node,
                entry.slot,
                entry.tensor,
                src.path().display()
            )));
        }
    }
    Ok(())
}

/// The fixed header: magic, version (2 or 3) and the two counts, each checked against the bytes
/// left and its limit before anything is allocated. Returns (version, n_tensors, n_kv).
///
/// The counts are bounded by the smallest record: a tensor info takes at least 32 bytes (name
/// length 8, `n_dims` 4, one dimension 8, type 4, offset 8) and a KV at least 13 (key length 8, type
/// 4, a one-byte value).
fn header(c: &mut Cursor<'_>) -> Result<(u32, usize, usize)> {
    if c.take(4, "magic")? != MAGIC {
        return Err(Error::Format("not a GGUF file (bad magic)".into()));
    }
    let version = c.u32("version")?;
    if version != 2 && version != 3 {
        return Err(Error::Format(format!(
            "GGUF version {version} (supported: 2, 3; a byte-swapped version means big-endian)"
        )));
    }
    let n_tensors = c.count(32, "tensor count")?;
    if n_tensors > MAX_TENSORS {
        return Err(Error::Format(format!(
            "tensor count {n_tensors} exceeds the limit of {MAX_TENSORS}"
        )));
    }
    let n_kv = c.count(13, "kv count")?;
    if n_kv > MAX_KV {
        return Err(Error::Format(format!(
            "kv count {n_kv} exceeds the limit of {MAX_KV}"
        )));
    }
    Ok((version, n_tensors, n_kv))
}

/// One tensor-info record at the cursor (`i` only names it in messages): `n_dims` in 1..=4, every
/// dimension in 1..=i64::MAX, their product <= i64::MAX, the row a whole number of blocks and the
/// byte size representable.
///
/// A zero dimension is refused: it would let the others be anything up to i64::MAX with a 0-byte
/// payload, and a consumer multiplying a subset of them would overflow. ggml accepts empty tensors,
/// but no model weight is one.
///
/// The engine-private MXFP8 type is refused: no matmul kernel serves it, so a file that names it
/// would run on the host reference path.
fn tensor_info(c: &mut Cursor<'_>, i: usize) -> Result<GgufTensorInfo> {
    let name = c.string_max(MAX_TENSOR_NAME_LEN, &format!("tensor name #{i}"))?;
    let tname = format!("tensor {}", escape_name(&name));
    let n_dims = c.u32(&tname)? as usize;
    if n_dims == 0 || n_dims > MAX_DIMS {
        return Err(Error::Format(format!("{tname}: n_dims {n_dims}")));
    }
    let mut ne = Vec::with_capacity(n_dims);
    let mut n_elems: u64 = 1;
    for _ in 0..n_dims {
        let d = c.u64(&tname)?;
        if d == 0 || d > i64::MAX as u64 {
            return Err(Error::Format(format!("{tname}: dimension {d}")));
        }
        n_elems = n_elems
            .checked_mul(d)
            .filter(|&n| n <= i64::MAX as u64)
            .ok_or_else(|| Error::Format(format!("{tname}: element count overflows")))?;
        ne.push(d);
    }
    let ggml_type = GgmlType(c.u32(&tname)?);
    if ggml_type == konyok_quant::mxfp8::GGML_TYPE {
        return Err(Error::Unsupported(format!(
            "{tname}: type {} (mxfp8) cannot be loaded from a file: the engine has no kernel for it yet",
            ggml_type.0
        )));
    }
    let offset = c.u64(&tname)?;
    let n_bytes = match type_layout(ggml_type) {
        None => None,
        Some((be, bb, _)) => {
            if ne[0] % be != 0 {
                return Err(Error::Format(format!(
                    "{tname}: row of {} values is not a multiple of the type-{} block size {be}",
                    ne[0], ggml_type.0
                )));
            }
            Some(
                (n_elems / be)
                    .checked_mul(bb)
                    .ok_or_else(|| Error::Format(format!("{tname}: byte size overflows")))?,
            )
        }
    };
    Ok(GgufTensorInfo {
        name,
        ne,
        ggml_type,
        offset,
        n_bytes,
    })
}

/// The data-section layout: every tensor aligned, inside the `data_len` bytes of the section,
/// and laid out as ggml requires.
///
/// ggml requires tensors back to back in info order, each padded to the alignment. After a tensor
/// of a type this build does not know (size unknown) the exact position of the next one cannot be
/// predicted, but offsets must still increase strictly (every dimension is >= 1, so such a tensor
/// occupies at least its first byte): no two tensors can start at the same byte and no known tensor
/// can overlap the one before it.
fn check_layout(infos: &[GgufTensorInfo], alignment: u64, data_len: u64) -> Result<()> {
    let mut expect: Option<u64> = Some(0);
    let mut min_next: u64 = 0;
    for t in infos {
        let tname = format!("tensor {}", escape_name(&t.name));
        if t.offset % alignment != 0 {
            return Err(Error::Format(format!(
                "{tname}: offset {} not aligned to {alignment}",
                t.offset
            )));
        }
        if let Some(e) = expect
            && t.offset != e
        {
            return Err(Error::Format(format!(
                "{tname}: offset {}, expected {e} (tensors must be contiguous)",
                t.offset
            )));
        }
        if t.offset < min_next {
            return Err(Error::Format(format!(
                "{tname}: offset {} overlaps the previous tensor (next free offset {min_next})",
                t.offset
            )));
        }
        match t.n_bytes {
            Some(n) => {
                let end = t
                    .offset
                    .checked_add(n)
                    .filter(|&e| e <= data_len)
                    .ok_or_else(|| {
                        Error::Format(format!(
                            "{tname}: {n} bytes at offset {} overrun the {data_len}-byte data section",
                            t.offset
                        ))
                    })?;
                let next = end
                    .checked_next_multiple_of(alignment)
                    .ok_or_else(|| Error::Format("data offset overflows".into()))?;
                expect = expect.map(|_| next);
                min_next = next;
            }
            None => {
                if t.offset >= data_len {
                    return Err(Error::Format(format!(
                        "{tname}: offset {} outside the data section",
                        t.offset
                    )));
                }
                expect = None;
                min_next = t.offset.saturating_add(alignment);
            }
        }
    }
    Ok(())
}

/// `Error`'s message without its "format error: " prefix (we re-wrap with the path).
fn strip_kind(e: &Error) -> String {
    match e {
        Error::Format(m) => m.clone(),
        other => other.to_string(),
    }
}

impl WeightSource for GgufFile {
    fn format(&self) -> &'static str {
        "gguf"
    }

    indexed_source_methods!();

    fn tensor(&self, name: &str) -> Result<RawTensor> {
        let t = self.tensors.get(name).ok_or_else(|| {
            Error::NotFound(format!("tensor {name:?} in {}", self.path.display()))
        })?;
        let Some((_, _, Some(dtype))) = t.n_bytes.and(type_layout(t.ggml_type)) else {
            return Err(Error::Unsupported(format!(
                "tensor {name:?}: GGUF type {} has no dtype in this build",
                t.ggml_type.0
            )));
        };
        let p = self.place(name)?;
        let start = usize::try_from(p.offset)
            .map_err(|_| Error::Format(format!("tensor {name:?}: offset overflows")))?;
        let end = usize::try_from(p.len)
            .ok()
            .and_then(|l| start.checked_add(l))
            .ok_or_else(|| Error::Format(format!("tensor {name:?}: end overflows")))?;
        Ok(RawTensor {
            name: name.to_string(),
            dtype,
            ggml_type: Some(t.ggml_type),
            shape: t.shape(),
            bytes: self.bytes.slice(start..end)?,
        })
    }

    /// Hashes the file itself (the same bytes as the mapping, see [`crate::source::sha256_file`])
    /// when the file is what was mapped; a source made `from_bytes` may name another path.
    fn weights_sha256(&self) -> Result<String> {
        Ok(self
            .sha256
            .get_or_init(|| {
                let whole =
                    std::fs::metadata(&self.path).is_ok_and(|m| m.len() == self.bytes.len() as u64);
                whole
                    .then(|| crate::source::sha256_file(&self.path).ok())
                    .flatten()
                    .unwrap_or_else(|| crate::source::sha256_hex(self.bytes.as_slice()))
            })
            .clone())
    }

    fn place(&self, name: &str) -> Result<Place> {
        let t = self.tensors.get(name).ok_or_else(|| {
            Error::NotFound(format!("tensor {name:?} in {}", self.path.display()))
        })?;
        let len = t.n_bytes.ok_or_else(|| {
            Error::Unsupported(format!(
                "tensor {name:?}: GGUF type {} has no size",
                t.ggml_type.0
            ))
        })?;
        let offset = (self.data_offset as u64)
            .checked_add(t.offset)
            .ok_or_else(|| Error::Format(format!("tensor {name:?}: offset overflows")))?;
        Ok(Place {
            file: 0,
            offset,
            len,
        })
    }

    fn file_bytes(&self, file: usize) -> Result<SharedBytes> {
        match file {
            0 => Ok(self.bytes.clone()),
            _ => Err(Error::NotFound(format!(
                "file {file} of {}",
                self.path.display()
            ))),
        }
    }
}

/// The GGUF reader plugin.
#[derive(Debug)]
pub struct GgufReader;

impl Plugin for GgufReader {
    fn id(&self) -> &'static str {
        "gguf"
    }
    fn description(&self) -> &'static str {
        "GGUF v2/v3 (mmap, zero-copy)"
    }
}

impl FormatReader for GgufReader {
    fn can_open(&self, path: &Path) -> bool {
        let mut magic = [0u8; 4];
        path.is_file()
            && std::fs::File::open(path)
                .and_then(|mut f| f.read_exact(&mut magic))
                .is_ok()
            && &magic == MAGIC
            && !crate::shards::claims(path)
    }

    fn open(&self, path: &Path) -> Result<Box<dyn WeightSource>> {
        Ok(Box::new(GgufFile::open(path)?))
    }
}

register!(FormatRegistry, GgufReader);

/// A typed GGUF value for [`GgufWriter`].
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// Element type + elements (all of that type; nested arrays are not allowed).
    Array(GgufType, Vec<GgufValue>),
}

impl GgufValue {
    fn ty(&self) -> GgufType {
        match self {
            GgufValue::U8(_) => GgufType::U8,
            GgufValue::I8(_) => GgufType::I8,
            GgufValue::U16(_) => GgufType::U16,
            GgufValue::I16(_) => GgufType::I16,
            GgufValue::U32(_) => GgufType::U32,
            GgufValue::I32(_) => GgufType::I32,
            GgufValue::F32(_) => GgufType::F32,
            GgufValue::Bool(_) => GgufType::Bool,
            GgufValue::Str(_) => GgufType::Str,
            GgufValue::U64(_) => GgufType::U64,
            GgufValue::I64(_) => GgufType::I64,
            GgufValue::F64(_) => GgufType::F64,
            GgufValue::Array(..) => GgufType::Array,
        }
    }

    /// An array of strings.
    pub fn strs<S: AsRef<str>>(v: &[S]) -> GgufValue {
        GgufValue::Array(
            GgufType::Str,
            v.iter()
                .map(|s| GgufValue::Str(s.as_ref().to_string()))
                .collect(),
        )
    }

    /// An array of i32.
    pub fn i32s(v: &[i32]) -> GgufValue {
        GgufValue::Array(
            GgufType::I32,
            v.iter().map(|&x| GgufValue::I32(x)).collect(),
        )
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::Str(s) => put_str(out, s),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Array(et, items) => {
            if *et == GgufType::Array {
                return Err(Error::InvalidInput("nested GGUF arrays".into()));
            }
            out.extend_from_slice(&et.as_u32().to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                if it.ty() != *et {
                    return Err(Error::InvalidInput(format!(
                        "GGUF array of {et:?} holds a {:?}",
                        it.ty()
                    )));
                }
                put_value(out, it)?;
            }
        }
    }
    Ok(())
}

/// One tensor queued in a [`GgufWriter`].
#[derive(Debug, Clone)]
struct PendingTensor {
    name: String,
    ne: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
    /// Offset written instead of the computed one (hostile-file tests).
    offset: Option<u64>,
}

/// Builds a GGUF v3 image in memory.
#[derive(Debug, Clone, Default)]
pub struct GgufWriter {
    kv: Vec<(String, GgufValue)>,
    tensors: Vec<PendingTensor>,
}

impl GgufWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a metadata key (keys keep insertion order; duplicates are an error at [`Self::to_bytes`]).
    pub fn kv(&mut self, key: &str, v: GgufValue) -> &mut Self {
        self.kv.push((key.to_string(), v));
        self
    }

    /// Add a tensor. `shape` is row-major (slowest first, as in [`RawTensor::shape`]); `data` must
    /// be the encoded bytes for `ty`.
    pub fn tensor(
        &mut self,
        name: &str,
        shape: &[usize],
        ty: GgmlType,
        data: Vec<u8>,
    ) -> &mut Self {
        self.tensors.push(PendingTensor {
            name: name.to_string(),
            ne: shape.iter().rev().map(|&d| d as u64).collect(),
            ty,
            data,
            offset: None,
        });
        self
    }

    /// Add a tensor-info record exactly as given: `ne` in ggml order (fastest first) and a fixed
    /// `offset`, with no data. Nothing is checked, so this writes files the reader must reject or
    /// survive (security regression tests, fuzz seeds). The data section still holds the data of
    /// the ordinary tensors at their computed offsets.
    pub fn raw_tensor_info(
        &mut self,
        name: &str,
        ne: &[u64],
        ty: GgmlType,
        offset: u64,
    ) -> &mut Self {
        self.tensors.push(PendingTensor {
            name: name.to_string(),
            ne: ne.to_vec(),
            ty,
            data: Vec::new(),
            offset: Some(offset),
        });
        self
    }

    fn alignment(&self) -> Result<u64> {
        for (k, v) in &self.kv {
            if k == "general.alignment" {
                return match v {
                    GgufValue::U32(a) if *a > 0 && a.is_power_of_two() => Ok(u64::from(*a)),
                    _ => Err(Error::InvalidInput(
                        "general.alignment must be a power-of-two u32".into(),
                    )),
                };
            }
        }
        Ok(DEFAULT_ALIGNMENT)
    }

    /// The file image.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let align = self.alignment()?;
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        let mut keys = std::collections::BTreeSet::new();
        for (k, v) in &self.kv {
            if !keys.insert(k) {
                return Err(Error::InvalidInput(format!("duplicate GGUF key {k:?}")));
            }
            put_str(&mut out, k);
            out.extend_from_slice(&v.ty().as_u32().to_le_bytes());
            put_value(&mut out, v)?;
        }
        let mut offset = 0u64;
        for t in &self.tensors {
            put_str(&mut out, &t.name);
            out.extend_from_slice(&(t.ne.len() as u32).to_le_bytes());
            for d in &t.ne {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ty.0.to_le_bytes());
            match t.offset {
                Some(o) => out.extend_from_slice(&o.to_le_bytes()),
                None => {
                    out.extend_from_slice(&offset.to_le_bytes());
                    offset = (offset + t.data.len() as u64).next_multiple_of(align);
                }
            }
        }
        let pad = |out: &mut Vec<u8>| {
            let n = (out.len() as u64).next_multiple_of(align) as usize;
            out.resize(n, 0);
        };
        pad(&mut out);
        for t in &self.tensors {
            out.extend_from_slice(&t.data);
            pad(&mut out);
        }
        Ok(out)
    }

    /// Write the image to `path`.
    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_bytes()?).map_err(|e| Error::io(path.display().to_string(), e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn sample() -> Vec<u8> {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", GgufValue::Str("toy".into()))
            .kv("toy.block_count", GgufValue::U32(2))
            .kv("toy.eps", GgufValue::F32(1e-6))
            .kv("toy.flag", GgufValue::Bool(true))
            .kv("toy.neg", GgufValue::I64(-5))
            .kv("toy.sections", GgufValue::i32s(&[1, 2, 3]))
            .kv("toy.names", GgufValue::strs(&["a", "ж"]))
            .kv("toy.empty", GgufValue::Array(GgufType::U8, vec![]));
        w.tensor(
            "a.weight",
            &[2, 3],
            GgmlType::F32,
            f32_bytes(&[1., 2., 3., 4., 5., 6.]),
        )
        .tensor("b", &[5], GgmlType::F32, f32_bytes(&[9.; 5]));
        w.to_bytes().unwrap()
    }

    fn parse(b: Vec<u8>) -> Result<GgufFile> {
        GgufFile::from_bytes(Path::new("mem.gguf"), SharedBytes::from_vec(b))
    }

    #[test]
    fn roundtrip() {
        let g = parse(sample()).unwrap();
        let m = g.metadata();
        assert_eq!(m.str("general.architecture").unwrap(), "toy");
        assert_eq!(m.u64("toy.block_count").unwrap(), 2);
        assert_eq!(
            m.get("toy.eps"),
            Some(&MetaValue::Float(f64::from(1e-6f32)))
        );
        assert_eq!(m.get("toy.flag"), Some(&MetaValue::Bool(true)));
        assert_eq!(m.get("toy.neg"), Some(&MetaValue::Int(-5)));
        assert_eq!(
            m.get("toy.names"),
            Some(&MetaValue::Array(vec![
                MetaValue::Str("a".into()),
                MetaValue::Str("ж".into())
            ]))
        );
        assert_eq!(m.get("toy.empty"), Some(&MetaValue::Array(vec![])));
        assert_eq!(
            g.kv_type("toy.sections"),
            Some(KvType {
                ty: GgufType::Array,
                elem: Some(GgufType::I32)
            })
        );
        assert_eq!(g.tensor_names(), ["a.weight", "b"]);
        let a = g.tensor("a.weight").unwrap();
        assert_eq!(a.shape, [2, 3]);
        assert_eq!(a.dtype, DType::F32);
        assert_eq!(
            a.bytes.as_slice(),
            &f32_bytes(&[1., 2., 3., 4., 5., 6.])[..]
        );
        assert_eq!(g.tensor("b").unwrap().bytes.len(), 20);
        assert!(matches!(g.tensor("zzz"), Err(Error::NotFound(_))));
        assert_eq!(g.data_offset() % 32, 0);
        let s1 = g.weights_sha256().unwrap();
        assert_eq!(s1, crate::source::sha256_hex(&sample()));
        assert_eq!(s1.len(), 64);
    }

    /// Only the last tensor's tail padding may be missing.
    #[test]
    fn every_truncation_is_an_error() {
        let b = sample();
        for n in 0..b.len() {
            if let Ok(g) = parse(b[..n].to_vec()) {
                assert!(
                    n >= g.data_offset() + 32 + 20,
                    "truncated to {n} still parsed"
                );
            }
        }
    }

    #[test]
    fn byte_flips_never_panic() {
        let b = sample();
        for i in 0..b.len() {
            for mask in [0x01u8, 0x80, 0xff] {
                let mut c = b.clone();
                c[i] ^= mask;
                if let Ok(g) = parse(c) {
                    for n in g.tensor_names() {
                        let _ = g.tensor(&n);
                    }
                }
            }
        }
    }

    /// Version 1, a duplicate key, a bad alignment, and a huge count, which is refused before
    /// anything is allocated.
    #[test]
    fn rejects_bad_headers() {
        let mut b = sample();
        b[4] = 1;
        assert!(parse(b).is_err());
        let mut w = GgufWriter::new();
        w.kv("k", GgufValue::U8(1)).kv("k", GgufValue::U8(2));
        assert!(w.to_bytes().is_err());
        let mut w = GgufWriter::new();
        w.kv("general.alignment", GgufValue::U32(3));
        assert!(w.to_bytes().is_err());
        let mut h = Vec::new();
        h.extend_from_slice(MAGIC);
        h.extend_from_slice(&3u32.to_le_bytes());
        h.extend_from_slice(&u64::MAX.to_le_bytes());
        h.extend_from_slice(&0u64.to_le_bytes());
        assert!(parse(h).is_err());
    }

    #[test]
    fn unknown_tensor_types_are_listed_but_refused() {
        let mut w = GgufWriter::new();
        w.tensor("q", &[32], GgmlType(12345), vec![0u8; 64]);
        let g = parse(w.to_bytes().unwrap()).unwrap();
        assert_eq!(g.tensor_names(), ["q"]);
        assert!(matches!(g.tensor("q"), Err(Error::Unsupported(_))));
    }

    #[test]
    fn custom_alignment() {
        let mut w = GgufWriter::new();
        w.kv("general.alignment", GgufValue::U32(64));
        w.tensor("x", &[3], GgmlType::F32, f32_bytes(&[1., 2., 3.]))
            .tensor("y", &[1], GgmlType::F32, f32_bytes(&[4.]));
        let g = parse(w.to_bytes().unwrap()).unwrap();
        assert_eq!(g.alignment(), 64);
        assert_eq!(g.tensor_infos()["y"].offset, 64);
        assert_eq!(
            g.tensor("y").unwrap().bytes.as_slice(),
            &f32_bytes(&[4.])[..]
        );
    }
}

/// Stubs and helpers shared by the Kani proofs of this crate and of `konyok-mdf`.
#[cfg(kani)]
pub mod kani_support {
    /// Error messages are not what is proved: formatting them symbolically (digit loops over
    /// 64-bit values) only costs solver time, so `format!` yields an empty string.
    pub fn no_format(_: std::fmt::Arguments<'_>) -> String {
        String::new()
    }

    /// std's UTF-8 validation runs out of memory in CBMC even on 3 symbolic bytes: modelled as
    /// "ASCII is accepted, anything else is rejected" (std itself is trusted).
    pub fn utf8_ascii(v: &[u8]) -> Result<&str, std::str::Utf8Error> {
        if v.iter().all(u8::is_ascii) {
            // SAFETY: ASCII is valid UTF-8.
            Ok(unsafe { std::str::from_utf8_unchecked(v) })
        } else {
            Err(std::str::from_utf8_mut(&mut [0xff]).unwrap_err())
        }
    }

    /// [`super::escape_name`] only quotes a name in an error message; through `char::escape_debug`
    /// it walks the Unicode tables, which is all solver time and nothing to prove.
    pub fn no_escape(_: &str) -> String {
        String::new()
    }

    /// The result without dropping an error: `Error::Io` holds a bit-packed `std::io::Error`
    /// whose drop glue alone keeps CBMC busy for hours. Errors are only discarded here.
    pub fn ok<T>(r: konyok_core::Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                std::mem::forget(e);
                None
            }
        }
    }
}

/// Kani bounded proofs (`tools/gates/kani.sh`): no panic, overflow or out-of-bounds access on
/// arbitrary header bytes, and every limit holds on what the parser accepts.
///
/// `MetaValue` is recursive, so the drop glue of a `Vec<MetaValue>` unrolls to the unwind bound
/// on every path that may hold one: arrays are proved on [`Cursor::value`] with a small bound,
/// and the whole-file proofs keep every value type concrete, or the bytes too short for an array.
#[cfg(kani)]
mod kani_proofs {
    use super::kani_support::*;
    use super::*;

    /// Real layouts (F32, F16, Q4_0, Q6_K, a 1-element type of 4 GiB) or unknown; the registry
    /// itself is out of scope (`inventory` does not run under Kani).
    fn any_layout(_t: GgmlType) -> Option<(u64, u64, Option<DType>)> {
        let (be, bb) = match kani::any::<u8>() % 6 {
            0 => return None,
            1 => (1, 4),
            2 => (1, 2),
            3 => (32, 18),
            4 => (256, 210),
            _ => (1, u64::from(u32::MAX)),
        };
        Some((be, bb, Some(DType::F32)))
    }

    /// `take` and `count` at any position of any buffer, for any length and element size.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(10)]
    fn cursor_take_and_count() {
        let buf = kani::vec::any_vec::<u8, 8>();
        let pos: usize = kani::any();
        kani::assume(pos <= buf.len() + 1);
        let (n, each): (usize, usize) = (kani::any(), kani::any());
        let mut c = Cursor {
            buf: &buf,
            pos,
            budget: 0,
        };
        if let Some(s) = ok(c.take(n, "x")) {
            assert!(s.len() == n && c.pos <= buf.len());
        }
        let mut c = Cursor {
            buf: &buf,
            pos,
            budget: 0,
        };
        let before = c.remaining();
        if let Some(k) = ok(c.count(each, "x")) {
            assert!(k.saturating_mul(each.max(1)) <= before - 8);
        }
    }

    /// A string of any declared length against any small maximum.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(10)]
    fn string_respects_max() {
        let buf = kani::vec::any_vec::<u8, 11>();
        let mut c = Cursor {
            buf: &buf,
            pos: 0,
            budget: 0,
        };
        let max: usize = kani::any();
        kani::assume(max <= 3);
        if let Some(s) = ok(c.string_max(max, "s")) {
            assert!(s.len() <= max && c.pos <= buf.len());
        }
    }

    /// One scalar KV value of every type (and `Array` refused as a scalar) against any budget.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(4)]
    fn kv_scalar_any_type() {
        let buf = kani::vec::any_vec::<u8, 10>();
        let budget: usize = kani::any();
        let mut c = Cursor {
            buf: &buf,
            pos: 0,
            budget,
        };
        let Some(ty) = GgufType::from_u32(kani::any()) else {
            return;
        };
        if let Some(v) = ok(c.scalar(ty, "k")) {
            assert!(ty != GgufType::Array && c.pos <= buf.len() && c.budget <= budget);
            if let MetaValue::Str(s) = &v {
                assert!(s.len() <= budget - c.budget);
            }
            std::mem::forget(v);
        }
    }

    /// The fixed header of any file of up to 40 bytes: what is accepted has the magic, a
    /// supported version, and counts that fit the bytes left and the limits (a count near
    /// u64::MAX is refused before anything is allocated).
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::unwind(5)]
    fn header_any_bytes() {
        let buf = kani::vec::any_vec::<u8, 40>();
        let mut c = Cursor {
            buf: &buf,
            pos: 0,
            budget: 0,
        };
        if let Some((version, n_tensors, n_kv)) = ok(header(&mut c)) {
            assert!(buf[..4] == *MAGIC && (version == 2 || version == 3) && c.pos == 24);
            assert!(n_tensors <= MAX_TENSORS && n_kv <= MAX_KV);
            assert!(n_tensors * 32 <= buf.len() - 16 && n_kv * 13 <= buf.len() - 24);
        }
    }

    /// A tensor-info record `t` with `n_dims` (on disk) and `dims` dims of any value up to
    /// u64::MAX, any ggml type of any layout and any offset up to u64::MAX. At most 64 bytes, so
    /// CBMC tracks every byte and the fixed fields stay concrete.
    fn info_bytes(n_dims: u32, dims: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(64);
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b't');
        b.extend_from_slice(&n_dims.to_le_bytes());
        for _ in 0..dims {
            b.extend_from_slice(&kani::any::<u64>().to_le_bytes());
        }
        b.extend_from_slice(&kani::any::<u32>().to_le_bytes());
        b.extend_from_slice(&kani::any::<u64>().to_le_bytes());
        b
    }

    /// What [`tensor_info`] accepts: 1..=4 dims, each in 1..=i64::MAX, and the whole record
    /// consumed; no overflow anywhere (element count, block division, byte size).
    ///
    /// The bound on the product is the `checked_mul` in [`tensor_info`] itself: re-multiplying here
    /// would ask the solver to prove two multipliers equal.
    fn info_case(n: u32) {
        let b = info_bytes(n, n);
        let mut c = Cursor {
            buf: &b,
            pos: 0,
            budget: 0,
        };
        if let Some(t) = ok(tensor_info(&mut c, 0)) {
            assert!(t.ne.len() == n as usize);
            assert!(t.ne.iter().all(|&d| d >= 1 && d <= i64::MAX as u64));
            assert!(c.pos == b.len());
            std::mem::forget(t);
        }
    }

    /// Proof harnesses over [`tensor_info`]: the same stubs and unwind bound for each.
    macro_rules! tensor_info_proofs {
        ($($(#[$doc:meta])* fn $name:ident() $proof:block)*) => {$(
            $(#[$doc])*
            #[kani::proof]
            #[kani::stub(std::fmt::format, no_format)]
            #[kani::stub(std::str::from_utf8, utf8_ascii)]
            #[kani::stub(super::type_layout, any_layout)]
            #[kani::stub(super::escape_name, no_escape)]
            #[kani::unwind(5)]
            fn $name() $proof
        )*};
    }

    tensor_info_proofs! {
        fn tensor_info_1d() { info_case(1) }
        fn tensor_info_2d() { info_case(2) }
        fn tensor_info_3d() { info_case(3) }
        fn tensor_info_4d() { info_case(4) }

        /// `n_dims` 0 or above 4 (any such u32) is refused before any dimension is read.
        fn n_dims_out_of_range() {
            let rank: u32 = kani::any();
            kani::assume(rank == 0 || rank as usize > MAX_DIMS);
            let b = info_bytes(rank, 1);
            let mut c = Cursor {
                buf: &b,
                pos: 0,
                budget: 0,
            };
            assert!(ok(tensor_info(&mut c, 0)).is_none() && c.pos == 13);
        }
    }

    /// A record as [`tensor_info`] makes them: any offset, a size of at least one byte (every
    /// dim >= 1, every block >= 1 byte) or unknown.
    fn any_info() -> GgufTensorInfo {
        let n_bytes: Option<u64> = kani::any();
        kani::assume(n_bytes != Some(0));
        GgufTensorInfo {
            name: String::new(),
            ne: Vec::new(),
            ggml_type: GgmlType(0),
            offset: kani::any(),
            n_bytes,
        }
    }

    /// The data-section layout for two tensors of any offsets and sizes (each up to u64::MAX,
    /// or of unknown size), any power-of-two alignment and any section length: what is accepted
    /// is aligned, inside the section and non-overlapping.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(super::escape_name, no_escape)]
    #[kani::unwind(3)]
    fn layout_any() {
        let alignment = 1u64 << (kani::any::<u8>() % 64);
        let data_len: u64 = kani::any();
        let infos = [any_info(), any_info()];
        if ok(check_layout(&infos, alignment, data_len)).is_some() {
            for t in &infos {
                assert!(t.offset % alignment == 0);
                match t.n_bytes {
                    Some(n) => assert!(t.offset.checked_add(n).is_some_and(|e| e <= data_len)),
                    None => assert!(t.offset < data_len),
                }
            }
            let [a, b] = &infos;
            assert!(b.offset > a.offset);
            if let Some(n) = a.n_bytes {
                assert!(b.offset >= a.offset + n);
            }
        }
        std::mem::forget(infos);
    }
}
