// SPDX-License-Identifier: Apache-2.0

//! safetensors reader: a single `.safetensors` file or an HF snapshot directory
//! (`model.safetensors` or shards + `config.json` + side files such as Laya's `rl_agent_config.json`
//! and `encoder/config.json`).
//!
//! * **Weights**: every `*.safetensors` file directly inside the directory (sorted by name), or the
//!   single file given. A tensor name present in two shards is an error.
//! * **Side files**: every `*.json` file up to two directory levels below the snapshot root is
//!   flattened into [`Metadata`](crate::Metadata) as
//!   `hf.<relative path, '/' -> '.', without .json>.<json path>`, e.g. `hf.encoder.config.model_type`,
//!   `hf.rl_agent_config.temperature`, `hf.tokenizer.tokenizer_config.mask_token`; arrays stay arrays,
//!   `null`s are dropped. Sub-directories that hold their own `*.safetensors` are *other checkpoints*
//!   (Laya's `multilingual/`) and are not descended into; hidden entries are skipped. Files over
//!   1 MiB (e.g. `tokenizer.json`) are not flattened: the tokenizer factory reads them by path. A
//!   side file that is not valid JSON is a load error (it names the file).
//! * The safetensors `__metadata__` string map of each weight file becomes
//!   `safetensors.metadata.<key>` (the first file wins on conflicts).
//!
//! File layout (safetensors spec): u64 LE header length N, N bytes of JSON
//! `{name: {dtype, shape, data_offsets: [begin, end]}, "__metadata__": {..}}`, then the data. The
//! header is untrusted: N is bounded (100 MB, like the reference crate), every tensor's byte length
//! must equal `prod(shape) * dtype size` without overflow, and the data ranges must tile the data
//! section exactly (sorted, no gaps, no overlap) — the same rules as `safetensors::validate`.
//! Tensor data is handed out zero-copy from the mmap.

use crate::mmap::map_file;
use crate::source::{
    FormatReader, FormatRegistry, MetaValue, Metadata, RawTensor, WeightSource, flatten_json,
    indexed_source_methods, sha256_hex,
};
use konyok_core::{DType, Error, Plugin, Result, SharedBytes, register};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Side files larger than this are not flattened into metadata.
pub const SIDE_FILE_MAX_BYTES: u64 = 1 << 20;
/// Largest accepted JSON header (the reference crate's limit).
pub const MAX_HEADER_BYTES: u64 = 100_000_000;
/// How many directory levels below the root side files are read from.
pub const SIDE_FILE_MAX_DEPTH: usize = 2;

/// (dtype if the engine has one, element bytes) of a safetensors dtype string.
fn st_dtype(s: &str) -> Option<(Option<DType>, usize)> {
    Some(match s {
        "F32" => (Some(DType::F32), 4),
        "F16" => (Some(DType::F16), 2),
        "BF16" => (Some(DType::BF16), 2),
        "I32" => (Some(DType::I32), 4),
        "I64" => (Some(DType::I64), 8),
        "U8" => (Some(DType::U8), 1),
        "U32" => (Some(DType::U32), 4),
        "BOOL" => (Some(DType::Bool), 1),
        "F64" | "U64" => (None, 8),
        "I16" | "U16" => (None, 2),
        "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" => (None, 1),
        _ => return None,
    })
}

/// The safetensors dtype string of an engine dtype (for the writer).
pub fn dtype_name(d: DType) -> Option<&'static str> {
    Some(match d {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::I32 => "I32",
        DType::I64 => "I64",
        DType::U8 => "U8",
        DType::U32 => "U32",
        DType::Bool => "BOOL",
        DType::Quant(_) => return None,
    })
}

#[derive(Debug, Clone)]
struct Entry {
    file: usize,
    dtype: Option<DType>,
    dtype_name: String,
    shape: Vec<usize>,
    /// absolute byte range in the file
    start: usize,
    end: usize,
}

#[derive(Debug)]
struct WeightFile {
    name: String,
    bytes: SharedBytes,
}

/// One parsed safetensors image: tensors (name -> entry with absolute ranges) and `__metadata__`.
type Parsed = (BTreeMap<String, Entry>, BTreeMap<String, String>);

/// Parse one file image. `file` is the index stored in each entry.
/// The byte ranges must tile the data section exactly.
fn parse_file(bytes: &[u8], file: usize) -> Result<Parsed> {
    let n = bytes
        .get(..8)
        .and_then(|b| <[u8; 8]>::try_from(b).ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| Error::Format("shorter than the 8-byte header length".into()))?;
    if n > MAX_HEADER_BYTES || n > (bytes.len() as u64).saturating_sub(8) {
        return Err(Error::Format(format!(
            "header length {n} exceeds the file ({} bytes) or the {MAX_HEADER_BYTES}-byte limit",
            bytes.len()
        )));
    }
    let data_start = 8 + n as usize;
    let header = bytes
        .get(8..data_start)
        .ok_or_else(|| Error::Format("header out of range".into()))?;
    let json: serde_json::Value = serde_json::from_slice(header)
        .map_err(|e| Error::Format(format!("header is not valid JSON: {e}")))?;
    let obj = json
        .as_object()
        .ok_or_else(|| Error::Format("header is not a JSON object".into()))?;
    let data_len = bytes.len() - data_start;

    let mut entries = BTreeMap::new();
    let mut meta = BTreeMap::new();
    for (name, v) in obj {
        if name == "__metadata__" {
            let m = v
                .as_object()
                .ok_or_else(|| Error::Format("__metadata__ is not an object".into()))?;
            for (k, x) in m {
                let s = x
                    .as_str()
                    .ok_or_else(|| Error::Format(format!("__metadata__.{k} is not a string")))?;
                meta.insert(k.clone(), s.to_string());
            }
            continue;
        }
        let bad = |what: &str| Error::Format(format!("tensor {name:?}: {what}"));
        let t = v.as_object().ok_or_else(|| bad("not an object"))?;
        if let Some(k) = t
            .keys()
            .find(|k| !matches!(k.as_str(), "dtype" | "shape" | "data_offsets"))
        {
            return Err(bad(&format!("unknown field {k:?}")));
        }
        let dname = t
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| bad("missing dtype"))?;
        let (dtype, esize) = st_dtype(dname).ok_or_else(|| bad(&format!("dtype {dname:?}")))?;
        let shape = t
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| bad("missing shape"))?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|d| usize::try_from(d).ok())
                    .ok_or_else(|| bad("shape holds a non-integer"))
            })
            .collect::<Result<Vec<usize>>>()?;
        let offs = t
            .get("data_offsets")
            .and_then(|o| o.as_array())
            .filter(|o| o.len() == 2)
            .ok_or_else(|| bad("data_offsets must be [begin, end]"))?;
        let off = |i: usize| {
            offs.get(i)
                .and_then(|x| x.as_u64())
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| bad("data_offsets holds a non-integer"))
        };
        let (b, e) = (off(0)?, off(1)?);
        let n_bytes = shape
            .iter()
            .try_fold(esize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| bad("byte size overflows"))?;
        if b > e || e > data_len || e - b != n_bytes {
            return Err(bad(&format!(
                "data_offsets [{b}, {e}] do not hold {n_bytes} bytes inside a {data_len}-byte data section"
            )));
        }
        entries.insert(
            name.clone(),
            Entry {
                file,
                dtype,
                dtype_name: dname.to_string(),
                shape,
                start: data_start + b,
                end: data_start + e,
            },
        );
    }
    let mut ranges: Vec<(usize, usize)> = entries.values().map(|e| (e.start, e.end)).collect();
    ranges.sort_unstable();
    let mut at = data_start;
    for (b, e) in ranges {
        if b != at {
            return Err(Error::Format(format!(
                "data ranges leave a gap or overlap at byte {at} (next tensor starts at {b})"
            )));
        }
        at = e;
    }
    if at != bytes.len() {
        return Err(Error::Format(format!(
            "tensors end at byte {at} but the file has {} bytes",
            bytes.len()
        )));
    }
    Ok((entries, meta))
}

/// Flatten the side JSON files below `root` into `out`.
/// Symlinks are followed: HF snapshots link files into `blobs/`.
fn read_side_files(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut BTreeMap<String, MetaValue>,
) -> Result<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| Error::io(dir.display().to_string(), e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for p in entries {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || name.is_empty() {
            continue;
        }
        let Ok(md) = std::fs::metadata(&p) else {
            continue;
        };
        if md.is_dir() {
            if depth < SIDE_FILE_MAX_DEPTH && !has_weight_files(&p) {
                read_side_files(root, &p, depth + 1, out)?;
            }
            continue;
        }
        if !name.ends_with(".json") || md.len() > SIDE_FILE_MAX_BYTES {
            continue;
        }
        let rel = p.strip_prefix(root).map_err(|_| {
            Error::Internal(format!("{} not under {}", p.display(), root.display()))
        })?;
        let rel = rel.to_string_lossy();
        let key = format!(
            "hf.{}",
            rel.trim_end_matches(".json").replace(['/', '\\'], ".")
        );
        let text = std::fs::read(&p).map_err(|e| Error::io(p.display().to_string(), e))?;
        let json: serde_json::Value = serde_json::from_slice(&text)
            .map_err(|e| Error::Format(format!("side file {}: {e}", p.display())))?;
        flatten_json(&key, &json, out);
    }
    Ok(())
}

/// The `*.safetensors` files directly inside `dir`, sorted.
fn weight_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.extension().is_some_and(|e| e == "safetensors")
                        && !p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with('.'))
                        && p.is_file()
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

fn has_weight_files(dir: &Path) -> bool {
    !weight_files(dir).is_empty()
}

/// An opened safetensors file or snapshot directory.
pub struct SafetensorsSource {
    path: PathBuf,
    files: Vec<WeightFile>,
    tensors: BTreeMap<String, Entry>,
    metadata: Metadata,
    sha256: OnceLock<String>,
}

impl std::fmt::Debug for SafetensorsSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafetensorsSource")
            .field("path", &self.path)
            .field(
                "files",
                &self.files.iter().map(|w| &w.name).collect::<Vec<_>>(),
            )
            .field("n_tensors", &self.tensors.len())
            .finish()
    }
}

impl SafetensorsSource {
    /// Open a `.safetensors` file or a snapshot directory.
    pub fn open(path: &Path) -> Result<SafetensorsSource> {
        let (paths, root_dir) = if path.is_dir() {
            let w = weight_files(path);
            if w.is_empty() {
                return Err(Error::NotFound(format!(
                    "no *.safetensors file in {}",
                    path.display()
                )));
            }
            (w, Some(path))
        } else {
            (vec![path.to_path_buf()], None)
        };
        let mut images = Vec::with_capacity(paths.len());
        for p in &paths {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            images.push((name, map_file(p)?));
        }
        let mut side = BTreeMap::new();
        if let Some(root) = root_dir {
            read_side_files(root, root, 0, &mut side)?;
        }
        Self::from_images(path, images, side)
    }

    /// Build from in-memory images (`(file name, bytes)`) plus already-flattened side metadata.
    pub fn from_images(
        path: &Path,
        images: Vec<(String, SharedBytes)>,
        side: BTreeMap<String, MetaValue>,
    ) -> Result<SafetensorsSource> {
        let mut tensors = BTreeMap::new();
        let mut metadata = side;
        let mut files = Vec::with_capacity(images.len());
        for (i, (name, bytes)) in images.into_iter().enumerate() {
            let (entries, meta) = parse_file(bytes.as_slice(), i).map_err(|e| {
                Error::Format(format!(
                    "safetensors {}: {}",
                    path.join(&name).display(),
                    match &e {
                        Error::Format(m) => m.clone(),
                        o => o.to_string(),
                    }
                ))
            })?;
            for (k, v) in entries {
                if tensors.contains_key(&k) {
                    return Err(Error::Format(format!(
                        "safetensors {}: tensor {k:?} appears in two files",
                        path.display()
                    )));
                }
                tensors.insert(k, v);
            }
            for (k, v) in meta {
                metadata
                    .entry(format!("safetensors.metadata.{k}"))
                    .or_insert(MetaValue::Str(v));
            }
            files.push(WeightFile { name, bytes });
        }
        Ok(SafetensorsSource {
            path: path.to_path_buf(),
            files,
            tensors,
            metadata: Metadata(metadata),
            sha256: OnceLock::new(),
        })
    }

    /// Weight file names (relative to the source path), in load order.
    pub fn file_names(&self) -> Vec<&str> {
        self.files.iter().map(|f| f.name.as_str()).collect()
    }

    /// The safetensors dtype string of a tensor (also for dtypes the engine cannot use).
    pub fn dtype_name(&self, name: &str) -> Option<&str> {
        self.tensors.get(name).map(|e| e.dtype_name.as_str())
    }
}

impl WeightSource for SafetensorsSource {
    fn format(&self) -> &'static str {
        "safetensors"
    }

    indexed_source_methods!();

    fn tensor(&self, name: &str) -> Result<RawTensor> {
        let e = self.tensors.get(name).ok_or_else(|| {
            Error::NotFound(format!("tensor {name:?} in {}", self.path.display()))
        })?;
        let dtype = e.dtype.ok_or_else(|| {
            Error::Unsupported(format!(
                "tensor {name:?}: safetensors dtype {} has no engine dtype",
                e.dtype_name
            ))
        })?;
        let file = self
            .files
            .get(e.file)
            .ok_or_else(|| Error::Internal(format!("tensor {name:?}: bad file index")))?;
        Ok(RawTensor {
            name: name.to_string(),
            dtype,
            ggml_type: None,
            shape: e.shape.clone(),
            bytes: file.bytes.slice(e.start..e.end)?,
        })
    }

    fn weights_sha256(&self) -> Result<String> {
        Ok(self
            .sha256
            .get_or_init(|| match self.files.as_slice() {
                [one] => sha256_hex(one.bytes.as_slice()),
                many => {
                    let mut lines: Vec<String> = many
                        .iter()
                        .map(|f| format!("{}  {}\n", f.name, sha256_hex(f.bytes.as_slice())))
                        .collect();
                    lines.sort();
                    sha256_hex(lines.concat().as_bytes())
                }
            })
            .clone())
    }
}

/// The safetensors reader plugin.
#[derive(Debug)]
pub struct SafetensorsReader;

impl Plugin for SafetensorsReader {
    fn id(&self) -> &'static str {
        "safetensors"
    }
    fn description(&self) -> &'static str {
        "safetensors file or HF snapshot directory (mmap, zero-copy, side JSON flattened)"
    }
}

impl FormatReader for SafetensorsReader {
    fn can_open(&self, path: &Path) -> bool {
        if path.is_dir() {
            return has_weight_files(path);
        }
        path.extension().is_some_and(|e| e == "safetensors") && path.is_file()
    }

    fn open(&self, path: &Path) -> Result<Box<dyn WeightSource>> {
        Ok(Box::new(SafetensorsSource::open(path)?))
    }
}

register!(FormatRegistry, SafetensorsReader);

/// One tensor for [`write_image`]: safetensors dtype name, row-major shape, raw little-endian bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct StTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Serialise tensors into a safetensors image. Tensors are laid out in name order; `meta` becomes
/// `__metadata__`.
/// The header is padded with spaces to 8 bytes, as the reference writer does.
pub fn write_image(
    tensors: &BTreeMap<String, StTensor>,
    meta: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let mut header = serde_json::Map::new();
    if !meta.is_empty() {
        header.insert(
            "__metadata__".into(),
            serde_json::Value::Object(
                meta.iter()
                    .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
                    .collect(),
            ),
        );
    }
    let mut off = 0usize;
    for (name, t) in tensors {
        let (_, esize) = st_dtype(&t.dtype)
            .ok_or_else(|| Error::InvalidInput(format!("{name}: dtype {:?}", t.dtype)))?;
        let n = t.shape.iter().product::<usize>() * esize;
        if n != t.data.len() {
            return Err(Error::InvalidInput(format!(
                "{name}: shape {:?} {} needs {n} bytes, got {}",
                t.shape,
                t.dtype,
                t.data.len()
            )));
        }
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + n]}),
        );
        off += n;
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header))
        .map_err(|e| Error::Internal(format!("safetensors header: {e}")))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + off);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for t in tensors.values() {
        out.extend_from_slice(&t.data);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(dtype: &str, shape: &[usize], data: Vec<u8>) -> StTensor {
        StTensor {
            dtype: dtype.into(),
            shape: shape.to_vec(),
            data,
        }
    }

    fn sample() -> Vec<u8> {
        let mut t = BTreeMap::new();
        t.insert("a".to_string(), st("F32", &[2, 2], vec![1u8; 16]));
        t.insert("b.weight".to_string(), st("F16", &[3], vec![2u8; 6]));
        t.insert("c".to_string(), st("F64", &[1], vec![0u8; 8]));
        let mut m = BTreeMap::new();
        m.insert("format".to_string(), "pt".to_string());
        write_image(&t, &m).unwrap()
    }

    fn parse(b: Vec<u8>) -> Result<SafetensorsSource> {
        SafetensorsSource::from_images(
            Path::new("mem"),
            vec![("x.safetensors".into(), SharedBytes::from_vec(b))],
            BTreeMap::new(),
        )
    }

    #[test]
    fn roundtrip_and_reference_crate_agrees() {
        let img = sample();
        let s = parse(img.clone()).unwrap();
        assert_eq!(s.tensor_names(), ["a", "b.weight", "c"]);
        let a = s.tensor("a").unwrap();
        assert_eq!(a.dtype, DType::F32);
        assert_eq!(a.shape, [2, 2]);
        assert_eq!(a.bytes.as_slice(), &[1u8; 16]);
        assert_eq!(s.tensor("b.weight").unwrap().bytes.as_slice(), &[2u8; 6]);
        assert!(matches!(s.tensor("c"), Err(Error::Unsupported(_))));
        assert_eq!(s.dtype_name("c"), Some("F64"));
        assert_eq!(
            s.metadata().get("safetensors.metadata.format"),
            Some(&MetaValue::Str("pt".into()))
        );
        assert_eq!(s.weights_sha256().unwrap(), sha256_hex(&img));
        let r = safetensors::SafeTensors::deserialize(&img).unwrap();
        let ra = r.tensor("a").unwrap();
        assert_eq!(ra.shape(), &[2, 2]);
        assert_eq!(ra.data(), &[1u8; 16]);
    }

    #[test]
    fn truncations_and_flips_are_errors_not_panics() {
        let img = sample();
        for n in 0..img.len() {
            assert!(parse(img[..n].to_vec()).is_err(), "truncated to {n}");
        }
        for i in 0..img.len() {
            for mask in [0x01u8, 0x20, 0x80, 0xff] {
                let mut c = img.clone();
                c[i] ^= mask;
                if let Ok(s) = parse(c) {
                    for n in s.tensor_names() {
                        let _ = s.tensor(&n);
                    }
                }
            }
        }
    }

    fn raw(h: &str, data: usize) -> Vec<u8> {
        let mut v = (h.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(h.as_bytes());
        v.extend(std::iter::repeat_n(0u8, data));
        v
    }

    #[test]
    fn rejects_gaps_overlaps_and_bad_sizes() {
        let bad = [
            (
                "gap",
                r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#,
                4,
            ),
            (
                "overlap",
                r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#,
                3,
            ),
            (
                "size mismatch",
                r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
                4,
            ),
            (
                "shape overflow",
                r#"{"a":{"dtype":"F32","shape":[18446744073709551615,4],"data_offsets":[0,4]}}"#,
                4,
            ),
            (
                "unknown dtype",
                r#"{"a":{"dtype":"Q4","shape":[1],"data_offsets":[0,1]}}"#,
                1,
            ),
            (
                "unknown field",
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"x":1}}"#,
                1,
            ),
            (
                "trailing bytes",
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                2,
            ),
        ];
        for (case, h, n) in bad {
            assert!(parse(raw(h, n)).is_err(), "{case}: {h}");
        }
        assert!(
            parse(raw(
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                1
            ))
            .is_ok()
        );
        assert!(parse(raw("{}", 0)).is_ok());
    }

    /// The sub-checkpoint keeps its own side files and opens on its own; a broken side file is an
    /// error naming it.
    #[test]
    fn snapshot_directory_with_side_files() {
        let dir = std::env::temp_dir().join(format!("konyok-st-snap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for d in ["encoder", "sub/deeper/deepest", "other", ".cache"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        let w = |p: &str, s: &str| std::fs::write(dir.join(p), s).unwrap();
        std::fs::write(dir.join("model.safetensors"), sample()).unwrap();
        w(
            "config.json",
            r#"{"model_type":"x","n":3,"z":null,"arr":[1,2.5,"s"],"o":{"p":{"q":true}}}"#,
        );
        w("encoder/config.json", r#"{"hidden_size":8}"#);
        w("sub/deeper/two.json", r#"{"k":1}"#);
        w("sub/deeper/deepest/three.json", r#"{"k":1}"#);
        std::fs::write(dir.join("other/model.safetensors"), sample()).unwrap();
        w("other/config.json", r#"{"k":1}"#);
        w(".cache/x.json", r#"{"k":1}"#);
        w(
            "tokenizer.json",
            &format!("{{\"k\":\"{}\"}}", "a".repeat(SIDE_FILE_MAX_BYTES as usize)),
        );

        assert!(SafetensorsReader.can_open(&dir));
        let s = SafetensorsSource::open(&dir).unwrap();
        let m = s.metadata();
        assert_eq!(m.str("hf.config.model_type").unwrap(), "x");
        assert_eq!(m.u64("hf.config.n").unwrap(), 3);
        assert!(m.get("hf.config.z").is_none());
        assert_eq!(
            m.get("hf.config.arr"),
            Some(&MetaValue::Array(vec![
                MetaValue::UInt(1),
                MetaValue::Float(2.5),
                MetaValue::Str("s".into())
            ]))
        );
        assert_eq!(m.get("hf.config.o.p.q"), Some(&MetaValue::Bool(true)));
        assert_eq!(m.u64("hf.encoder.config.hidden_size").unwrap(), 8);
        assert_eq!(m.u64("hf.sub.deeper.two.k").unwrap(), 1);
        assert!(m.get("hf.sub.deeper.deepest.three.k").is_none(), "depth 3");
        assert!(m.get("hf.other.config.k").is_none(), "sub-checkpoint");
        assert!(m.0.keys().all(|k| !k.contains("cache")));
        assert!(m.get("hf.tokenizer.k").is_none(), "over 1 MiB");
        let o = SafetensorsSource::open(&dir.join("other")).unwrap();
        assert_eq!(o.metadata().u64("hf.config.k").unwrap(), 1);
        w("encoder/config.json", "{oops");
        let e = SafetensorsSource::open(&dir).unwrap_err().to_string();
        assert!(e.contains("config.json"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sharded_sha_is_order_independent_and_duplicates_fail() {
        let mk = |name: &str, v: u8| {
            let mut t = BTreeMap::new();
            t.insert(name.to_string(), st("U8", &[1], vec![v]));
            SharedBytes::from_vec(write_image(&t, &BTreeMap::new()).unwrap())
        };
        let open = |imgs: Vec<(String, SharedBytes)>| {
            SafetensorsSource::from_images(Path::new("d"), imgs, BTreeMap::new())
        };
        let a = open(vec![
            ("1.safetensors".into(), mk("x", 1)),
            ("2.safetensors".into(), mk("y", 2)),
        ])
        .unwrap();
        let b = open(vec![
            ("2.safetensors".into(), mk("y", 2)),
            ("1.safetensors".into(), mk("x", 1)),
        ])
        .unwrap();
        assert_eq!(a.weights_sha256().unwrap(), b.weights_sha256().unwrap());
        assert_eq!(a.tensor_names(), ["x", "y"]);
        assert!(
            open(vec![
                ("1.safetensors".into(), mk("x", 1)),
                ("2.safetensors".into(), mk("x", 2)),
            ])
            .is_err()
        );
    }
}
