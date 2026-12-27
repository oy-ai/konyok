// SPDX-License-Identifier: Apache-2.0

//! The format-neutral view of a weight file (or directory).

use konyok_core::{DType, Error, GgmlType, Plugin, Result, SharedBytes, declare_registry};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// A metadata value: a GGUF KV value, or a JSON value from HF `config.json` / other side files,
/// flattened with `.`-joined keys (`hf.config.num_hidden_layers`, `laya.rl_agent_config.temperature`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetaValue {
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::UInt(v) => Some(*v),
            MetaValue::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetaValue::Float(v) => Some(*v),
            MetaValue::Int(v) => Some(*v as f64),
            MetaValue::UInt(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetaValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Equality that ignores the integer representation (`Int(2) == UInt(2)`, `Int(2) == Float(2.0)`):
    /// GGUF stores u32/i32, JSON side files and TOML specs produce whichever fits, and a spec's
    /// `metadata_equals = { k = 2 }` must match all of them.
    pub fn loose_eq(&self, other: &MetaValue) -> bool {
        use MetaValue::*;
        match (self, other) {
            (Int(a), UInt(b)) | (UInt(b), Int(a)) => u64::try_from(*a).is_ok_and(|a| a == *b),
            (Float(f), x @ (Int(_) | UInt(_))) | (x @ (Int(_) | UInt(_)), Float(f)) => {
                x.as_f64().is_some_and(|v| v == *f)
            }
            (Array(a), Array(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.loose_eq(y))
            }
            _ => self == other,
        }
    }

    /// Convert a JSON value (`null` has no counterpart: `None`; objects nested inside arrays are kept
    /// as their JSON text because metadata keys are flat).
    pub fn from_json(v: &serde_json::Value) -> Option<MetaValue> {
        use serde_json::Value as J;
        Some(match v {
            J::Null => return None,
            J::Bool(b) => MetaValue::Bool(*b),
            J::Number(n) => {
                if let Some(u) = n.as_u64() {
                    MetaValue::UInt(u)
                } else if let Some(i) = n.as_i64() {
                    MetaValue::Int(i)
                } else {
                    MetaValue::Float(n.as_f64()?)
                }
            }
            J::String(s) => MetaValue::Str(s.clone()),
            J::Array(a) => MetaValue::Array(
                a.iter()
                    .map(|x| match x {
                        J::Object(_) => Some(MetaValue::Str(x.to_string())),
                        _ => MetaValue::from_json(x),
                    })
                    .collect::<Option<Vec<_>>>()?,
            ),
            J::Object(_) => MetaValue::Str(v.to_string()),
        })
    }
}

/// Flatten a JSON document into `out` under `prefix` (`prefix.a.b` for `{"a": {"b": ..}}`). Arrays
/// stay arrays; `null`s (and arrays containing them) are skipped.
pub fn flatten_json(prefix: &str, v: &serde_json::Value, out: &mut BTreeMap<String, MetaValue>) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, x) in m {
                flatten_json(&format!("{prefix}.{k}"), x, out);
            }
        }
        other => {
            if let Some(mv) = MetaValue::from_json(other) {
                out.insert(prefix.to_string(), mv);
            }
        }
    }
}

/// Lower-case hex sha256 of `bytes`.
/// Chunked, so a huge mmap is hashed with bounded page-cache pressure per call.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    for c in bytes.chunks(1 << 24) {
        h.update(c);
    }
    hex(&h.finalize())
}

/// Lower-case hex sha256 of the file at `path`, read in 8 MiB chunks past the page cache
/// (macOS `F_NOCACHE`; Linux drops each chunk with `POSIX_FADV_DONTNEED`). Hashing a weight file
/// through its mmap pulled every page of it into RAM next to the GPU copy just uploaded: Qwen3-14B
/// Q4_K_M (9 GB) on a 16 GB Mac compressed ~8 GB of other memory and swapped for ~20 s of load.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::Digest;
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: a valid open descriptor; F_NOCACHE takes an int and changes caching only.
        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    }
    let mut h = sha2::Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    #[cfg(target_os = "linux")]
    let mut done: i64 = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: a valid open descriptor; the advice only drops clean cached pages.
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), done, n as i64, libc::POSIX_FADV_DONTNEED)
            };
            done += n as i64;
        }
    }
    Ok(hex(&h.finalize()))
}

/// Lower-case hex of `bytes`.
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Unified metadata of a weight source.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Metadata(pub BTreeMap<String, MetaValue>);

impl Metadata {
    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.0.get(key)
    }

    /// A required key; the error names the key.
    pub fn require(&self, key: &str) -> Result<&MetaValue> {
        self.get(key)
            .ok_or_else(|| Error::Format(format!("metadata key {key:?} missing")))
    }

    pub fn u64(&self, key: &str) -> Result<u64> {
        self.require(key)?.as_u64().ok_or_else(|| {
            Error::Format(format!("metadata key {key:?} is not an unsigned integer"))
        })
    }

    pub fn str(&self, key: &str) -> Result<&str> {
        self.require(key)?
            .as_str()
            .ok_or_else(|| Error::Format(format!("metadata key {key:?} is not a string")))
    }
}

/// One stored tensor, zero-copy.
#[derive(Clone)]
pub struct RawTensor {
    pub name: String,
    pub dtype: DType,
    /// The on-disk GGUF type, if the source is GGUF.
    pub ggml_type: Option<GgmlType>,
    /// Row-major shape, slowest dimension first (GGUF `ne` reversed: a GGUF `[ne0=cols, ne1=rows]`
    /// matrix is `[rows, cols]` here).
    pub shape: Vec<usize>,
    pub bytes: SharedBytes,
}

impl fmt::Debug for RawTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RawTensor({} {:?} {:?})",
            self.name, self.dtype, self.shape
        )
    }
}

/// Where a tensor's bytes lie: `files()[file]`, bytes `offset..offset + len` of that file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub file: usize,
    pub offset: u64,
    pub len: u64,
}

/// A weight source (one GGUF, a safetensors file/dir plus side files, ...). Object-safe.
pub trait WeightSource: Send + Sync + fmt::Debug {
    /// The reader plugin id that opened it (`"gguf"`, `"safetensors"`).
    fn format(&self) -> &'static str;

    /// The file or directory it was opened from (side files such as `tokenizer/tokenizer.json`
    /// are found relative to it).
    fn path(&self) -> &Path;

    fn metadata(&self) -> &Metadata;

    /// Every tensor name, sorted.
    fn tensor_names(&self) -> Vec<String>;

    /// One tensor (zero-copy). `NotFound` names the tensor.
    fn tensor(&self, name: &str) -> Result<RawTensor>;

    /// sha256 over the weight files, lower-case hex (reported on `/health`, INV-38.1). A source
    /// backed by ONE weight file reports that file's sha256 (= `sha256sum <file>`); a sharded source
    /// reports the sha256 of the lines `"<file name>  <file sha256>\n"` sorted by file name. Side
    /// files (configs, tokenizer) are not weights and are not included. Computed once, then cached.
    fn weights_sha256(&self) -> Result<String>;

    /// The weight files, in [`Place::file`] order (one file by default: [`Self::path`]).
    fn files(&self) -> Vec<PathBuf> {
        vec![self.path().to_path_buf()]
    }

    /// Where tensor `name` lies in [`Self::files`] (for no-copy device mapping).
    fn place(&self, name: &str) -> Result<Place> {
        Err(Error::Unsupported(format!(
            "{}: no file places ({name:?})",
            self.format()
        )))
    }

    /// The whole mapped file `files()[file]`.
    fn file_bytes(&self, file: usize) -> Result<SharedBytes> {
        Err(Error::Unsupported(format!(
            "{}: no file bytes ({file})",
            self.format()
        )))
    }
}

/// The `path`, `metadata` and `tensor_names` methods of a [`WeightSource`] that keeps them in fields:
/// `path`, `metadata` and `tensors` (a map keyed by tensor name).
macro_rules! indexed_source_methods {
    () => {
        fn path(&self) -> &std::path::Path {
            &self.path
        }

        fn metadata(&self) -> &$crate::source::Metadata {
            &self.metadata
        }

        fn tensor_names(&self) -> Vec<String> {
            self.tensors.keys().cloned().collect()
        }
    };
}
pub(crate) use indexed_source_methods;

/// A file-format reader plugin.
pub trait FormatReader: Plugin {
    /// Cheap sniff (magic bytes, extension, directory layout).
    fn can_open(&self, path: &Path) -> bool;

    fn open(&self, path: &Path) -> Result<Box<dyn WeightSource>>;
}

declare_registry!(
    /// Every compiled-in weight-file reader.
    pub FormatRegistry => dyn FormatReader
);

/// Open `path` with the first reader (by id order) that can. A local path that does not exist is
/// [`Error::NotFound`] (`model file not found: <file name>`) before any reader runs, so the server
/// answers 404 instead of the 501 an unreadable-but-present format would get.
pub fn open_weights(path: &Path) -> Result<Box<dyn WeightSource>> {
    if !path.exists() {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        return Err(Error::NotFound(format!("model file not found: {name}")));
    }
    for r in FormatRegistry::all() {
        if r.can_open(path) {
            return r.open(path);
        }
    }
    Err(Error::Unsupported(format!(
        "no reader for {} (readers: {:?})",
        path.display(),
        FormatRegistry::ids()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_core::ErrorKind;

    #[test]
    fn missing_file_is_not_found() {
        let missing =
            std::env::temp_dir().join(format!("konyok-loader-missing-{}.gguf", std::process::id()));
        let error = open_weights(&missing).expect_err("a missing file must fail");
        assert_eq!(error.kind(), ErrorKind::NotFound);
        assert_eq!(error.kind().http_status(), 404);
        match &error {
            Error::NotFound(message) => assert_eq!(
                message,
                &format!(
                    "model file not found: {}",
                    missing.file_name().unwrap().to_string_lossy()
                )
            ),
            other => panic!("a missing file must be NotFound, got {other:?}"),
        }
    }

    #[test]
    fn present_file_with_unknown_format_stays_unsupported() {
        let present =
            std::env::temp_dir().join(format!("konyok-loader-present-{}.txt", std::process::id()));
        std::fs::write(&present, b"not a model").unwrap();
        let error = open_weights(&present).expect_err("an unknown format must fail");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert_eq!(error.kind().http_status(), 501);
        std::fs::remove_file(&present).unwrap();
    }
}
