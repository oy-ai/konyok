// SPDX-License-Identifier: Apache-2.0
#![allow(
    missing_docs,
    rustdoc::broken_intra_doc_links,
    rustdoc::redundant_explicit_links
)]

//! `konyok-loader` — layer L2: weight storage and the declarative architecture registry.
//!
//! * [`source`]: the [`WeightSource`] trait every file format implements (tensor listing, zero-copy
//!   raw bytes, unified [`Metadata`]), and [`open_weights`] which picks a [`FormatReader`] plugin.
//! * [`gguf`], [`safetensors`]: the two M1 readers (mmap via [`mmap::map_file`]).
//! * [`arch`]: [`ArchSpec`], a TOML-declared architecture description: how to detect it,
//!   where each hyper-parameter lives, the per-layer block kinds and the tensor-name templates per
//!   block kind. Model plugins embed theirs with `include_str!` — this is what makes "adding a model =
//!   one plugin crate, no core edits" work, and what removes the per-model special cases that made
//!   llama.cpp model bring-up painful.
//! * [`mxfp8`]: the lossless load-time repack of FP8-QAT BF16 matrices into MXFP8.
//! * [`transform`]: weight-transform plugins, detected from metadata, that attach per-tensor input
//!   transforms (Prism's Hadamard folding) without any architecture code knowing about them.

pub mod arch;
pub mod gguf;
pub mod header;
pub mod mmap;
pub mod mxfp8;
pub mod safetensors;
pub mod shards;
pub mod source;
pub mod transform;

pub use arch::{ArchSpec, ResolvedArch};
pub use source::{
    FormatReader, FormatRegistry, MetaValue, Metadata, Place, RawTensor, WeightSource, open_weights,
};

/// The minimal multi-shard GGUF model reader shared by the model plugins
/// (`plugins/konyok-model-deepseek41/src/gguf.rs`, `plugins/konyok-model-qwen4exp/src/gguf.rs`):
/// metadata of the first shard, tensor infos of every shard, tensor bytes as zero-copy slices of
/// the mmaps. `GgufFile` refuses tensors whose type the quant registry does not know (the IQ
/// family, MXFP4) and has no split support; this reader sizes tensors with [`model_gguf::block_layout`].
/// The mmaps share the page cache with any other process mapping the same files (llama.cpp serving
/// the same model), so mapping the 400 GB model costs no extra memory for pages already resident.
pub mod model_gguf {
    use crate::gguf::{GgufFile, GgufTensorInfo, escape_name};
    use crate::mmap::map_file;
    use crate::source::{MetaValue, WeightSource};
    use konyok_core::{Error, Result, SharedBytes};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    /// `(elements per block, bytes per block)` of a ggml tensor type used by the model plugins
    /// (the union of the two former per-plugin `quant::block_layout` tables).
    pub fn block_layout(ty: u32) -> Option<(usize, usize)> {
        Some(match ty {
            0 => (1, 4),
            1 => (1, 2),
            2 => (32, 18),
            6 => (32, 22),
            7 => (32, 24),
            8 => (32, 34),
            11 => (256, 110),
            12 => (256, 144),
            13 => (256, 176),
            14 => (256, 210),
            16 => (256, 66),
            17 => (256, 74),
            18 => (256, 98),
            20 => (32, 18),
            21 => (256, 110),
            22 => (256, 82),
            23 => (256, 136),
            30 => (1, 2),
            39 => (32, 17),
            24 => (1, 1),
            25 => (1, 2),
            26 => (1, 4),
            27 => (1, 8),
            28 => (1, 8),
            _ => return None,
        })
    }
    /// One metadata value.
    #[derive(Debug, Clone, PartialEq)]
    pub enum Val {
        U(u64),
        I(i64),
        F(f64),
        B(bool),
        S(String),
        A(Vec<Val>),
    }

    impl Val {
        pub fn as_u64(&self) -> Option<u64> {
            match self {
                Val::U(v) => Some(*v),
                Val::I(v) if *v >= 0 => Some(*v as u64),
                Val::B(b) => Some(u64::from(*b)),
                _ => None,
            }
        }
        pub fn as_i64(&self) -> Option<i64> {
            match self {
                Val::U(v) => i64::try_from(*v).ok(),
                Val::I(v) => Some(*v),
                _ => None,
            }
        }
        pub fn as_f64(&self) -> Option<f64> {
            match self {
                Val::F(v) => Some(*v),
                Val::U(v) => Some(*v as f64),
                Val::I(v) => Some(*v as f64),
                _ => None,
            }
        }
        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Val::B(b) => Some(*b),
                Val::U(v) => Some(*v != 0),
                _ => None,
            }
        }
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Val::S(s) => Some(s),
                _ => None,
            }
        }
        pub fn as_arr(&self) -> Option<&[Val]> {
            match self {
                Val::A(a) => Some(a),
                _ => None,
            }
        }
    }

    /// A tensor of one shard.
    #[derive(Debug, Clone)]
    pub struct TensorInfo {
        pub name: String,
        /// ggml order (`ne[0]` fastest).
        pub ne: Vec<u64>,
        pub ty: u32,
        shard: usize,
        /// Absolute byte offset in the shard file.
        start: usize,
        len: usize,
    }

    impl TensorInfo {
        /// Elements per row (`ne[0]`).
        pub fn ne0(&self) -> usize {
            self.ne[0] as usize
        }
        /// Number of rows (product of `ne[1..]`).
        pub fn n_rows(&self) -> usize {
            self.ne[1..].iter().product::<u64>() as usize
        }
    }

    /// Every shard of one model.
    #[derive(Debug)]
    pub struct Gguf {
        pub paths: Vec<PathBuf>,
        maps: Vec<SharedBytes>,
        pub meta: BTreeMap<String, Val>,
        pub tensors: BTreeMap<String, TensorInfo>,
    }

    fn val(v: MetaValue) -> Val {
        match v {
            MetaValue::Bool(b) => Val::B(b),
            MetaValue::Int(i) => Val::I(i),
            MetaValue::UInt(u) => Val::U(u),
            MetaValue::Float(f) => Val::F(f),
            MetaValue::Str(s) => Val::S(s),
            MetaValue::Array(a) => Val::A(a.into_iter().map(val).collect()),
        }
    }

    /// One parsed shard: its metadata and tensor infos, with every size checked.
    #[derive(Debug)]
    pub struct Shard {
        pub meta: BTreeMap<String, Val>,
        pub tensors: Vec<TensorInfo>,
        pub bytes: SharedBytes,
    }

    /// Parse one shard image. The header goes through konyok-loader's hardened GGUF parser (bounded counts,
    /// lengths and metadata size, `n_dims <= 4`, no zero dimensions, checked element counts, aligned
    /// strictly increasing offsets); this reader then sizes the tensors with its own block layouts
    /// (types konyok-quant does not register) using checked arithmetic and refuses any tensor that runs
    /// past the next one or past the end of the file.
    pub fn parse_shard(path: &Path, bytes: SharedBytes, shard: usize) -> Result<Shard> {
        let f = GgufFile::from_bytes(path, bytes.clone())?;
        let data = f.data_offset() as u64;
        let file_len = bytes.len() as u64;
        let mut infos: Vec<&GgufTensorInfo> = f.tensor_infos().values().collect();
        infos.sort_by_key(|t| t.offset);
        let mut tensors = Vec::with_capacity(infos.len());
        for (i, t) in infos.iter().enumerate() {
            let name = escape_name(&t.name);
            let ty = t.ggml_type.0;
            let (blck, bsize) = block_layout(ty)
                .ok_or_else(|| Error::Unsupported(format!("{name}: ggml type {ty}")))?;
            let (blck, bsize) = (blck as u64, bsize as u64);
            if t.ne[0] % blck != 0 {
                return Err(Error::Format(format!(
                    "{name}: row of {} values is not a multiple of the type-{ty} block size {blck}",
                    t.ne[0]
                )));
            }
            let n: u64 = t.ne.iter().product();
            let len = (n / blck)
                .checked_mul(bsize)
                .ok_or_else(|| Error::Format(format!("{name}: byte size overflows")))?;
            let start = data
                .checked_add(t.offset)
                .ok_or_else(|| Error::Format(format!("{name}: offset overflows")))?;
            let end = start
                .checked_add(len)
                .ok_or_else(|| Error::Format(format!("{name}: end overflows")))?;
            let limit = match infos.get(i + 1) {
                Some(next) => data.saturating_add(next.offset),
                None => file_len,
            };
            if end > limit || end > file_len {
                return Err(Error::Format(format!(
                    "{name}: {len} bytes at {start} run past the next tensor or the end of the file"
                )));
            }
            let usz = |v: u64| {
                usize::try_from(v).map_err(|_| Error::Format(format!("{name}: too large")))
            };
            tensors.push(TensorInfo {
                name: t.name.clone(),
                ne: t.ne.clone(),
                ty,
                shard,
                start: usz(start)?,
                len: usz(len)?,
            });
        }
        let meta = f
            .metadata()
            .0
            .iter()
            .map(|(k, v)| (k.clone(), val(v.clone())))
            .collect();
        Ok(Shard {
            meta,
            tensors,
            bytes,
        })
    }

    /// The shard paths of a split model given its first shard (or a single-file model).
    pub fn shard_paths(first: &Path) -> Vec<PathBuf> {
        let s = first.to_string_lossy();
        if let Some(i) = s.rfind("-00001-of-") {
            let tail = &s[i + 10..];
            if let Some(n) = tail
                .strip_suffix(".gguf")
                .and_then(|n| n.parse::<usize>().ok())
            {
                return (1..=n)
                    .map(|k| PathBuf::from(format!("{}-{:05}-of-{:05}.gguf", &s[..i], k, n)))
                    .collect();
            }
        }
        vec![first.to_path_buf()]
    }

    impl Gguf {
        pub fn open(first: &Path) -> Result<Gguf> {
            let paths = shard_paths(first);
            if paths.len() > 4096 {
                return Err(Error::Format(format!(
                    "{}: too many shards",
                    first.display()
                )));
            }
            let mut maps = Vec::new();
            let mut meta = BTreeMap::new();
            let mut tensors = BTreeMap::new();
            for (si, p) in paths.iter().enumerate() {
                let sh = parse_shard(p, map_file(p)?, si)?;
                if si == 0 {
                    meta = sh.meta;
                }
                for t in sh.tensors {
                    let name = t.name.clone();
                    if tensors.insert(name.clone(), t).is_some() {
                        return Err(Error::Format(format!(
                            "{}: duplicate tensor {}",
                            p.display(),
                            escape_name(&name)
                        )));
                    }
                }
                maps.push(sh.bytes);
            }
            Ok(Gguf {
                paths,
                maps,
                meta,
                tensors,
            })
        }

        /// `(shard, absolute byte offset in the shard file, byte length)` of `t`.
        pub fn place(&self, t: &TensorInfo) -> (usize, usize, usize) {
            (t.shard, t.start, t.len)
        }

        /// The whole mmap of shard `i` (page-aligned base).
        pub fn shard_map(&self, i: usize) -> &[u8] {
            self.maps[i].as_slice()
        }

        /// The shard file of `t` and the tensor's byte offset in it (reads past the mmap).
        pub fn file_of(&self, t: &TensorInfo) -> (&Path, usize) {
            (&self.paths[t.shard], t.start)
        }

        pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
            &self.maps[t.shard].as_slice()[t.start..t.start + t.len]
        }

        pub fn get(&self, name: &str) -> Result<&TensorInfo> {
            self.tensors
                .get(name)
                .ok_or_else(|| Error::NotFound(format!("tensor {name}")))
        }

        pub fn opt(&self, name: &str) -> Option<&TensorInfo> {
            self.tensors.get(name)
        }

        pub fn m(&self, key: &str) -> Result<&Val> {
            self.meta
                .get(key)
                .ok_or_else(|| Error::NotFound(format!("metadata {key}")))
        }
    }

    /// ggml type id of F32.
    pub const GGML_F32: u32 = 0;

    /// Collects every shape mismatch of a model, then fails with all of them.
    #[derive(Debug)]
    pub struct ShapeCheck<'a> {
        g: &'a Gguf,
        errs: Vec<String>,
    }

    impl<'a> ShapeCheck<'a> {
        pub fn new(g: &'a Gguf) -> Self {
            ShapeCheck {
                g,
                errs: Vec::new(),
            }
        }

        fn check(&mut self, name: &str, t: &TensorInfo, ne: &[usize], ty: Option<u32>) {
            let want: Vec<u64> = ne.iter().map(|&d| d as u64).collect();
            if t.ne != want {
                self.errs.push(format!(
                    "{}: shape {:?}, expected {want:?}",
                    escape_name(name),
                    t.ne
                ));
            }
            if let Some(ty) = ty
                && t.ty != ty
            {
                self.errs.push(format!(
                    "{}: ggml type {}, expected {ty}",
                    escape_name(name),
                    t.ty
                ));
            }
        }

        /// `name` must exist with exactly `ne` (ggml order: `ne[0]` is the row length).
        pub fn req(&mut self, name: &str, ne: &[usize]) {
            match self.g.tensors.get(name) {
                Some(t) => self.check(name, t, ne, None),
                None => self.errs.push(format!("{}: missing", escape_name(name))),
            }
        }

        /// As [`Self::req`], and the type must be `ty`.
        pub fn req_ty(&mut self, name: &str, ne: &[usize], ty: u32) {
            match self.g.tensors.get(name) {
                Some(t) => self.check(name, t, ne, Some(ty)),
                None => self.errs.push(format!("{}: missing", escape_name(name))),
            }
        }

        /// `name` is in the file (picks between a fused tensor and its parts).
        pub fn has(&self, name: &str) -> bool {
            self.g.tensors.contains_key(name)
        }

        /// If `name` exists it must have exactly `ne`.
        pub fn opt(&mut self, name: &str, ne: &[usize]) {
            if let Some(t) = self.g.tensors.get(name) {
                self.check(name, t, ne, None);
            }
        }

        /// If `name` exists it must have exactly `ne` and type `ty`.
        pub fn opt_ty(&mut self, name: &str, ne: &[usize], ty: u32) {
            if let Some(t) = self.g.tensors.get(name) {
                self.check(name, t, ne, Some(ty));
            }
        }

        /// Record a failed invariant.
        pub fn fail(&mut self, msg: String) {
            self.errs.push(msg);
        }

        /// `Err` listing the first mismatches, if any.
        pub fn finish(self) -> Result<()> {
            if self.errs.is_empty() {
                return Ok(());
            }
            let n = self.errs.len();
            let head: Vec<&str> = self.errs.iter().take(8).map(String::as_str).collect();
            Err(Error::Format(format!(
                "model does not match its hyper-parameters ({n} problems): {}",
                head.join("; ")
            )))
        }
    }

    /// `v` (the value of metadata key `what`) must lie in `lo..=hi`.
    pub fn bounded(what: &str, v: usize, lo: usize, hi: usize) -> Result<usize> {
        if v < lo || v > hi {
            return Err(Error::Format(format!(
                "{what} = {v}, must be in {lo}..={hi}"
            )));
        }
        Ok(v)
    }

    /// `v` must be a finite, positive number.
    pub fn finite_pos(what: &str, v: f32) -> Result<f32> {
        if !(v.is_finite() && v > 0.0) {
            return Err(Error::Format(format!(
                "{what} = {v}, must be finite and > 0"
            )));
        }
        Ok(v)
    }

    /// `n` small F32 tensors (norms, biases) must hold finite values: a NaN router bias alone steers
    /// every expert choice and used to produce out-of-range expert ids on the GPU.
    pub fn finite_f32(g: &Gguf, names: &[String]) -> Result<()> {
        for n in names {
            let Some(t) = g.tensors.get(n) else { continue };
            if t.ty != GGML_F32 || t.len > (64 << 20) {
                continue;
            }
            if let Some(i) = g
                .bytes(t)
                .as_chunks::<4>()
                .0
                .iter()
                .position(|b| !f32::from_le_bytes(*b).is_finite())
            {
                return Err(Error::Format(format!(
                    "{}: element {i} is not finite",
                    escape_name(n)
                )));
            }
        }
        Ok(())
    }
}
