// SPDX-License-Identifier: Apache-2.0

//! A split GGUF model (`<name>-00001-of-0000N.gguf` .. `-0000N-of-0000N.gguf`) as one
//! [`WeightSource`]: metadata of the first shard, the tensors of all of them, [`Place::file`] = shard.

use crate::gguf::GgufFile;
use crate::source::{
    FormatReader, FormatRegistry, Metadata, Place, RawTensor, WeightSource, sha256_file, sha256_hex,
};
use konyok_core::{Error, Plugin, Result, SharedBytes, register};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The shards of one split GGUF model, opened by [`open`].
#[derive(Debug)]
pub struct ShardSet {
    shards: Vec<GgufFile>,
    /// tensor name -> index of its shard
    owner: BTreeMap<String, usize>,
}

/// The shard paths of a split model given its first shard (or a single-file model).
fn shard_paths(first: &Path) -> Vec<PathBuf> {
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

/// Open every shard of the split model whose first shard is `first`. Errors: more than 4096
/// shards, a missing shard, a tensor in two shards.
pub fn open(first: &Path) -> Result<ShardSet> {
    let paths = shard_paths(first);
    if paths.len() > 4096 {
        return Err(Error::Format(format!(
            "{}: too many shards",
            first.display()
        )));
    }
    let mut shards = Vec::with_capacity(paths.len());
    let mut owner = BTreeMap::new();
    for (si, p) in paths.iter().enumerate() {
        let g = GgufFile::open(p)?;
        for name in g.tensor_infos().keys() {
            if owner.insert(name.clone(), si).is_some() {
                return Err(Error::Format(format!(
                    "{}: duplicate tensor {name:?}",
                    p.display()
                )));
            }
        }
        shards.push(g);
    }
    Ok(ShardSet { shards, owner })
}

/// The shard reader takes `path`, the first shard of a model split in more than one file (the plain
/// `gguf` reader then declines it). A split model still opens as shard 1 alone only if its other
/// shards are missing, which [`open`] reports.
pub(crate) fn claims(path: &Path) -> bool {
    shard_paths(path).len() > 1
}

impl ShardSet {
    fn owner_of(&self, name: &str) -> Result<usize> {
        self.owner
            .get(name)
            .copied()
            .ok_or_else(|| Error::NotFound(format!("tensor {name:?} in {}", self.path().display())))
    }
}

impl WeightSource for ShardSet {
    fn format(&self) -> &'static str {
        "gguf_shards"
    }
    fn path(&self) -> &Path {
        self.shards[0].path()
    }
    fn metadata(&self) -> &Metadata {
        self.shards[0].metadata()
    }
    fn tensor_names(&self) -> Vec<String> {
        self.owner.keys().cloned().collect()
    }
    fn tensor(&self, name: &str) -> Result<RawTensor> {
        self.shards[self.owner_of(name)?].tensor(name)
    }
    /// The sha256 of the sorted `<file name>  <file sha256>` lines, one per shard.
    fn weights_sha256(&self) -> Result<String> {
        let mut lines = Vec::with_capacity(self.shards.len());
        for s in &self.shards {
            let p = s.path();
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned());
            let sum = sha256_file(p).map_err(|e| Error::io(p.display().to_string(), e))?;
            lines.push(format!("{}  {sum}\n", name.unwrap_or_default()));
        }
        lines.sort();
        Ok(sha256_hex(lines.concat().as_bytes()))
    }
    fn files(&self) -> Vec<PathBuf> {
        self.shards.iter().map(|s| s.path().to_path_buf()).collect()
    }
    fn place(&self, name: &str) -> Result<Place> {
        let file = self.owner_of(name)?;
        Ok(Place {
            file,
            ..self.shards[file].place(name)?
        })
    }
    fn file_bytes(&self, file: usize) -> Result<SharedBytes> {
        match self.shards.get(file) {
            Some(s) => s.file_bytes(0),
            None => Err(Error::NotFound(format!(
                "file {file} of {}",
                self.path().display()
            ))),
        }
    }
}

/// The split-GGUF reader plugin (the plain `gguf` reader declines a split model's first shard).
#[derive(Debug)]
pub struct GgufShardsReader;

impl Plugin for GgufShardsReader {
    fn id(&self) -> &'static str {
        "gguf_shards"
    }
    fn description(&self) -> &'static str {
        "split GGUF (<name>-00001-of-N.gguf), every shard mapped zero-copy"
    }
}

impl FormatReader for GgufShardsReader {
    fn can_open(&self, path: &Path) -> bool {
        claims(path)
    }

    fn open(&self, path: &Path) -> Result<Box<dyn WeightSource>> {
        Ok(Box::new(open(path)?))
    }
}

register!(FormatRegistry, GgufShardsReader);
