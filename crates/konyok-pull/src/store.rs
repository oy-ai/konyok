// SPDX-License-Identifier: Apache-2.0

//! The cache directory.
//!
//! ```text
//! <root>/blobs/sha256/<hex>                       content-addressed files (written by rename only)
//! <root>/partial/<id>.part[.state]               downloads in progress (resumable)
//! <root>/snapshots/hf/<org>--<repo>/<commit>/... symlinks to blobs, the repo's own file names
//! <root>/snapshots/ollama/<ns>/<name>/<tag>/model.gguf
//! <root>/snapshots/url/<key>/<file name>
//! <root>/manifests/<key>.json                    one per pulled ref: what `which`/`list`/`rm` read
//! ```
//!
//! A snapshot link may also point into an existing HF hub cache or Ollama store (reused read-only:
//! never written, never deleted by `rm`).

use crate::error::{PullError, Result};
use crate::select::Format;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// One file of a pulled ref.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFile {
    /// Repo-relative path (HF), `model.gguf` (Ollama) or the URL's file name.
    pub path: String,
    pub size: u64,
    pub sha256: String,
    /// The snapshot link, relative to the cache root.
    pub link: PathBuf,
    /// The content: relative to the cache root (our blob store) or absolute (an external store).
    pub blob: PathBuf,
    /// `blob` lives in an external store (HF cache, Ollama): never deleted here.
    #[serde(default)]
    pub external: bool,
}

/// What `pull` recorded for one ref.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// The ref as given (canonical form).
    #[serde(rename = "ref")]
    pub reference: String,
    pub key: String,
    pub source: String,
    pub format: Format,
    /// What the engine opens (GGUF file or snapshot directory), relative to the cache root.
    pub path: PathBuf,
    #[serde(default)]
    pub revision: Option<String>,
    /// The resolved commit (HF) or manifest digest (Ollama).
    #[serde(default)]
    pub commit: Option<String>,
    pub files: Vec<ManifestFile>,
    /// Seconds since the epoch.
    pub pulled_at: u64,
}

impl Manifest {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// 64 hex digits: the only shape a blob name / partial id may have (it becomes a file name).
pub(crate) fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// sha256 hex of a string (keys -> file names).
pub(crate) fn sha256_str(s: &str) -> String {
    use sha2::Digest;
    hex(&sha2::Sha256::digest(s.as_bytes()))
}

pub(crate) fn hex(b: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        let _ = write!(s, "{x:02x}");
    }
    s
}

/// The cache root.
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

fn io(ctx: &Path, e: std::io::Error) -> PullError {
    PullError::io(ctx.display().to_string(), e)
}

impl Store {
    pub fn new(root: impl Into<PathBuf>) -> Store {
        Store { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Create the directories a pull writes into.
    pub(crate) fn ensure(&self) -> Result<()> {
        for d in ["blobs/sha256", "partial", "snapshots", "manifests"] {
            let p = self.root.join(d);
            std::fs::create_dir_all(&p).map_err(|e| io(&p, e))?;
        }
        Ok(())
    }

    pub(crate) fn blob_path(&self, sha256: &str) -> PathBuf {
        self.root.join("blobs/sha256").join(sha256)
    }

    pub(crate) fn partial_path(&self, id: &str) -> PathBuf {
        self.root.join("partial").join(format!("{id}.part"))
    }

    fn manifest_path(&self, key: &str) -> PathBuf {
        self.root
            .join("manifests")
            .join(format!("{}.json", &sha256_str(key)[..24]))
    }

    /// The manifest of `key`, if pulled.
    pub fn manifest(&self, key: &str) -> Result<Option<Manifest>> {
        let p = self.manifest_path(key);
        match std::fs::read(&p) {
            Ok(b) => {
                let m: Manifest = serde_json::from_slice(&b)
                    .map_err(|e| PullError::Protocol(format!("{}: {e}", p.display())))?;
                Ok((m.key == key).then_some(m))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(io(&p, e)),
        }
    }

    /// Every manifest, sorted by ref. Unreadable files are skipped with a warning.
    pub fn manifests(&self) -> Result<Vec<Manifest>> {
        let dir = self.root.join("manifests");
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(io(&dir, e)),
        };
        let mut out = Vec::new();
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().is_none_or(|e| e != "json") {
                continue;
            }
            match std::fs::read(&p)
                .ok()
                .and_then(|b| serde_json::from_slice::<Manifest>(&b).ok())
            {
                Some(m) => out.push(m),
                None => tracing::warn!(path = %p.display(), "unreadable manifest skipped"),
            }
        }
        out.sort_by(|a, b| a.reference.cmp(&b.reference));
        Ok(out)
    }

    /// Write `m` atomically (temp file + rename).
    pub(crate) fn write_manifest(&self, m: &Manifest) -> Result<()> {
        let p = self.manifest_path(&m.key);
        let tmp = p.with_extension("json.tmp");
        let text = serde_json::to_vec_pretty(m)
            .map_err(|e| PullError::Protocol(format!("manifest: {e}")))?;
        std::fs::write(&tmp, text).map_err(|e| io(&tmp, e))?;
        std::fs::rename(&tmp, &p).map_err(|e| io(&p, e))
    }

    /// Absolute path of a root-relative (or absolute) entry.
    pub fn abs(&self, p: &Path) -> PathBuf {
        self.root.join(p)
    }

    /// Are all files of `m` present with their recorded sizes?
    pub fn intact(&self, m: &Manifest) -> bool {
        m.files
            .iter()
            .all(|f| std::fs::metadata(self.abs(&f.link)).is_ok_and(|md| md.len() == f.size))
    }

    /// Point `link` (root-relative) at `target` (absolute), replacing an old link.
    pub(crate) fn link(&self, link: &Path, target: &Path) -> Result<()> {
        let at = self.abs(link);
        if let Some(parent) = at.parent() {
            std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
        }
        match std::fs::symlink_metadata(&at) {
            Ok(_) => std::fs::remove_file(&at).map_err(|e| io(&at, e))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io(&at, e)),
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, &at).map_err(|e| io(&at, e))
        }
        #[cfg(not(unix))]
        {
            std::fs::hard_link(target, &at)
                .or_else(|_| std::fs::copy(target, &at).map(|_| ()))
                .map_err(|e| io(&at, e))
        }
    }

    /// Remove the manifest of `key`, its snapshot links, then every blob of ours no manifest
    /// references any more. Returns the manifest and the bytes freed.
    ///
    /// A link another ref shares (same repo, commit and file) stays.
    pub fn remove(&self, key: &str) -> Result<Option<(Manifest, u64)>> {
        let Some(m) = self.manifest(key)? else {
            return Ok(None);
        };
        let mp = self.manifest_path(key);
        std::fs::remove_file(&mp).map_err(|e| io(&mp, e))?;
        let rest = self.manifests()?;
        for f in &m.files {
            if rest
                .iter()
                .any(|o| o.files.iter().any(|g| g.link == f.link))
            {
                continue;
            }
            let at = self.abs(&f.link);
            let _ = std::fs::remove_file(&at);
            self.prune_dirs(at.parent());
        }
        let freed = self.gc()?;
        Ok(Some((m, freed)))
    }

    /// Remove empty directories upwards, stopping at `snapshots/`.
    fn prune_dirs(&self, mut dir: Option<&Path>) {
        let stop = self.root.join("snapshots");
        while let Some(d) = dir {
            if !d.starts_with(&stop) || d == stop {
                break;
            }
            if std::fs::remove_dir(d).is_err() {
                break;
            }
            dir = d.parent();
        }
    }

    /// Delete our blobs no manifest references; returns the bytes freed.
    pub fn gc(&self) -> Result<u64> {
        let live: std::collections::BTreeSet<PathBuf> = self
            .manifests()?
            .iter()
            .flat_map(|m| {
                m.files
                    .iter()
                    .filter(|f| !f.external)
                    .map(|f| self.abs(&f.blob))
            })
            .collect();
        let dir = self.root.join("blobs/sha256");
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return Ok(0);
        };
        let mut freed = 0;
        for ent in rd.flatten() {
            let p = ent.path();
            if !live.contains(&p) {
                let n = ent.metadata().map(|m| m.len()).unwrap_or(0);
                if std::fs::remove_file(&p).is_ok() {
                    freed += n;
                }
            }
        }
        Ok(freed)
    }
}

/// Free bytes for an unprivileged user on the volume holding `path`.
pub fn free_space(path: &Path) -> Result<u64> {
    #[cfg(unix)]
    {
        let st = ::rustix::fs::statvfs(path).map_err(|e| io(path, e.into()))?;
        Ok(st.f_bavail.saturating_mul(st.f_frsize))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_space_reads_the_volume() {
        let free = free_space(&std::env::temp_dir()).unwrap();
        assert!(free > 0);
        assert!(free_space(Path::new("/definitely/not/here")).is_err());
    }
}
