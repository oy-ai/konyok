// SPDX-License-Identifier: Apache-2.0

//! Durable prompt cache snapshots: the files behind the disk tier of [`crate::snap`], so a TTL
//! unload, a restart or a crash no longer costs the next turn of a long conversation its prefill.
//!
//! One snapshot per file `<dir>/<hash of its keys>-<positions>.hhpc`, written atomically (a
//! `.tmp-*` file, `fsync`, `rename`, `fsync` of the directory):
//!
//! ```text
//! "HHPCACHE" | format u32 | header length u32 | header (text, `k=v` lines) | header crc32
//! | keys (n_keys x KEY_BYTES) | payload sections
//! ```
//!
//! The header names the snapshot (`lo`, `hi`, `prompt_len`), the section lengths and `meta`
//! integers of the snapshot type ([`DiskSnap`]), the crc32 of the keys and of the payload, and
//! `ident`: the model's files (path, size, mtime), the engine's state layout and [`FORMAT`]. A
//! file of another format, model or layout, with a bad crc or a wrong length is rejected (and
//! deleted when the directory is indexed), so it never restores garbage. Indexing reads the
//! headers and keys only; the payload is read (and its crc checked) when a request restores it.

use konyok_core::{Error, Result};
use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// File format version: bump it whenever the meaning of a section changes.
pub const FORMAT: u32 = 1;
const MAGIC: &[u8; 8] = b"HHPCACHE";
const EXT: &str = "hhpc";
/// Bytes of one encoded key.
pub const KEY_BYTES: usize = 16;
const MAX_HEADER: usize = 1 << 20;

/// A sequence position's identity on disk.
pub trait DiskKey: Sized {
    fn encode(&self) -> [u8; KEY_BYTES];
    fn decode(b: &[u8; KEY_BYTES]) -> Option<Self>;
}

/// A snapshot as byte sections plus a few integers.
pub trait DiskSnap: Sized {
    fn meta(&self) -> Vec<u64>;
    fn sections(&self) -> Vec<Cow<'_, [u8]>>;
    fn rebuild(meta: &[u64], sections: Vec<Vec<u8>>) -> Result<Self>;
}

/// A snapshot file found by [`Store::index`].
#[derive(Debug, Clone)]
pub struct Indexed<K> {
    pub path: PathBuf,
    pub keys: Vec<K>,
    pub prompt_len: usize,
    pub lo: usize,
    pub hi: usize,
    pub bytes: usize,
    pub mtime: SystemTime,
}

/// A snapshot directory for one model identity.
#[derive(Debug, Clone)]
pub struct Store {
    pub dir: PathBuf,
    ident: String,
}

struct Header {
    ident: String,
    lo: usize,
    hi: usize,
    prompt_len: usize,
    n_keys: usize,
    meta: Vec<u64>,
    secs: Vec<usize>,
    keys_crc: u32,
    payload_crc: u32,
}

impl Header {
    fn text(&self) -> String {
        let j = |v: &mut dyn Iterator<Item = String>| v.collect::<Vec<_>>().join(",");
        format!(
            "ident={}\nlo={}\nhi={}\nprompt_len={}\nn_keys={}\nmeta={}\nsecs={}\nkeys_crc={}\npayload_crc={}\n",
            self.ident.replace('\n', " "),
            self.lo,
            self.hi,
            self.prompt_len,
            self.n_keys,
            j(&mut self.meta.iter().map(u64::to_string)),
            j(&mut self.secs.iter().map(usize::to_string)),
            self.keys_crc,
            self.payload_crc
        )
    }

    fn parse(t: &str) -> Option<Header> {
        let mut m = std::collections::HashMap::new();
        for l in t.lines() {
            let (k, v) = l.split_once('=')?;
            m.insert(k, v);
        }
        let n = |k: &str| m.get(k)?.parse::<usize>().ok();
        let list = |k: &str| -> Option<Vec<u64>> {
            let v = m.get(k)?;
            if v.is_empty() {
                return Some(Vec::new());
            }
            v.split(',').map(|x| x.parse().ok()).collect()
        };
        Some(Header {
            ident: (*m.get("ident")?).to_string(),
            lo: n("lo")?,
            hi: n("hi")?,
            prompt_len: n("prompt_len")?,
            n_keys: n("n_keys")?,
            meta: list("meta")?,
            secs: list("secs")?.into_iter().map(|x| x as usize).collect(),
            keys_crc: m.get("keys_crc")?.parse().ok()?,
            payload_crc: m.get("payload_crc")?.parse().ok()?,
        })
    }

    fn total(&self, hlen: usize) -> usize {
        16 + hlen + 4 + self.n_keys * KEY_BYTES + self.secs.iter().sum::<usize>()
    }
}

fn crc_of<'a>(parts: impl Iterator<Item = &'a [u8]>) -> u32 {
    use rayon::prelude::*;
    const CH: usize = 16 << 20;
    let mut h = crc32fast::Hasher::new();
    for p in parts {
        let pieces: Vec<crc32fast::Hasher> = p
            .par_chunks(CH)
            .map(|c| {
                let mut h = crc32fast::Hasher::new();
                h.update(c);
                h
            })
            .collect();
        for c in pieces {
            h.combine(&c);
        }
    }
    h.finalize()
}

fn bad(path: &Path, why: &str) -> Error {
    Error::Format(format!("prompt cache file {}: {why}", path.display()))
}

/// The file name of a snapshot of `keys`.
pub fn file_name<K: Hash>(keys: &[K]) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    keys.hash(&mut h);
    format!("{:016x}-{}.{EXT}", h.finish(), keys.len())
}

/// Bytes a snapshot file of `n_keys` keys and `payload` bytes takes (within a header's length).
pub fn estimate(n_keys: usize, payload: usize) -> usize {
    4096 + n_keys * KEY_BYTES + payload
}

impl Store {
    /// The store at `dir` (created when missing) for snapshots of `ident`.
    pub fn open(dir: &Path, ident: &str) -> Result<Store> {
        std::fs::create_dir_all(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
        Ok(Store {
            dir: dir.to_path_buf(),
            ident: format!("{ident}; pcache format {FORMAT}").replace('\n', " "),
        })
    }

    pub fn path_for<K: Hash>(&self, keys: &[K]) -> PathBuf {
        self.dir.join(file_name(keys))
    }

    /// Write a snapshot atomically; returns the file's bytes.
    pub fn write<K: DiskKey, S: DiskSnap>(
        &self,
        path: &Path,
        keys: &[K],
        prompt_len: usize,
        lo: usize,
        hi: usize,
        snap: &S,
    ) -> Result<usize> {
        let kb: Vec<u8> = keys.iter().flat_map(|k| k.encode()).collect();
        let secs = snap.sections();
        let h = Header {
            ident: self.ident.clone(),
            lo,
            hi,
            prompt_len,
            n_keys: keys.len(),
            meta: snap.meta(),
            secs: secs.iter().map(|s| s.len()).collect(),
            keys_crc: crc_of(std::iter::once(&kb[..])),
            payload_crc: crc_of(secs.iter().map(|s| &s[..])),
        };
        let text = h.text();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| bad(path, "no file name"))?;
        let tmp = self.dir.join(format!(".tmp-{name}-{}", std::process::id()));
        let io = |e| Error::io(tmp.display().to_string(), e);
        let r = (|| -> Result<usize> {
            let mut f = std::fs::File::create(&tmp).map_err(io)?;
            let mut head = Vec::with_capacity(20 + text.len());
            head.extend_from_slice(MAGIC);
            head.extend_from_slice(&FORMAT.to_le_bytes());
            head.extend_from_slice(&(text.len() as u32).to_le_bytes());
            head.extend_from_slice(text.as_bytes());
            head.extend_from_slice(&crc_of(std::iter::once(text.as_bytes())).to_le_bytes());
            f.write_all(&head).map_err(io)?;
            f.write_all(&kb).map_err(io)?;
            for s in &secs {
                f.write_all(s).map_err(io)?;
            }
            f.sync_all().map_err(io)?;
            Ok(h.total(text.len()))
        })();
        let n = match r {
            Ok(n) => n,
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        };
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            Error::io(path.display().to_string(), e)
        })?;
        if let Ok(d) = std::fs::File::open(&self.dir) {
            let _ = d.sync_all();
        }
        Ok(n)
    }

    /// Read a file's header and keys; `Err` names why it is rejected.
    fn read_head<K: DiskKey>(
        &self,
        path: &Path,
        f: &mut std::fs::File,
    ) -> Result<(Header, Vec<K>)> {
        let len = f
            .metadata()
            .map_err(|e| Error::io(path.display().to_string(), e))?
            .len() as usize;
        let mut b = [0u8; 16];
        f.read_exact(&mut b)
            .map_err(|_| bad(path, "shorter than its header"))?;
        if &b[..8] != MAGIC {
            return Err(bad(path, "not a prompt cache file"));
        }
        let fmt = u32::from_le_bytes(b[8..12].try_into().unwrap_or_default());
        if fmt != FORMAT {
            return Err(bad(
                path,
                &format!("format {fmt}, this engine reads {FORMAT}"),
            ));
        }
        let hlen = u32::from_le_bytes(b[12..16].try_into().unwrap_or_default()) as usize;
        if hlen > MAX_HEADER || 20 + hlen > len {
            return Err(bad(path, "header length"));
        }
        let mut t = vec![0u8; hlen + 4];
        f.read_exact(&mut t)
            .map_err(|_| bad(path, "truncated header"))?;
        let crc = u32::from_le_bytes(t[hlen..].try_into().unwrap_or_default());
        if crc_of(std::iter::once(&t[..hlen])) != crc {
            return Err(bad(path, "header crc"));
        }
        let h = std::str::from_utf8(&t[..hlen])
            .ok()
            .and_then(Header::parse)
            .ok_or_else(|| bad(path, "header"))?;
        if h.ident != self.ident {
            return Err(bad(path, &format!("another model or layout ({})", h.ident)));
        }
        if h.total(hlen) != len {
            return Err(bad(
                path,
                &format!("{len} bytes, the header says {}", h.total(hlen)),
            ));
        }
        if h.lo > h.hi || h.n_keys < h.hi || h.prompt_len > h.n_keys {
            return Err(bad(path, "inconsistent positions"));
        }
        let mut kb = vec![0u8; h.n_keys * KEY_BYTES];
        f.read_exact(&mut kb)
            .map_err(|_| bad(path, "truncated keys"))?;
        if crc_of(std::iter::once(&kb[..])) != h.keys_crc {
            return Err(bad(path, "keys crc"));
        }
        let keys: Option<Vec<K>> = kb
            .as_chunks::<KEY_BYTES>()
            .0
            .iter()
            .map(K::decode)
            .collect();
        let keys = keys.ok_or_else(|| bad(path, "a key does not decode"))?;
        Ok((h, keys))
    }

    /// Every acceptable snapshot of the directory, oldest first (by mtime). Rejected files and
    /// stale `.tmp-*` files are deleted; returns them with the reason too.
    pub fn index<K: DiskKey>(&self) -> (Vec<Indexed<K>>, Vec<(PathBuf, String)>) {
        let mut ok = Vec::new();
        let mut rejected = Vec::new();
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return (ok, rejected);
        };
        for e in rd.flatten() {
            let path = e.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with(".tmp-") {
                let _ = std::fs::remove_file(&path);
                rejected.push((path, "unfinished write".into()));
                continue;
            }
            if path.extension().is_none_or(|x| x != EXT) {
                continue;
            }
            let r = std::fs::File::open(&path)
                .map_err(|e| Error::io(path.display().to_string(), e))
                .and_then(|mut f| {
                    let (h, keys) = self.read_head::<K>(&path, &mut f)?;
                    let md = f
                        .metadata()
                        .map_err(|e| Error::io(path.display().to_string(), e))?;
                    Ok(Indexed {
                        path: path.clone(),
                        keys,
                        prompt_len: h.prompt_len,
                        lo: h.lo,
                        hi: h.hi,
                        bytes: md.len() as usize,
                        mtime: md.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                    })
                });
            match r {
                Ok(i) => ok.push(i),
                Err(err) => {
                    let _ = std::fs::remove_file(&path);
                    rejected.push((path, err.to_string()));
                }
            }
        }
        ok.sort_by_key(|i: &Indexed<K>| i.mtime);
        (ok, rejected)
    }

    /// Read a whole snapshot (crc checked) and mark it used (mtime: the LRU order across
    /// restarts). Returns the snapshot with its `(lo, hi)`.
    pub fn read<K: DiskKey, S: DiskSnap>(&self, path: &Path) -> Result<(S, usize, usize)> {
        let mut f =
            std::fs::File::open(path).map_err(|e| Error::io(path.display().to_string(), e))?;
        let (h, _keys) = self.read_head::<K>(path, &mut f)?;
        let mut secs = Vec::with_capacity(h.secs.len());
        for &n in &h.secs {
            let mut v = vec![0u8; n];
            f.read_exact(&mut v)
                .map_err(|_| bad(path, "truncated payload"))?;
            secs.push(v);
        }
        if crc_of(secs.iter().map(|v| &v[..])) != h.payload_crc {
            return Err(bad(path, "payload crc"));
        }
        let _ = f.set_modified(SystemTime::now());
        Ok((S::rebuild(&h.meta, secs)?, h.lo, h.hi))
    }
}
