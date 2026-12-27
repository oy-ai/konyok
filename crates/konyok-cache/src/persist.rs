// SPDX-License-Identifier: Apache-2.0

//! The disk tier of a [`DeviceDecode`] model's prompt cache: what an entry holds ([`Stored`]),
//! what a file must match ([`model_ident`]), the writer thread and the tier itself. Contract of
//! M3 W5-03 (`ds:serve.rs` `Stored`, `model_ident`, `Writer`, `DiskTier`); stubs until it lands.

use crate::disk::{DiskSnap, Store};
use crate::keys::Key;
use crate::snap::{Held, PromptCache};
use konyok_core::{Error, Result};
use konyok_graph::{DeviceDecode, Snap};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

/// A prompt cache snapshot: a slot (host copy) or a file.
#[derive(Debug, Clone)]
pub enum Stored {
    Mem(Arc<Snap>),
    Disk(Arc<DiskRef>),
}

/// A snapshot file; `pending` holds the host copy until the writer has written it.
#[derive(Debug)]
pub struct DiskRef {
    pub path: PathBuf,
    /// Where it is read.
    pub store: Store,
    pub pending: Mutex<Option<Arc<Snap>>>,
}

impl Held for Stored {
    fn new(s: Snap) -> Self {
        Stored::Mem(Arc::new(s))
    }
    fn bytes(&self) -> usize {
        match self {
            Stored::Mem(s) => s.bytes(),
            Stored::Disk(_) => 0,
        }
    }
    fn load(&self, dev: &mut dyn DeviceDecode, p: usize) -> Result<()> {
        match self {
            Stored::Mem(s) => dev.import(s, p),
            Stored::Disk(r) => {
                let pending = r.pending.lock().ok().and_then(|g| g.clone());
                let s = match pending {
                    Some(s) => s,
                    None => {
                        let t0 = Instant::now();
                        let (s, _, _) = r.store.read::<Key, Snap>(&r.path)?;
                        eprintln!(
                            "konyok-cache: prompt cache: read {} positions ({:.2} GB) from {} in {:.3}s",
                            s.hi,
                            s.bytes() as f64 / 1e9,
                            r.path.display(),
                            t0.elapsed().as_secs_f64()
                        );
                        Arc::new(s)
                    }
                };
                dev.import(&s, p)
            }
        }
    }
}

/// `meta` = `lo`, `hi`, then the model's own integers; the sections are the model's.
impl DiskSnap for Snap {
    fn meta(&self) -> Vec<u64> {
        let mut m = vec![self.lo as u64, self.hi as u64];
        m.extend_from_slice(&self.meta);
        m
    }
    fn sections(&self) -> Vec<Cow<'_, [u8]>> {
        self.sections
            .iter()
            .map(|b| Cow::Borrowed(&b[..]))
            .collect()
    }
    fn rebuild(meta: &[u64], sections: Vec<Vec<u8>>) -> Result<Self> {
        let bad = || Error::Format("prompt cache file: sections do not match its meta".into());
        let [lo, hi] = *meta.get(..2).ok_or_else(bad)? else {
            return Err(bad());
        };
        let (lo, hi) = (lo as usize, hi as usize);
        if lo > hi {
            return Err(bad());
        }
        Ok(Snap {
            lo,
            hi,
            meta: meta[2..].to_vec(),
            sections,
        })
    }
}

/// What a snapshot file must match: the model's files (name, size, mtime; every shard of a split
/// GGUF) and each attached file (`(kind, path)`, e.g. the drafter, the vision projector).
pub fn model_ident(model: &Path, attached: &[(&str, Option<&Path>)]) -> String {
    let file = |p: &Path| -> String {
        let md = std::fs::metadata(p).ok();
        let mt = md
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        format!(
            "{} {} {}",
            p.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
            md.map_or(0, |m| m.len()),
            mt
        )
    };
    let name = model.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let mut files = vec![file(model)];
    if let Some(i) = name.find("-00001-of-")
        && let Some(n) = name[i + 10..]
            .strip_suffix(".gguf")
            .and_then(|n| n.parse::<usize>().ok())
    {
        for k in 2..=n {
            let shard = format!("{}-{k:05}-of-{}", &name[..i], &name[i + 10..]);
            files.push(file(&model.with_file_name(shard)));
        }
    }
    let mut id = format!("model [{}]", files.join(", "));
    for (kind, p) in attached {
        id.push_str(&format!(" {kind} [{}]", p.map_or("none".into(), file)));
    }
    id
}

/// A job of the [`Writer`].
#[derive(Debug)]
pub enum WJob {
    Write {
        keys: Vec<Key>,
        prompt_len: usize,
        snap: Arc<Snap>,
        to: Arc<DiskRef>,
    },
    Remove(PathBuf),
}

/// Writes (and deletes) snapshot files on a thread of its own, in order.
#[derive(Debug)]
pub struct Writer {
    tx: Option<mpsc::Sender<WJob>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Writer {
    pub fn start(store: Store) -> Writer {
        let (tx, rx) = mpsc::channel::<WJob>();
        let thread = std::thread::Builder::new()
            .name("konyok-pcache-io".into())
            .spawn(move || {
                for j in rx {
                    match j {
                        WJob::Write {
                            keys,
                            prompt_len,
                            snap,
                            to,
                        } => {
                            let t0 = Instant::now();
                            match store.write(
                                &to.path, &keys, prompt_len, snap.lo, snap.hi, &*snap,
                            ) {
                                Ok(n) => {
                                    let s = t0.elapsed().as_secs_f64();
                                    eprintln!(
                                        "konyok-cache: prompt cache: wrote {} positions ({:.2} GB) to {} in {:.3}s ({:.1} GB/s)",
                                        snap.hi,
                                        n as f64 / 1e9,
                                        to.path.display(),
                                        s,
                                        n as f64 / 1e9 / s.max(1e-9)
                                    );
                                }
                                Err(e) => eprintln!(
                                    "konyok-cache: prompt cache: writing {} failed: {e}",
                                    to.path.display()
                                ),
                            }
                            if let Ok(mut g) = to.pending.lock() {
                                *g = None;
                            }
                        }
                        WJob::Remove(p) => {
                            let _ = std::fs::remove_file(&p);
                        }
                    }
                }
            })
            .ok();
        Writer {
            tx: thread.as_ref().map(|_| tx),
            thread,
        }
    }

    pub fn send(&self, j: WJob) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(j);
        }
    }

    /// Wait for every queued job.
    pub fn finish(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The disk tier: the store, its writer and the idle delay before the live sequence is written.
#[derive(Debug)]
pub struct DiskTier {
    pub store: Store,
    pub writer: Writer,
    pub persist_ms: u64,
}

impl DiskTier {
    /// Delete the files of the snapshots the cache dropped (not `keep`, a file just rewritten).
    pub fn drain(&self, pcache: &mut PromptCache<Key, Stored>, keep: Option<&Path>) {
        for d in pcache.take_dropped() {
            if let Stored::Disk(r) = d
                && keep != Some(r.path.as_path())
            {
                self.writer.send(WJob::Remove(r.path.clone()));
            }
        }
    }

    /// Queue `snap` (positions `keys`) for a file, unless one covers it already. Returns its bytes.
    pub fn add(
        &self,
        pcache: &mut PromptCache<Key, Stored>,
        keys: &[Key],
        prompt_len: usize,
        snap: Arc<Snap>,
    ) -> Option<usize> {
        let prompt_len = prompt_len.min(keys.len());
        if pcache.disk_covers(keys, prompt_len) {
            return None;
        }
        let bytes = crate::disk::estimate(keys.len(), snap.bytes());
        let path = self.store.path_for(keys);
        let to = Arc::new(DiskRef {
            path: path.clone(),
            store: self.store.clone(),
            pending: Mutex::new(Some(snap.clone())),
        });
        let lo = snap.lo;
        if !pcache.add_disk(
            keys.to_vec(),
            prompt_len,
            lo,
            Stored::Disk(to.clone()),
            bytes,
        ) {
            eprintln!(
                "konyok-cache: prompt cache: a {} GB snapshot exceeds prompt_cache_disk_mib",
                bytes as f64 / 1e9
            );
            return None;
        }
        self.writer.send(WJob::Write {
            keys: keys.to_vec(),
            prompt_len,
            snap,
            to,
        });
        self.drain(pcache, Some(&path));
        Some(bytes)
    }

    /// Copy the live sequence to the host and queue it for a file (when no file covers it).
    pub fn persist_live(
        &self,
        dev: &mut dyn DeviceDecode,
        keys: &mut Vec<Key>,
        pcache: &mut PromptCache<Key, Stored>,
    ) {
        let cur = dev.pos().min(keys.len());
        keys.truncate(cur);
        let (lo, prompt_len) = pcache.live_range(cur);
        if cur < pcache.opts.min_tokens.max(1) || pcache.disk_covers(keys, prompt_len.min(cur)) {
            return;
        }
        let t0 = Instant::now();
        match dev.export(lo, cur) {
            Ok(s) => {
                let copy = t0.elapsed().as_secs_f64();
                if self.add(pcache, keys, prompt_len, Arc::new(s)).is_some() {
                    eprintln!(
                        "konyok-cache: prompt cache: live sequence ({cur} positions) copied for disk in {copy:.3}s"
                    );
                }
            }
            Err(e) => eprintln!("konyok-cache: prompt cache: live sequence not saved: {e}"),
        }
    }
}
