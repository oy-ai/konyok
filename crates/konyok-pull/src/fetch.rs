// SPDX-License-Identifier: Apache-2.0

//! One file into the blob store: resumable (HTTP Range), parallel chunks, verified, renamed
//! atomically.
//!
//! * The bytes go to `partial/<id>.part` (pre-sized, written with positional writes by up to
//!   `connections` threads, one `Range` request per chunk). `<id>.part.state` records the bytes
//!   done per chunk; it is saved every few MiB and on every exit, so an interrupted pull (network
//!   drop, Ctrl-C, crash) restarts each chunk where it stopped. A chunk whose connection breaks is
//!   retried with backoff from its last byte.
//! * A server that ignores `Range` (answers 200) is downloaded in one stream from the start.
//! * The finished file is hashed: sha256 (and the git blob sha1 for non-LFS HF files) must match
//!   the published digest, else the partial file is deleted and the pull fails (`Integrity`).
//! * Then `fsync` and `rename` into `blobs/sha256/<hex>`: a blob exists only complete and verified.
//! * The `.part` file is locked (`flock`) while a pull writes it: a second pull of the same file
//!   fails `Busy` instead of corrupting it.

use crate::error::{PullError, Result};
use crate::http::{Client, status_error};
use crate::store::{Store, hex};
use crate::{Progress, PullConfig};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// What the published metadata promises about a file.
#[derive(Debug, Clone, Default)]
pub(crate) struct Expect {
    pub size: Option<u64>,
    pub sha256: Option<String>,
    /// Git blob id (`sha1("blob <len>\0" + content)`), for non-LFS HF files.
    pub git_sha1: Option<String>,
    /// The server is known to ignore `Range` (probed): one stream from the start.
    pub no_range: bool,
    /// The server's `ETag` (else `Last-Modified`) when probed: a partial file of an unpinned URL
    /// is resumed only while it is unchanged (nothing else would notice a same-size change).
    pub validator: Option<String>,
}

/// A finished, verified blob.
#[derive(Debug, Clone)]
pub(crate) struct Fetched {
    pub blob: PathBuf,
    pub sha256: String,
    pub size: u64,
    pub downloaded: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct State {
    url_id: String,
    size: u64,
    chunk: u64,
    /// Bytes done per chunk (`ranged`), or one entry for a single stream.
    done: Vec<u64>,
    ranged: bool,
    #[serde(default)]
    validator: Option<String>,
}

impl State {
    fn chunk_range(&self, i: usize) -> (u64, u64) {
        let start = i as u64 * self.chunk;
        (start, (start + self.chunk).min(self.size))
    }
    fn have(&self) -> u64 {
        self.done.iter().sum()
    }
}

fn io(p: &Path, e: std::io::Error) -> PullError {
    PullError::io(p.display().to_string(), e)
}

fn state_path(part: &Path) -> PathBuf {
    let mut s = part.as_os_str().to_owned();
    s.push(".state");
    PathBuf::from(s)
}

fn load_state(p: &Path) -> Option<State> {
    serde_json::from_slice(&std::fs::read(p).ok()?).ok()
}

fn save_state(p: &Path, s: &State) -> Result<()> {
    let tmp = p.with_extension("state.tmp");
    let b = serde_json::to_vec(s).map_err(|e| PullError::Protocol(e.to_string()))?;
    std::fs::write(&tmp, b).map_err(|e| io(&tmp, e))?;
    std::fs::rename(&tmp, p).map_err(|e| io(p, e))
}

#[cfg(unix)]
fn write_at(f: &File, buf: &[u8], off: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(f, buf, off)
}

#[cfg(windows)]
fn write_at(f: &File, mut buf: &[u8], mut off: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(f, buf, off)?;
        buf = &buf[n..];
        off += n as u64;
    }
    Ok(())
}

/// `Content-Range: bytes <a>-<b>/<total>` -> (a, b, total).
fn content_range(v: &str) -> Option<(u64, u64, Option<u64>)> {
    let r = v.trim().strip_prefix("bytes ")?;
    let (span, total) = r.split_once('/')?;
    let (a, b) = span.split_once('-')?;
    let total = if total == "*" {
        None
    } else {
        Some(total.parse().ok()?)
    };
    Some((a.parse().ok()?, b.parse().ok()?, total))
}

/// What a probe learnt about a URL.
#[derive(Debug, Clone, Default)]
pub(crate) struct Probe {
    pub size: Option<u64>,
    pub ranged: bool,
    pub validator: Option<String>,
}

/// Size, Range support and validator, from a one-byte ranged GET (HEAD is not used: the HF CDN
/// signs GETs).
pub(crate) fn probe(client: &Client, url: &str) -> Result<Probe> {
    let resp = client.get(url, &[("Range", "bytes=0-0")])?;
    let st = resp.status().as_u16();
    let hdr = |k: &str| {
        resp.headers()
            .get(k)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    };
    let validator = hdr("etag").or_else(|| hdr("last-modified"));
    match st {
        206 => {
            let cr = hdr("content-range")
                .and_then(|v| content_range(&v))
                .ok_or_else(|| PullError::Protocol(format!("{url}: 206 without Content-Range")))?;
            Ok(Probe {
                size: cr.2,
                ranged: cr.2.is_some(),
                validator,
            })
        }
        200 => Ok(Probe {
            size: hdr("content-length").and_then(|v| v.parse().ok()),
            ranged: false,
            validator,
        }),
        416 => Ok(Probe {
            size: Some(0),
            ranged: false,
            validator,
        }),
        s => Err(status_error(s, url)),
    }
}

struct Job<'a> {
    client: &'a Client,
    url: &'a str,
    file: &'a File,
    state: &'a Mutex<State>,
    state_path: &'a Path,
    abort: &'a AtomicBool,
    progress: &'a dyn Progress,
    cfg: &'a PullConfig,
}

/// Why a chunk attempt stopped.
enum Stop {
    /// Retry from where the chunk is now.
    Retry(PullError),
    /// Give up (bad status, no range support, abort).
    Fatal(PullError),
    /// The server ignored Range: switch to one stream.
    NoRange,
}

impl Job<'_> {
    /// Download chunk `i` (from its `done` offset) with retries.
    fn run_chunk(&self, i: usize) -> Result<(), Stop> {
        let mut attempt = 0u32;
        loop {
            match self.attempt_chunk(i) {
                Ok(()) => return Ok(()),
                Err(Stop::Retry(e)) => {
                    attempt += 1;
                    if attempt > self.cfg.retries || self.abort.load(Ordering::Relaxed) {
                        return Err(Stop::Fatal(e));
                    }
                    tracing::debug!(chunk = i, attempt, error = %e, "retrying chunk");
                    let back = self.cfg.retry_backoff * 2u32.saturating_pow(attempt.min(6) - 1);
                    std::thread::sleep(back);
                }
                Err(other) => return Err(other),
            }
        }
    }

    /// One request for what is missing of chunk `i`. Without Range support it is one stream that
    /// restarts from the first byte. A ranged reply must have the same start and, when it gives
    /// one, the same total: another size is another file. A body that ends early (connection closed
    /// without an error) is retried.
    fn attempt_chunk(&self, i: usize) -> Result<(), Stop> {
        let (start, end, ranged, total) = {
            let mut s = self.state.lock().map_err(|_| Stop::Fatal(poisoned()))?;
            if s.ranged {
                let (a, b) = s.chunk_range(i);
                (a + s.done[i], b, true, s.size)
            } else {
                s.done[i] = 0;
                (0, s.size, false, s.size)
            }
        };
        if start >= end && ranged {
            return Ok(());
        }
        let range = format!("bytes={start}-{}", end.saturating_sub(1));
        let headers: Vec<(&str, &str)> = if ranged {
            vec![("Range", range.as_str())]
        } else {
            Vec::new()
        };
        let resp = self.client.get(self.url, &headers).map_err(|e| match e {
            PullError::Network(_) => Stop::Retry(e),
            other => Stop::Fatal(other),
        })?;
        let st = resp.status().as_u16();
        match st {
            206 => {
                let cr = resp
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .and_then(content_range);
                match cr {
                    Some((a, _, t)) if a == start && t.is_none_or(|t| t == total) => {}
                    _ => {
                        return Err(Stop::Fatal(PullError::Protocol(format!(
                            "{}: Content-Range does not match bytes {start}-/{total}",
                            self.url
                        ))));
                    }
                }
            }
            200 if start == 0 && !ranged => {}
            200 => return Err(Stop::NoRange),
            408 | 429 | 500..=599 => return Err(Stop::Retry(status_error(st, self.url))),
            s => return Err(Stop::Fatal(status_error(s, self.url))),
        }
        let mut body = resp.into_body().into_reader();
        let mut buf = vec![0u8; 1 << 18];
        let mut off = start;
        let mut unsaved = 0u64;
        loop {
            if self.abort.load(Ordering::Relaxed) {
                return Err(Stop::Fatal(PullError::Network("aborted".into())));
            }
            let want = if ranged {
                (end - off).min(buf.len() as u64) as usize
            } else {
                buf.len()
            };
            if want == 0 {
                break;
            }
            let n = match body.read(&mut buf[..want]) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) => {
                    let _ = self.persist();
                    return Err(Stop::Retry(PullError::Network(format!(
                        "{}: {e}",
                        self.url
                    ))));
                }
            };
            write_at(self.file, &buf[..n], off)
                .map_err(|e| Stop::Fatal(PullError::io("write partial file", e)))?;
            off += n as u64;
            {
                let mut s = self.state.lock().map_err(|_| Stop::Fatal(poisoned()))?;
                s.done[i] += n as u64;
            }
            self.progress.advance(n as u64);
            unsaved += n as u64;
            if unsaved >= 8 << 20 {
                unsaved = 0;
                self.persist().map_err(Stop::Fatal)?;
            }
        }
        self.persist().map_err(Stop::Fatal)?;
        if off < end {
            return Err(Stop::Retry(PullError::Network(format!(
                "{}: body ended at {off} of {end}",
                self.url
            ))));
        }
        Ok(())
    }

    /// Saved under the lock: the workers share one state file (and its temp file).
    fn persist(&self) -> Result<()> {
        let s = self.state.lock().map_err(|_| poisoned())?;
        save_state(self.state_path, &s)
    }
}

fn poisoned() -> PullError {
    PullError::Protocol("download state lock poisoned".into())
}

/// Hash the whole of `file`, open at `path` (sha256, plus the git blob sha1 when asked). Takes the
/// open file because Windows lets nobody else read a locked one, not even this process through a
/// second handle.
fn hash_file(mut file: &File, path: &Path, git: bool) -> Result<(String, Option<String>, u64)> {
    use sha1::Digest as _;
    file.seek(SeekFrom::Start(0)).map_err(|e| io(path, e))?;
    let len = file.metadata().map_err(|e| io(path, e))?.len();
    let mut h = sha2::Sha256::new();
    let mut g = git.then(|| {
        let mut g = sha1::Sha1::new();
        g.update(format!("blob {len}\0").as_bytes());
        g
    });
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|e| io(path, e))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        if let Some(g) = g.as_mut() {
            g.update(&buf[..n]);
        }
    }
    Ok((hex(&h.finalize()), g.map(|g| hex(&g.finalize())), len))
}

/// Open and `flock` the partial file at `part`, making sure the lock is on the file that is still
/// at that path: a pull that finished meanwhile renamed its (locked) `.part` into the blob store,
/// and locking that inode would let us truncate a verified blob.
fn lock_partial(part: &Path, name: &str) -> Result<File> {
    for _ in 0..8 {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(part)
            .map_err(|e| io(part, e))?;
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(PullError::Busy(format!(
                    "{name} is being downloaded by another process ({})",
                    part.display()
                )));
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(io(part, e)),
        }
        if same_file(&file, part) {
            return Ok(file);
        }
        drop(file);
    }
    Err(PullError::Busy(format!(
        "{name}: the partial file keeps changing under us ({})",
        part.display()
    )))
}

#[cfg(unix)]
fn same_file(f: &File, p: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (f.metadata(), std::fs::metadata(p)) {
        (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_file(_: &File, p: &Path) -> bool {
    p.exists()
}

/// Our verified blob of `sha256`, if present with the expected size.
fn finished_blob(store: &Store, sha256: &str, size: Option<u64>) -> Option<PathBuf> {
    let p = store.blob_path(&sha256.to_ascii_lowercase());
    std::fs::metadata(&p)
        .ok()
        .filter(|m| m.is_file() && size.is_none_or(|n| n == m.len()))
        .map(|_| p)
}

/// Bytes already on disk for partial `id` (for the disk-space check).
pub(crate) fn partial_have(store: &Store, id: &str) -> u64 {
    load_state(&state_path(&store.partial_path(id)))
        .map(|s| s.have())
        .unwrap_or(0)
}

/// What every fetch needs.
#[derive(Clone, Copy)]
pub(crate) struct Env<'a> {
    pub client: &'a Client,
    pub cfg: &'a PullConfig,
    pub store: &'a Store,
    pub progress: &'a dyn Progress,
}

/// Download `url` into the blob store. `id` names the partial file (the expected sha256 when
/// known, so a resume finds it). `name` is for progress output.
///
/// - Another pull may finish this very file while this one waits for the lock: its blob is used.
/// - A resume keeps the old chunking; a different size or validator means another file (or another
///   version of it), so it starts over.
/// - The verified file is renamed into the store after its state file is gone: a pull that opens
///   the `.part` path after the rename must start a new file, not resume a "complete" state over an
///   empty one.
pub(crate) fn fetch(
    env: Env<'_>,
    url: &str,
    id: &str,
    expect: &Expect,
    name: &str,
) -> Result<Fetched> {
    let Env {
        client,
        cfg,
        store,
        progress,
    } = env;
    if !crate::store::is_sha256_hex(id) {
        return Err(PullError::Protocol(format!(
            "{name}: bad partial id {id:?}"
        )));
    }
    let part = store.partial_path(id);
    let sp = state_path(&part);
    let file = lock_partial(&part, name)?;
    if let Some(want) = &expect.sha256
        && let Some(done) = finished_blob(store, want, expect.size)
    {
        let _ = std::fs::remove_file(&part);
        let _ = std::fs::remove_file(&sp);
        drop(file);
        progress.end(name, "cached");
        return Ok(Fetched {
            blob: done,
            sha256: want.to_ascii_lowercase(),
            size: expect.size.unwrap_or(0),
            downloaded: 0,
        });
    }
    let url_id = crate::store::sha256_str(url.split('?').next().unwrap_or(url));
    let mut validator = expect.validator.clone();
    let (size, ranged) = match expect.size {
        Some(n) => (n, !expect.no_range),
        None => {
            let p = probe(client, url)?;
            validator = p.validator;
            match p.size {
                Some(n) => (n, p.ranged),
                None => (0, false),
            }
        }
    };
    let chunk = cfg.chunk_size.max(1 << 20);
    let fresh = |ranged: bool| State {
        url_id: url_id.clone(),
        size,
        chunk,
        done: vec![
            0;
            if ranged {
                size.div_ceil(chunk).max(1) as usize
            } else {
                1
            }
        ],
        ranged,
        validator: validator.clone(),
    };
    let mut state = match load_state(&sp) {
        Some(s)
            if s.size == size
                && size > 0
                && (s.ranged || !ranged)
                && s.validator == validator
                && s.chunk > 0
                && s.done.len()
                    == if s.ranged {
                        size.div_ceil(s.chunk).max(1) as usize
                    } else {
                        1
                    }
                && (0..s.done.len()).all(|i| {
                    !s.ranged || {
                        let (a, b) = s.chunk_range(i);
                        s.done[i] <= b - a
                    }
                }) =>
        {
            if s.url_id != url_id {
                tracing::debug!(name, "resuming from another URL of the same blob");
            }
            s
        }
        _ => {
            file.set_len(0).map_err(|e| io(&part, e))?;
            fresh(ranged)
        }
    };
    let downloaded_before = state.have();
    if size > 0 {
        file.set_len(size).map_err(|e| io(&part, e))?;
    }
    progress.begin(name, size, state.have());
    let mut switched = false;
    loop {
        let pending: Vec<usize> = (0..state.done.len())
            .filter(|&i| {
                if state.ranged {
                    let (a, b) = state.chunk_range(i);
                    state.done[i] < b - a
                } else {
                    true
                }
            })
            .collect();
        if pending.is_empty() || (state.ranged && size == 0) {
            break;
        }
        let shared = Mutex::new(state.clone());
        let abort = AtomicBool::new(false);
        let next = AtomicUsize::new(0);
        let first_err: Mutex<Option<Stop>> = Mutex::new(None);
        let job = Job {
            client,
            url,
            file: &file,
            state: &shared,
            state_path: &sp,
            abort: &abort,
            progress,
            cfg,
        };
        let workers = if state.ranged {
            cfg.connections.clamp(1, 64).min(pending.len())
        } else {
            1
        };
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        if abort.load(Ordering::Relaxed) {
                            return;
                        }
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = pending.get(k) else { return };
                        if let Err(e) = job.run_chunk(i) {
                            abort.store(true, Ordering::Relaxed);
                            if let Ok(mut fe) = first_err.lock()
                                && fe.is_none()
                            {
                                *fe = Some(e);
                            }
                            return;
                        }
                    }
                });
            }
        });
        state = shared.into_inner().map_err(|_| poisoned())?;
        save_state(&sp, &state)?;
        match first_err.into_inner().map_err(|_| poisoned())? {
            None if state.ranged => break,
            None => {
                if size > 0 && state.have() < size {
                    return Err(PullError::Network(format!("{url}: stream ended early")));
                }
                break;
            }
            Some(Stop::NoRange) if !switched => {
                tracing::warn!(name, "server ignores Range: one stream, no resume");
                switched = true;
                file.set_len(0).map_err(|e| io(&part, e))?;
                state = fresh(false);
                if size > 0 {
                    file.set_len(size).map_err(|e| io(&part, e))?;
                }
                progress.begin(name, size, 0);
            }
            Some(Stop::NoRange) => {
                return Err(PullError::Protocol(format!("{url}: Range handling broken")));
            }
            Some(Stop::Fatal(e) | Stop::Retry(e)) => return Err(e),
        }
    }
    let (sha256, git_hash, len) = hash_file(&file, &part, expect.git_sha1.is_some())?;
    let fail = |algo: &'static str, expected: &str, got: &str| {
        let _ = std::fs::remove_file(&part);
        let _ = std::fs::remove_file(&sp);
        Err(PullError::Integrity {
            file: name.to_string(),
            algo,
            expected: expected.to_string(),
            got: got.to_string(),
        })
    };
    if let Some(n) = expect.size
        && n != len
    {
        return fail("size", &n.to_string(), &len.to_string());
    }
    if let Some(want) = &expect.sha256
        && !want.eq_ignore_ascii_case(&sha256)
    {
        return fail("sha256", want, &sha256);
    }
    if let (Some(want), Some(got)) = (&expect.git_sha1, &git_hash)
        && !want.eq_ignore_ascii_case(got)
    {
        return fail("git-sha1", want, got);
    }
    file.sync_all().map_err(|e| io(&part, e))?;
    let _ = std::fs::remove_file(&sp);
    let blob = store.blob_path(&sha256);
    std::fs::rename(&part, &blob).map_err(|e| io(&blob, e))?;
    drop(file);
    progress.end(name, "downloaded");
    Ok(Fetched {
        blob,
        sha256,
        size: len,
        downloaded: len.saturating_sub(downloaded_before),
    })
}

/// Hash an existing file (a blob reused from another store) and compare.
pub(crate) fn verify_existing(path: &Path, expect: &Expect, name: &str) -> Result<String> {
    let file = File::open(path).map_err(|e| io(path, e))?;
    let (sha, git, len) = hash_file(&file, path, expect.git_sha1.is_some())?;
    let mismatch = |algo, e: &str, g: &str| PullError::Integrity {
        file: name.to_string(),
        algo,
        expected: e.to_string(),
        got: g.to_string(),
    };
    if let Some(n) = expect.size
        && n != len
    {
        return Err(mismatch("size", &n.to_string(), &len.to_string()));
    }
    if let Some(w) = &expect.sha256
        && !w.eq_ignore_ascii_case(&sha)
    {
        return Err(mismatch("sha256", w, &sha));
    }
    if let (Some(w), Some(g)) = (&expect.git_sha1, &git)
        && !w.eq_ignore_ascii_case(g)
    {
        return Err(mismatch("git-sha1", w, g));
    }
    Ok(sha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_ranges() {
        assert_eq!(content_range("bytes 0-0/1234"), Some((0, 0, Some(1234))));
        assert_eq!(content_range("bytes 10-19/*"), Some((10, 19, None)));
        assert_eq!(content_range("items 1-2/3"), None);
    }

    /// A pull that opened the `.part` path just before another pull renamed it into the blob
    /// store must not lock (and then truncate) that inode: it gets the file now at the path.
    #[test]
    fn the_lock_is_on_the_file_still_at_the_path() {
        let dir = std::env::temp_dir().join(format!("konyok-pull-lock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let part = dir.join("x.part");
        let blob = dir.join("blob");
        std::fs::write(&part, b"verified").unwrap();
        let early = File::open(&part).unwrap();
        std::fs::rename(&part, &blob).unwrap();
        assert!(!same_file(&early, &part));
        let f = lock_partial(&part, "x").unwrap();
        assert!(same_file(&f, &part));
        assert_eq!(f.metadata().unwrap().len(), 0);
        assert_eq!(std::fs::read(&blob).unwrap(), b"verified");
        drop(f);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
