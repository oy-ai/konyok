// SPDX-License-Identifier: Apache-2.0

//! The disk tier of a [`DeviceDecode`] model's prompt cache: what an entry holds ([`Stored`]),
//! what a file must match ([`model_ident`]), the writer thread and the tier itself.

use crate::disk::{Indexed, Size, Store, Turn};
use crate::keys::Key;
use crate::memory::Hold;
use crate::snap::{FileState, Held, Parked, PromptCache, Refusal};
use konyok_core::{Error, Result};
use konyok_graph::{DeviceDecode, SectionLayout, Snap};
use konyok_tokenizer::TokenId;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::Instant;

/// `prompt_cache_disk_mib` unless the model entry says otherwise.
const DISK_MIB: u64 = 32 << 10;
/// `prompt_cache_disk_min_tokens` unless the model entry says otherwise.
const MIN_TOKENS: u64 = 128 << 10;
/// `prompt_cache_disk_free_mib` unless the model entry says otherwise.
const FREE_MIB: u64 = 20 << 10;

/// `[model.options.extra]` knobs of the disk tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskOpts {
    /// The model's own directory: `prompt_cache_dir`, then its id.
    pub dir: PathBuf,
    /// What its files must match besides [`crate::disk::FORMAT`]: the model's files, everything
    /// that shapes its state, what the engine computes ([`probe_states`]).
    pub identity: String,
    /// Bytes its files may take at most (`prompt_cache_disk_mib`), and less when the disk has less
    /// for them beyond [`DiskOpts::free_floor`], as things stand at each write.
    pub budget: usize,
    /// Nothing is written that would leave the disk fewer free bytes
    /// (`prompt_cache_disk_free_mib`).
    pub free_floor: u64,
    /// Shorter conversations get no file, and one that goes on is written again after as many new
    /// positions: a crash costs no more reading than that (`prompt_cache_disk_min_tokens`).
    pub min_tokens: usize,
}

impl DiskOpts {
    /// From `[model.options.extra]` of model `id`; `None` unless `prompt_cache_disk` is `true` and
    /// `prompt_cache_dir` names a directory: the directory alone writes nothing. `identity`
    /// is the caller's.
    pub fn from_extra(extra: &serde_json::Value, id: &str, identity: String) -> Option<DiskOpts> {
        let on = extra.get("prompt_cache_disk")?.as_bool()?;
        let root = extra.get("prompt_cache_dir")?.as_str().filter(|_| on)?;
        let number = |key: &str, otherwise: u64| {
            extra
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(otherwise)
        };
        let name: String = id
            .bytes()
            .map(|byte| match byte {
                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' => char::from(byte).into(),
                other => format!("%{other:02x}"),
            })
            .collect();
        (!root.is_empty() && !name.is_empty()).then(|| DiskOpts {
            dir: Path::new(root).join(name),
            identity,
            budget: (number("prompt_cache_disk_mib", DISK_MIB) << 20) as usize,
            free_floor: number("prompt_cache_disk_free_mib", FREE_MIB) << 20,
            min_tokens: number("prompt_cache_disk_min_tokens", MIN_TOKENS) as usize,
        })
    }
}

/// Chunks of a prompt [`probe_states`] runs: the first from nothing, the second on what it left.
const PROBE_CHUNKS: usize = 2;

/// What the states of this build are, bit for bit: a digest of those a fixed prompt leaves on the
/// first sequence of `dev`, which has to be free and is empty afterwards. A build whose kernels
/// round otherwise, or keep their states in another way, has another one; one that computes the same
/// goes on with the files of the build before.
pub fn probe_states(dev: &mut dyn DeviceDecode) -> Result<String> {
    let chunk = dev.chunk().max(1);
    let count = (PROBE_CHUNKS * chunk).min(dev.n_ctx().saturating_sub(1));
    let vocabulary = dev.n_vocab().clamp(1, PROBE_VOCABULARY);
    let tokens: Vec<TokenId> = (0..count)
        .map(|at| (at * PROBE_STRIDE % vocabulary) as TokenId)
        .collect();
    dev.select(0)?;
    dev.truncate(0);
    dev.set_idle(0, false);
    let digest = probe_with(dev, &tokens, chunk);
    dev.truncate(0);
    dev.set_idle(0, true);
    digest
}

/// The tokens of [`probe_states`]: below this, this far apart.
const PROBE_VOCABULARY: usize = 20_011;
const PROBE_STRIDE: usize = 7919;

fn probe_with(dev: &mut dyn DeviceDecode, tokens: &[TokenId], chunk: usize) -> Result<String> {
    if !dev.claim(tokens.len() + 1)? {
        return Err(Error::Busy("no room to try the states".into()));
    }
    for part in tokens.chunks(chunk) {
        dev.prefill(part, None, false, None, &[])?;
    }
    let end = dev.snapshot_point().unwrap_or(dev.pos()).min(dev.pos());
    if end == 0 {
        return Err(Error::Unsupported(
            "a prompt of whole chunks leaves no state to go on from".into(),
        ));
    }
    let snap = dev.export(0, end)?;
    Ok(format!("{end} {}", crate::disk::digest(&snap)))
}

/// The system that compiles and runs the kernels, without its version: no state is kept there
/// ([`crate::disk::Store::free_bytes`]).
#[cfg(not(unix))]
pub fn system() -> String {
    format!("{} {}", std::env::consts::OS, std::env::consts::ARCH)
}

/// The system that compiles and runs the kernels.
#[cfg(unix)]
pub fn system() -> String {
    let system = rustix::system::uname();
    [
        system.sysname(),
        system.release(),
        system.version(),
        system.machine(),
    ]
    .map(|part| part.to_string_lossy())
    .join(" ")
}

/// A prompt cache snapshot: a slot (host copy) or a file.
#[derive(Debug, Clone)]
pub enum Stored {
    Mem(Arc<Snap>),
    Disk(Arc<DiskRef>),
}

/// The host copy of a snapshot whose file is not written yet, with the memory it is charged to.
#[derive(Debug, Clone)]
pub struct Waiting {
    pub snap: Arc<Snap>,
    pub hold: Option<Arc<Hold>>,
}

/// A snapshot a request is about to go on from, read ahead of it; an error is the request's too.
#[derive(Debug, Clone)]
pub struct Fetched {
    pub snap: std::result::Result<Arc<Snap>, Arc<Error>>,
    /// The memory it is charged to.
    pub hold: Option<Arc<Hold>>,
}

/// The files of a conversation at one position.
#[derive(Debug)]
pub struct DiskRef {
    pub path: PathBuf,
    /// Where they are read.
    pub store: Store,
    /// Positions of the snapshot.
    pub hi: usize,
    pub size: Size,
    /// [`crate::disk::Indexed::by_rows`].
    pub by_rows: bool,
    /// What the writer has not written yet: all of the snapshot, or what follows the positions the
    /// files hold.
    pub pending: Mutex<Option<Waiting>>,
    /// Closes when the writer is done with `pending`, whatever came of it.
    pub written: Mutex<mpsc::Receiver<()>>,
    /// [`DiskRef::keep`].
    pub fetched: Mutex<Option<Fetched>>,
}

impl DiskRef {
    /// The snapshot from the host copy, the files, or both. A write that replaces one by the other
    /// meanwhile is waited for.
    pub fn read(&self, layout: &[SectionLayout]) -> Result<Snap> {
        let mut waited = false;
        loop {
            let waiting = self
                .pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            let Some(Waiting { snap, .. }) = waiting else {
                return self.store.read(&self.path, self.hi);
            };
            if snap.lo == 0 || !self.by_rows {
                return Ok(Snap::clone(&snap));
            }
            let joined = self
                .store
                .read(&self.path, snap.lo)
                .and_then(|base| crate::disk::join(&base, &snap, layout));
            if joined.is_ok() || waited {
                return joined;
            }
            let written = self.written.lock().unwrap_or_else(PoisonError::into_inner);
            waited = written.recv().is_err();
        }
    }

    /// Have `fetched` ready for the request that goes on from it.
    pub fn keep(&self, fetched: Option<Fetched>) {
        *self.fetched.lock().unwrap_or_else(PoisonError::into_inner) = fetched;
    }

    fn fetched(&self) -> Option<Fetched> {
        self.fetched
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// An error once more, of the same kind where it matters ([`crate::disk::is_wrong`]).
fn again(error: &Error) -> Error {
    match error {
        Error::Io { context, source } => Error::io(
            context.clone(),
            std::io::Error::new(source.kind(), source.to_string()),
        ),
        other => Error::Format(other.to_string()),
    }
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
    fn in_memory(&self) -> bool {
        match self {
            Stored::Mem(_) => true,
            Stored::Disk(file) => file.fetched().is_some(),
        }
    }
    /// A file nobody read ahead is read here, which holds up the device.
    fn load(&self, dev: &mut dyn DeviceDecode, p: usize) -> Result<()> {
        match self {
            Stored::Mem(s) => dev.import(s, p),
            Stored::Disk(file) => match file.fetched() {
                Some(fetched) => dev.import(&*fetched.snap.map_err(|error| again(&error))?, p),
                None => {
                    let layout = dev.snapshot_layout();
                    dev.import(&file.read(&layout)?, p)
                }
            },
        }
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
        /// [`Parked::sequence`].
        keys: Vec<Key>,
        prompt_len: usize,
        snap: Arc<Snap>,
        /// [`crate::disk::Turn::from`].
        from: Option<usize>,
        to: Arc<DiskRef>,
        /// The other end of [`DiskRef::written`]: dropped with the job.
        done: mpsc::Sender<()>,
    },
    Remove(PathBuf),
}

/// What a [`Writer`] did since it was started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WriteStats {
    /// Bytes written.
    pub bytes: u64,
    /// Bytes written today (UTC), before a restart too.
    pub today: u64,
    pub errors: u64,
}

#[derive(Debug, Default)]
struct Queue {
    /// Files not written yet and the bytes of their snapshots.
    files: usize,
    bytes: usize,
    /// Files that were not written, until [`DiskTier::settle`].
    failed: Vec<PathBuf>,
    /// The last attempt failed or found no room, and no turn has ended since.
    paused: bool,
    /// The writer's thread is gone.
    gone: bool,
    stats: WriteStats,
    /// The day `stats.today` is of, since 1970.
    day: u64,
}

/// The queue as the writer's thread and its owner see it.
#[derive(Debug, Default)]
struct Progress {
    queue: Mutex<Queue>,
    written: Condvar,
}

impl Progress {
    /// The queue is counters and a list, whole after every statement that changes it.
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Writes (and deletes) snapshot files on a thread of its own, in order.
#[derive(Debug)]
pub struct Writer {
    tx: Option<mpsc::Sender<WJob>>,
    thread: Option<std::thread::JoinHandle<()>>,
    progress: Arc<Progress>,
    free_floor: u64,
    /// The directory is this process's while the writer lives.
    _lock: Option<std::fs::File>,
}

/// Whether the disk of `store` keeps `floor` free bytes after another `bytes`.
fn has_room(store: &Store, bytes: usize, floor: u64) -> Result<()> {
    let free = store.free_bytes()?;
    if free < floor.saturating_add(bytes as u64) {
        return Err(Error::OutOfMemory(format!(
            "{free} bytes are free on the disk, {bytes} more would leave less than {floor}"
        )));
    }
    Ok(())
}

/// Days since 1970 (UTC).
fn day_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs() / 86_400)
}

/// The file that keeps the bytes of the day across restarts: `<day> <bytes>`.
fn day_file(store: &Store) -> PathBuf {
    store.dir.join("written")
}

impl Queue {
    /// Book `bytes` written on `day`.
    fn wrote(&mut self, bytes: u64, day: u64) {
        if self.day != day {
            self.stats.today = 0;
            self.day = day;
        }
        self.stats.today += bytes;
        self.stats.bytes += bytes;
    }

    fn stats(&self, day: u64) -> WriteStats {
        WriteStats {
            today: if self.day == day { self.stats.today } else { 0 },
            ..self.stats
        }
    }
}

/// What the writer's thread writes with.
struct Desk {
    store: Store,
    free_floor: u64,
    layout: Vec<SectionLayout>,
    progress: Arc<Progress>,
}

impl Desk {
    /// Write one turn and book the result; from then on a restore reads the files.
    fn write(
        &self,
        (keys, prompt_len): (&[Key], usize),
        snap: &Snap,
        from: Option<usize>,
        to: &DiskRef,
    ) {
        let start = Instant::now();
        let turn = Turn {
            keys,
            prompt_len,
            snap,
            layout: if to.by_rows { &self.layout } else { &[] },
            from,
        };
        let bytes = crate::disk::estimate(keys.len(), snap.bytes());
        let written = has_room(&self.store, bytes, self.free_floor)
            .and_then(|()| self.store.write(&to.path, &turn));
        match &written {
            Ok(size) => tracing::info!(
                positions = snap.hi,
                before = from.unwrap_or(0),
                bytes = size,
                seconds = start.elapsed().as_secs_f64(),
                "prompt cache: wrote a snapshot"
            ),
            Err(error) => tracing::warn!(%error, "prompt cache: a snapshot was not written"),
        }
        *to.pending.lock().unwrap_or_else(PoisonError::into_inner) = None;
        let mut queue = self.progress.lock();
        queue.files -= 1;
        queue.bytes -= snap.bytes();
        match written {
            Ok(size) => queue.wrote(size as u64, day_now()),
            Err(_) => {
                queue.stats.errors += 1;
                queue.paused = true;
                queue.failed.push(to.path.clone());
            }
        }
        let today = format!("{} {}", queue.day, queue.stats.today);
        drop(queue);
        let _ = crate::disk::replace_private(&day_file(&self.store), today.as_bytes());
        self.progress.written.notify_all();
    }

    fn run(&self, jobs: mpsc::Receiver<WJob>) {
        for job in jobs {
            match job {
                WJob::Write {
                    keys,
                    prompt_len,
                    snap,
                    from,
                    to,
                    done,
                } => {
                    self.write((&keys, prompt_len), &snap, from, &to);
                    drop(done);
                }
                WJob::Remove(path) => {
                    let _ = self.store.remove(&path);
                }
            }
        }
    }
}

impl Drop for Desk {
    fn drop(&mut self) {
        self.progress.lock().gone = true;
        self.progress.written.notify_all();
    }
}

impl Writer {
    /// A writer that leaves the disk at least `free_floor` bytes; `lock`: [`Store::lock`],
    /// `layout`: [`DeviceDecode::snapshot_layout`].
    pub fn start(
        store: Store,
        free_floor: u64,
        layout: Vec<SectionLayout>,
        lock: Option<std::fs::File>,
    ) -> Writer {
        let (tx, rx) = mpsc::channel::<WJob>();
        let mut queue = Queue::default();
        if let Ok(text) = std::fs::read_to_string(day_file(&store))
            && let Some((day, bytes)) = text.split_once(' ')
        {
            queue.day = day.parse().unwrap_or(0);
            queue.stats.today = bytes.parse().unwrap_or(0);
        }
        let progress = Arc::new(Progress {
            queue: Mutex::new(queue),
            written: Condvar::new(),
        });
        let desk = Desk {
            store,
            free_floor,
            layout,
            progress: progress.clone(),
        };
        let thread = std::thread::Builder::new()
            .name("konyok-pcache-io".into())
            .spawn(move || desk.run(rx))
            .ok();
        Writer {
            tx: thread.as_ref().map(|_| tx),
            thread,
            progress,
            free_floor,
            _lock: lock,
        }
    }

    pub fn send(&self, job: WJob) {
        let Some(tx) = &self.tx else {
            return;
        };
        if let WJob::Write { snap, .. } = &job {
            let mut queue = self.progress.lock();
            queue.files += 1;
            queue.bytes += snap.bytes();
        }
        let _ = tx.send(job);
    }

    pub fn stats(&self) -> WriteStats {
        self.progress.lock().stats(day_now())
    }

    /// Bytes of the snapshots that wait for their files.
    pub fn backlog(&self) -> usize {
        self.progress.lock().bytes
    }

    fn pause(&self) {
        self.progress.lock().paused = true;
    }

    fn paused(&self) -> bool {
        self.tx.is_none() || self.progress.lock().paused
    }

    /// Wait until every file queued so far is written.
    pub fn wait(&self) {
        let mut queue = self.progress.lock();
        while queue.files > 0 && !queue.gone {
            queue = self
                .progress
                .written
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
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

impl Drop for Writer {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Why a conversation is offered to the files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Occasion {
    /// Its turn ended, and it stays in memory: only a crash would cost it.
    TurnEnded,
    /// It is about to leave the memory.
    Leaving,
}

/// What became of a live sequence ([`DiskTier::persist_live`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Persisted {
    /// Its copy waits for its file.
    Queued,
    /// It is too short, a file covers it, or it can never have one.
    Nothing,
    /// There was no room for the copy or the file.
    Failed,
}

/// The disk tier: the store and its writer.
#[derive(Debug)]
pub struct DiskTier {
    pub store: Store,
    pub writer: Writer,
    /// [`DiskOpts::budget`].
    budget: usize,
    /// [`DeviceDecode::snapshot_layout`].
    layout: Vec<SectionLayout>,
    /// [`DiskOpts::min_tokens`].
    min_tokens: usize,
}

impl DiskTier {
    /// The tier of `opts` for a device whose snapshots have `layout`; `cache` lists the
    /// conversations that are there (their indexes and keys are read, not their states). Those of
    /// another model, engine or format and damaged ones are deleted.
    pub fn open(
        opts: &DiskOpts,
        cache: &mut PromptCache<Key, Stored>,
        layout: Vec<SectionLayout>,
    ) -> Result<DiskTier> {
        let shape = crc32fast::hash(format!("{layout:?}").as_bytes());
        let identity = format!("{}; layout {shape:08x}", opts.identity);
        let store = Store::open(&opts.dir, &identity)?;
        let lock = store.lock()?;
        let tier = DiskTier {
            writer: Writer::start(store.clone(), opts.free_floor, layout.clone(), Some(lock)),
            store,
            budget: opts.budget,
            layout,
            min_tokens: opts.min_tokens,
        };
        cache.keep_evicted = true;
        let (files, rejected) = tier.store.index::<Key>();
        cache.disk_budget = tier.room(files.iter().map(|file| file.size.total()).sum());
        for (path, why) in &rejected {
            tracing::warn!(file = %path.display(), why, "prompt cache: conversation deleted");
        }
        for file in files {
            tier.list(cache, file);
        }
        tier.drain(cache, None);
        tracing::info!(
            conversations = cache.disk_len(),
            bytes = cache.disk_bytes(),
            "prompt cache: snapshots on disk"
        );
        Ok(tier)
    }

    /// List what the files at a path hold; files the cache has no use for are deleted.
    fn list(&self, cache: &mut PromptCache<Key, Stored>, file: Indexed<Key>) {
        let to = DiskRef {
            path: file.path.clone(),
            store: self.store.clone(),
            hi: file.hi,
            size: file.size,
            by_rows: file.by_rows,
            pending: Mutex::new(None),
            written: Mutex::new(mpsc::channel().1),
            fetched: Mutex::new(None),
        };
        let listed = cache.add_file(FileState {
            sequence: file.keys,
            prompt_len: file.prompt_len,
            lo: file.lo,
            hi: file.hi,
            snap: Stored::Disk(Arc::new(to)),
            bytes: file.size.total(),
        });
        if !listed {
            self.writer.send(WJob::Remove(file.path));
        }
    }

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

    /// Forget the snapshots that could not be written; what their files held before counts again.
    /// Waits until nothing is being written: a later turn of the conversation may still be queued.
    pub fn settle(&self, cache: &mut PromptCache<Key, Stored>) {
        let failed = {
            let mut queue = self.writer.progress.lock();
            if queue.files > 0 {
                return;
            }
            std::mem::take(&mut queue.failed)
        };
        for path in failed {
            cache.refuse(Refusal::Disk);
            cache.forget_files(|held| matches!(held, Stored::Disk(file) if file.path == path));
            match self.store.find::<Key>(&path) {
                Ok(file) => self.list(cache, file),
                Err(error) if crate::disk::is_wrong(&error) => {
                    self.writer.send(WJob::Remove(path));
                }
                Err(_) => {}
            }
        }
    }

    /// Whether nothing is being written and the last attempt did not just fail.
    pub fn ready(&self) -> bool {
        !self.writer.paused() && self.writer.progress.lock().files == 0
    }

    /// Bytes the files may take when they take `now`: [`DiskOpts::budget`], and never so many that
    /// the disk has less than [`DiskOpts::free_floor`] left.
    fn room(&self, now: usize) -> usize {
        let Ok(free) = self.store.free_bytes() else {
            return self.budget;
        };
        let all = (now as u64 + free).saturating_sub(self.writer.free_floor);
        usize::try_from(all).map_or(self.budget, |all| self.budget.min(all))
    }

    /// Whether `hi` positions of `sequence`, `bytes` on disk, may be written now
    /// ([`PromptCache::admits`]); one that may not is counted.
    fn accepts(
        &self,
        cache: &mut PromptCache<Key, Stored>,
        (sequence, prompt_len): (&[Key], usize),
        hi: usize,
        bytes: usize,
    ) -> bool {
        if self.writer.paused() {
            return false;
        }
        cache.disk_budget = self.room(cache.disk_bytes());
        let admitted = cache.admits(sequence, prompt_len, hi, bytes);
        if !admitted {
            tracing::info!(
                positions = hi,
                bytes,
                room = cache.disk_budget,
                files = cache.disk_bytes(),
                "prompt cache: no room on disk for a conversation beside those in use"
            );
            cache.refuse(Refusal::Disk);
        }
        admitted
    }

    /// The file for `sequence`: another sequence of the same name keeps its own.
    fn path_for(&self, cache: &PromptCache<Key, Stored>, sequence: &[Key]) -> PathBuf {
        let plain = self.store.path_for(sequence);
        let taken = |path: &Path| {
            cache.any_file(|held| matches!(held, Stored::Disk(file) if file.path == path))
        };
        let mut path = plain.clone();
        let mut copy = 1;
        while taken(&path) {
            path = plain.with_extension(format!("{copy}.hhpc"));
            copy += 1;
        }
        path
    }

    /// The files the next turn `sequence` of a conversation is written to: positions `[0, hi)`.
    fn base_of(
        &self,
        cache: &PromptCache<Key, Stored>,
        sequence: &[Key],
        hi: usize,
    ) -> Option<Arc<DiskRef>> {
        match cache.file_to_extend(sequence, hi) {
            Some(Stored::Disk(base)) => Some(base.clone()),
            _ => None,
        }
    }

    /// Whether `hi` positions of `sequence` are worth a write: they are many, and so are those its
    /// files lack, unless it is about to leave the memory ([`DiskOpts::min_tokens`]).
    fn worth(
        &self,
        cache: &PromptCache<Key, Stored>,
        sequence: &[Key],
        hi: usize,
        occasion: Occasion,
    ) -> bool {
        let written = || self.base_of(cache, sequence, hi).map_or(0, |base| base.hi);
        hi >= self.min_tokens
            && (occasion == Occasion::Leaving || hi - written() >= self.min_tokens)
    }

    /// Queue `parked` for a file, unless one covers it or the disk has no room. Its snapshot holds
    /// all rows, or those after the ones the files of its conversation have. Returns the bytes
    /// that will be written.
    fn write(
        &self,
        cache: &mut PromptCache<Key, Stored>,
        parked: Parked<Key, Arc<Snap>>,
        occasion: Occasion,
    ) -> Option<usize> {
        let sequence = parked.sequence();
        let covered = cache.file_covers(&sequence, parked.prompt.len(), parked.hi);
        let bytes = crate::disk::estimate(sequence.len(), parked.snap.bytes());
        let named = (&sequence[..], parked.prompt.len());
        if covered
            || !self.worth(cache, &sequence, parked.hi, occasion)
            || !self.accepts(cache, named, parked.hi, bytes)
        {
            return None;
        }
        self.queue(cache, parked, sequence)
    }

    /// [`DiskTier::write`] of an accepted snapshot; `sequence`: [`Parked::sequence`].
    fn queue(
        &self,
        cache: &mut PromptCache<Key, Stored>,
        parked: Parked<Key, Arc<Snap>>,
        sequence: Vec<Key>,
    ) -> Option<usize> {
        let prompt_len = parked.prompt.len();
        let snap = &parked.snap;
        let base = self
            .base_of(cache, &sequence, parked.hi)
            .filter(|base| !base.by_rows || snap.lo == 0 || snap.lo == base.hi);
        let by_rows = base
            .as_ref()
            .map_or(snap.lo == 0 && !self.layout.is_empty(), |base| base.by_rows);
        let from = base.as_ref().map(|base| base.hi);
        let layout = if by_rows { &self.layout[..] } else { &[] };
        let more = match crate::disk::split(snap, layout, from.unwrap_or(0)) {
            Ok(more) => more,
            Err(error) => {
                tracing::warn!(%error, "prompt cache: a snapshot cannot be written");
                return None;
            }
        };
        let before = base.as_ref().map_or(0, |base| base.size.rows);
        let bytes = crate::disk::estimate(sequence.len() - from.unwrap_or(0), more.total());
        let path = match &base {
            Some(base) => base.path.clone(),
            None => self.path_for(cache, &sequence),
        };
        let kept = (parked.hi - from.unwrap_or(0)) * crate::disk::KEY_BYTES + more.rows;
        let size = Size {
            rows: before + kept,
            state: bytes - kept,
        };
        let (done, written) = mpsc::channel();
        let to = Arc::new(DiskRef {
            path: path.clone(),
            store: self.store.clone(),
            hi: parked.hi,
            size,
            by_rows,
            pending: Mutex::new(Some(Waiting {
                snap: snap.clone(),
                hold: parked.hold,
            })),
            written: Mutex::new(written),
            fetched: Mutex::new(None),
        });
        let listed = cache.add_file(FileState {
            sequence: sequence.clone(),
            prompt_len,
            lo: if by_rows { 0 } else { parked.lo },
            hi: parked.hi,
            snap: Stored::Disk(to.clone()),
            bytes: size.total(),
        });
        if !listed {
            tracing::warn!(
                bytes = size.total(),
                "prompt cache: a snapshot exceeds prompt_cache_disk_mib"
            );
            return None;
        }
        self.drain(cache, Some(&path));
        self.writer.send(WJob::Write {
            keys: sequence,
            prompt_len,
            snap: parked.snap,
            from,
            to,
            done,
        });
        Some(bytes)
    }

    /// Queue the snapshots the cache evicted for files. Those that wait stay in memory until they
    /// are written, up to the memory the cache itself may take; more are given up.
    pub fn spill(&self, cache: &mut PromptCache<Key, Stored>) {
        for parked in cache.take_evicted() {
            let Parked {
                keys,
                prompt,
                lo,
                hi,
                snap: Stored::Mem(snap),
                hold,
            } = parked
            else {
                continue;
            };
            if self.writer.backlog().saturating_add(snap.bytes()) > cache.opts.budget {
                cache.refuse(Refusal::Backlog);
                continue;
            }
            self.write(
                cache,
                Parked {
                    keys,
                    prompt,
                    lo,
                    hi,
                    snap,
                    hold,
                },
                Occasion::Leaving,
            );
        }
    }

    /// Queue one snapshot the cache holds in memory and no file covers; `false`: there is none
    /// that may be written.
    pub fn persist_parked(&self, cache: &mut PromptCache<Key, Stored>, occasion: Occasion) -> bool {
        cache.unwritten(self.min_tokens).into_iter().any(|parked| {
            let Stored::Mem(snap) = parked.snap else {
                return false;
            };
            let parked = Parked {
                keys: parked.keys,
                prompt: parked.prompt,
                lo: parked.lo,
                hi: parked.hi,
                snap,
                hold: parked.hold,
            };
            self.write(cache, parked, occasion).is_some()
        })
    }

    /// Copy the live sequence to the host, where a request can go on from it, and queue it for a
    /// file (when no file covers it).
    pub fn persist_live(
        &self,
        dev: &mut dyn DeviceDecode,
        keys: &mut Vec<Key>,
        pcache: &mut PromptCache<Key, Stored>,
        occasion: Occasion,
    ) -> Persisted {
        let cur = dev.pos().min(keys.len());
        keys.truncate(cur);
        if pcache.live_private() {
            return Persisted::Nothing;
        }
        let (lo, hi) = match dev.snapshot_point() {
            Some(at) => (0, at.min(cur)),
            None => (pcache.live_range(cur).0, cur),
        };
        let mut parked = Parked {
            keys: keys.clone(),
            prompt: pcache.live_prompt().to_vec(),
            lo,
            hi,
            snap: Arc::new(Snap::default()),
            hold: None,
        };
        let sequence = parked.sequence();
        if hi < pcache.opts.min_tokens.max(1)
            || !self.worth(pcache, &sequence, hi, occasion)
            || parked.prompt.is_empty()
            || pcache.file_covers(&sequence, parked.prompt.len(), hi)
        {
            return Persisted::Nothing;
        }
        let base = self.base_of(pcache, &sequence, hi);
        let start = base
            .as_ref()
            .filter(|base| base.by_rows)
            .map_or(lo, |base| base.hi);
        let expected = dev.snapshot_bytes(start, hi).unwrap_or(0);
        let bytes = crate::disk::estimate(sequence.len(), expected);
        let before = base.as_ref().map_or(0, |base| base.size.rows);
        if self.writer.paused() {
            return Persisted::Failed;
        }
        let named = (&sequence[..], parked.prompt.len());
        if !self.accepts(pcache, named, hi, before + bytes) {
            return Persisted::Nothing;
        }
        parked.hold = match pcache.grant_free(expected) {
            Ok(hold) => hold,
            Err(_) => {
                pcache.refuse(Refusal::Memory);
                return Persisted::Failed;
            }
        };
        let begin = Instant::now();
        match dev.export(start, hi) {
            Ok(snap) => {
                tracing::info!(
                    positions = hi,
                    before = start,
                    bytes = snap.bytes(),
                    seconds = begin.elapsed().as_secs_f64(),
                    "prompt cache: copied a turn from the device"
                );
                parked.snap = Arc::new(snap);
            }
            Err(error) => {
                tracing::warn!(%error, "prompt cache: live sequence not saved");
                pcache.refuse(Refusal::Export);
                return Persisted::Failed;
            }
        }
        match self.queue(pcache, parked, sequence) {
            Some(_) => Persisted::Queued,
            None => Persisted::Failed,
        }
    }

    /// Write nothing until [`DiskTier::resume`]: what was tried failed.
    pub fn pause(&self) {
        self.writer.pause();
    }

    /// Try again: something may have changed.
    pub fn resume(&self) {
        self.writer.progress.lock().paused = false;
    }
}
