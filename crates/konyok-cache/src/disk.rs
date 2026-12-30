// SPDX-License-Identifier: Apache-2.0

//! Durable prompt cache snapshots: the files behind the disk tier of [`crate::snap`], so an
//! unload, a restart or a crash no longer costs the next turn of a long conversation its prefill.
//!
//! A conversation is a directory `<hash of its keys>-<positions>.hhpc`, readable by its owner only
//! (the keys and the states are the conversation):
//!
//! ```text
//! rows      one segment after another: the keys of positions [from, to), then of every section
//!           the rows of those positions and the pooled rows they wrote
//! state-<n> what the last prompt has past the snapshot (keys), then of every section the bytes
//!           that are neither: the states as they were left at one position
//! index     "HHPCACHE" | format u32 | length u32 | text (`k=v` lines) | crc32
//! ```
//!
//! What a position wrote does not change while its conversation goes on, so a turn appends one
//! segment to `rows` and writes one new `state` ([`SectionLayout`] tells the two apart). The index
//! is replaced last (`index.tmp`, `fsync`, `rename`) and names the segments, the points a request
//! can go on from (a position, the rest of its prompt, a state) and every checksum. A crash before
//! the rename leaves the conversation as it was: bytes of `rows` past the last segment and a state
//! the index does not name count for nothing and go with the next write or the next start.
//! A point is valid with the segments up to it, so one conversation can keep the states of
//! several turns beside one set of rows; this engine keeps the last one.
//!
//! The index also names the format and the `identity` of the states ([`Store::open`]). A
//! conversation with another one, a bad checksum or a wrong length is deleted when the directory is
//! indexed. Indexing reads the indexes and the keys; rows and states are read, and their
//! checksums compared, when a request restores them.

use konyok_core::{Error, ErrorKind, Result};
use konyok_graph::{SectionLayout, Snap};
use std::hash::{Hash, Hasher};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// File format version: bump it whenever the meaning of a file changes.
pub const FORMAT: u32 = 2;
const MAGIC: &[u8; 8] = b"HHPCACHE";
const EXTENSION: &str = "hhpc";
/// Bytes of one encoded key.
pub const KEY_BYTES: usize = 16;
const MAX_INDEX: usize = 16 << 20;
const INDEX: &str = "index";
const ROWS: &str = "rows";

/// A sequence position's identity on disk.
pub trait DiskKey: Sized {
    fn encode(&self) -> [u8; KEY_BYTES];
    fn decode(b: &[u8; KEY_BYTES]) -> Option<Self>;
}

/// A conversation found by [`Store::index`], at its last point.
#[derive(Debug, Clone)]
pub struct Indexed<K> {
    pub path: PathBuf,
    /// The whole last prompt, at least the positions of the snapshot.
    pub keys: Vec<K>,
    pub prompt_len: usize,
    pub lo: usize,
    pub hi: usize,
    pub size: Size,
    /// Whether the rows are kept apart from the states: the next turn may append to them.
    pub by_rows: bool,
    pub mtime: SystemTime,
}

/// Bytes a conversation takes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Size {
    /// Keys and rows, which stay.
    pub rows: usize,
    /// What the next write replaces.
    pub state: usize,
}

impl Size {
    pub fn total(self) -> usize {
        self.rows + self.state
    }
}

/// One write of [`Store::write`].
#[derive(Debug, Clone, Copy)]
pub struct Turn<'a, K> {
    /// The whole last prompt, at least the positions of `snap`.
    pub keys: &'a [K],
    pub prompt_len: usize,
    pub snap: &'a Snap,
    /// How the sections of `snap` grow; empty: nothing is known of them, they are all state.
    pub layout: &'a [SectionLayout],
    /// The conversation is there with this many of the positions, and they are the same.
    pub from: Option<usize>,
}

/// Where the parts of a section of positions `[lo, hi)` are.
struct Parts {
    /// The rows of positions `[from, hi)`.
    rows: Range<usize>,
    /// The pooled rows the positions `[from, hi)` wrote.
    pooled: Range<usize>,
    /// The rest.
    state: Range<usize>,
}

/// The pooled row that position `at` is part of, in bytes from the first.
fn pooled_before(layout: SectionLayout, at: usize) -> usize {
    at / layout.ratio.max(1) * layout.pooled
}

fn pooled_until(layout: SectionLayout, at: usize) -> usize {
    at.div_ceil(layout.ratio.max(1)) * layout.pooled
}

/// The parts of a section of `len` bytes; `None` when it is too short for its layout.
fn parts_of(
    layout: SectionLayout,
    (lo, hi): (usize, usize),
    from: usize,
    len: usize,
) -> Option<Parts> {
    let rows = hi.checked_sub(lo)?.checked_mul(layout.row)?;
    let state = rows.checked_add(pooled_until(layout, hi))?;
    (state <= len).then(|| Parts {
        rows: from.saturating_sub(lo) * layout.row..rows,
        pooled: rows + pooled_before(layout, from)..state,
        state: state..len,
    })
}

fn layout_at(layout: &[SectionLayout], section: usize) -> SectionLayout {
    layout.get(section).copied().unwrap_or_default()
}

/// The parts of every section of `snap` that positions from `from` on wrote.
fn parts(snap: &Snap, layout: &[SectionLayout], from: usize) -> Result<Vec<Parts>> {
    snap.sections
        .iter()
        .enumerate()
        .map(|(at, section)| {
            parts_of(
                layout_at(layout, at),
                (snap.lo, snap.hi),
                from,
                section.len(),
            )
        })
        .collect::<Option<_>>()
        .ok_or_else(|| Error::Format("a snapshot does not have the layout of its model".into()))
}

/// Bytes of `snap` that a write from position `from` appends and that it replaces.
pub fn split(snap: &Snap, layout: &[SectionLayout], from: usize) -> Result<Size> {
    let mut size = Size::default();
    for part in parts(snap, layout, from)? {
        size.rows += part.rows.len() + part.pooled.len();
        size.state += part.state.len();
    }
    Ok(size)
}

/// `base`, all of positions `[0, base.hi)`, gone on with `next`, which holds the rows from
/// `base.hi` on and the states of its own end.
pub fn join(base: &Snap, next: &Snap, layout: &[SectionLayout]) -> Result<Snap> {
    let foreign = || Error::Format("two snapshots of different layouts".into());
    if base.lo != 0 || next.lo != base.hi || base.sections.len() != next.sections.len() {
        return Err(foreign());
    }
    let before = parts(base, layout, 0)?;
    let after = parts(next, layout, next.lo)?;
    let sections = before
        .iter()
        .zip(&after)
        .enumerate()
        .map(|(at, (old, new))| {
            let (first, last) = (&base.sections[at], &next.sections[at]);
            let whole = pooled_before(layout_at(layout, at), base.hi);
            [
                &first[old.rows.clone()],
                &last[new.rows.clone()],
                &first[old.pooled.start..old.pooled.start + whole],
                &last[new.pooled.start..],
            ]
            .concat()
        })
        .collect();
    Ok(Snap {
        lo: 0,
        hi: next.hi,
        meta: next.meta.clone(),
        sections,
    })
}

/// Positions a turn appended.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Segment {
    to: usize,
    /// Where its keys start in `rows`.
    offset: usize,
    len: usize,
    keys_checksum: u32,
    checksum: u32,
}

/// A position a request can go on from.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Point {
    hi: usize,
    lo: usize,
    prompt_len: usize,
    /// Keys of its prompt past `hi`.
    more_keys: usize,
    /// The number of its state file.
    state: usize,
    keys_checksum: u32,
    checksum: u32,
    /// State bytes of every section.
    lens: Vec<usize>,
    meta: Vec<u64>,
}

impl Point {
    fn bytes(&self) -> Option<usize> {
        self.lens
            .iter()
            .try_fold(self.more_keys.checked_mul(KEY_BYTES)?, |sum, &len| {
                sum.checked_add(len)
            })
    }
}

/// What the `index` file says.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Index {
    identity: String,
    layout: Vec<SectionLayout>,
    segments: Vec<Segment>,
    /// Ascending; at least one.
    points: Vec<Point>,
}

fn list<T: ToString>(values: impl IntoIterator<Item = T>, between: &str) -> String {
    let texts: Vec<String> = values.into_iter().map(|value| value.to_string()).collect();
    texts.join(between)
}

fn numbers<T: std::str::FromStr>(text: &str, between: char) -> Option<Vec<T>> {
    if text.is_empty() {
        return Some(Vec::new());
    }
    text.split(between).map(|part| part.parse().ok()).collect()
}

impl Index {
    fn text(&self) -> String {
        let mut text = format!("identity={}\n", self.identity);
        for of in &self.layout {
            text += &format!("section={}\n", list([of.row, of.ratio, of.pooled], ":"));
        }
        for of in &self.segments {
            let places = list([of.to, of.offset, of.len], ":");
            text += &format!("segment={places}:{}:{}\n", of.keys_checksum, of.checksum);
        }
        for of in &self.points {
            let places = [of.hi, of.lo, of.prompt_len, of.more_keys, of.state];
            text += &format!(
                "point={}:{}:{};{};{}\n",
                list(places, ":"),
                of.keys_checksum,
                of.checksum,
                list(&of.lens, ","),
                list(&of.meta, ",")
            );
        }
        text
    }

    fn parse(text: &str) -> Option<Index> {
        let mut index = Index {
            identity: String::new(),
            layout: Vec::new(),
            segments: Vec::new(),
            points: Vec::new(),
        };
        for line in text.lines() {
            let (name, value) = line.split_once('=')?;
            match name {
                "identity" => index.identity = value.to_string(),
                "section" => {
                    let [row, ratio, pooled] = numbers(value, ':')?.try_into().ok()?;
                    index.layout.push(SectionLayout { row, ratio, pooled });
                }
                "segment" => {
                    let [to, offset, len, keys_checksum, checksum] =
                        numbers::<usize>(value, ':')?.try_into().ok()?;
                    index.segments.push(Segment {
                        to,
                        offset,
                        len,
                        keys_checksum: u32::try_from(keys_checksum).ok()?,
                        checksum: u32::try_from(checksum).ok()?,
                    });
                }
                "point" => {
                    let [places, lens, meta] =
                        value.split(';').collect::<Vec<_>>().try_into().ok()?;
                    let [
                        hi,
                        lo,
                        prompt_len,
                        more_keys,
                        state,
                        keys_checksum,
                        checksum,
                    ] = numbers::<usize>(places, ':')?.try_into().ok()?;
                    index.points.push(Point {
                        hi,
                        lo,
                        prompt_len,
                        more_keys,
                        state,
                        keys_checksum: u32::try_from(keys_checksum).ok()?,
                        checksum: u32::try_from(checksum).ok()?,
                        lens: numbers(lens, ',')?,
                        meta: numbers(meta, ',')?,
                    });
                }
                _ => return None,
            }
        }
        index.consistent().then_some(index)
    }

    /// Whether the segments follow each other and every point ends one.
    fn consistent(&self) -> bool {
        let mut end = (0, 0);
        for of in &self.segments {
            let keys = of
                .to
                .checked_sub(end.0)
                .and_then(|n| n.checked_mul(KEY_BYTES));
            if of.offset != end.1 || keys.is_none_or(|keys| keys == 0 || keys > of.len) {
                return false;
            }
            let Some(next) = of.offset.checked_add(of.len) else {
                return false;
            };
            end = (of.to, next);
        }
        !self.points.is_empty()
            && self.points.is_sorted_by(|a, b| a.hi < b.hi)
            && self.points.iter().all(|of| {
                of.lo <= of.hi
                    && of.prompt_len <= of.hi.saturating_add(of.more_keys)
                    && self.segments.iter().any(|segment| segment.to == of.hi)
                    && of.bytes().is_some()
            })
    }

    /// Positions and bytes of `rows` that count.
    fn end(&self) -> (usize, usize) {
        self.segments
            .last()
            .map_or((0, 0), |of| (of.to, of.offset + of.len))
    }

    fn size(&self, text: usize) -> Size {
        Size {
            rows: self.end().1,
            state: text + self.points.iter().filter_map(Point::bytes).sum::<usize>(),
        }
    }
}

/// The conversations of one kind of states.
#[derive(Debug, Clone)]
pub struct Store {
    pub dir: PathBuf,
    identity: String,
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
    Error::Format(format!("prompt cache {}: {why}", path.display()))
}

/// Whether an error says that the files of a conversation are wrong, and not only out of reach.
pub fn is_wrong(error: &Error) -> bool {
    error.kind() == ErrorKind::Format
}

/// The error of a file that could not be opened or read: a missing or short one is wrong, anything
/// else (rights, too many open files, a disk that does not answer) says nothing about it.
fn unread(path: &Path, why: &str, error: std::io::Error) -> Error {
    match error.kind() {
        std::io::ErrorKind::NotFound
        | std::io::ErrorKind::NotADirectory
        | std::io::ErrorKind::UnexpectedEof => bad(path, why),
        _ => Error::io(path.display().to_string(), error),
    }
}

/// What tells two identities apart, by name only: logs say it, and options may hold secrets.
fn differs(there: &str, here: &str) -> &'static str {
    const PARTS: [(&str, &str); 6] = [
        ("device ", "another device"),
        ("options ", "other load options"),
        ("states ", "another engine version"),
        ("system ", "another system"),
        ("kernels ", "another GPU"),
        ("layout ", "another engine version"),
    ];
    let pair = there.split("; ").zip(here.split("; "));
    let part = pair.into_iter().find(|(there, here)| there != here);
    PARTS
        .iter()
        .find(|(start, _)| part.is_some_and(|(_, here)| here.starts_with(start)))
        .map_or("another model", |(_, name)| *name)
}

/// What `snap` holds, for comparing two of them.
pub fn digest(snap: &Snap) -> String {
    let sections = snap
        .sections
        .iter()
        .map(|bytes| crc_of(std::iter::once(&bytes[..])));
    let meta = snap.meta.iter().flat_map(|word| word.to_le_bytes());
    let checksums = sections.flat_map(u32::to_le_bytes);
    let bytes: Vec<u8> = meta.chain(checksums).collect();
    format!(
        "{}:{:08x}",
        snap.bytes(),
        crc_of(std::iter::once(&bytes[..]))
    )
}

/// The name of a conversation of `keys`.
pub fn file_name<K: Hash>(keys: &[K]) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    keys.hash(&mut h);
    format!("{:016x}-{}.{EXTENSION}", h.finish(), keys.len())
}

/// Bytes a first write of `n_keys` keys and `payload` bytes takes (within an index's length).
pub fn estimate(n_keys: usize, payload: usize) -> usize {
    4096 + n_keys * KEY_BYTES + payload
}

fn encode<K: DiskKey>(keys: &[K]) -> Vec<u8> {
    keys.iter().flat_map(DiskKey::encode).collect()
}

/// The next `count` keys of `file`, whose checksum is `checksum`.
fn read_keys<K: DiskKey>(
    path: &Path,
    file: &mut std::fs::File,
    count: usize,
    checksum: u32,
) -> Result<Vec<K>> {
    let mut bytes = vec![0u8; count * KEY_BYTES];
    file.read_exact(&mut bytes)
        .map_err(|e| unread(path, "truncated keys", e))?;
    if crc_of(std::iter::once(&bytes[..])) != checksum {
        return Err(bad(path, "keys crc"));
    }
    let keys: Option<Vec<K>> = bytes
        .as_chunks::<KEY_BYTES>()
        .0
        .iter()
        .map(K::decode)
        .collect();
    keys.ok_or_else(|| bad(path, "a key does not decode"))
}

fn state_file(path: &Path, number: usize) -> PathBuf {
    path.join(format!("state-{number}"))
}

fn sync_dir(dir: &Path) {
    if let Ok(dir) = std::fs::File::open(dir) {
        let _ = dir.sync_all();
    }
}

fn length(path: &Path) -> Result<usize> {
    std::fs::metadata(path)
        .map(|of| of.len() as usize)
        .map_err(|e| unread(path, "a file is missing", e))
}

/// Delete what a conversation's index does not name.
fn tidy(path: &Path, index: &Index) {
    let named = |name: &str| {
        name == INDEX
            || name == ROWS
            || index
                .points
                .iter()
                .any(|of| name == format!("state-{}", of.state))
    };
    let Ok(entries) = std::fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry.file_name().to_str().is_some_and(named) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// `dir`, made when missing, open to its owner only.
fn create_private(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// How a file only its owner reads is made; one that is there already is an error.
fn private_file() -> std::fs::OpenOptions {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

impl Store {
    /// Take the directory for this process until the returned file is closed: two engines that
    /// index and bound the same files would delete each other's. `Busy`: another one has it.
    pub fn lock(&self) -> Result<std::fs::File> {
        let path = self.dir.join(".lock");
        let io = |e| Error::io(path.display().to_string(), e);
        let file = match private_file().open(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                std::fs::File::open(&path).map_err(io)?
            }
            made => made.map_err(io)?,
        };
        match file.try_lock() {
            Ok(()) => Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => Err(Error::Busy(format!(
                "{} is in use by another process",
                self.dir.display()
            ))),
            Err(std::fs::TryLockError::Error(e)) => Err(io(e)),
        }
    }

    /// Refused: only models with Metal kernels of their own have states to keep, and those need a Mac.
    #[cfg(not(unix))]
    pub fn free_bytes(&self) -> Result<u64> {
        Err(Error::Unsupported(
            "the prompt cache on disk needs macOS or Linux".into(),
        ))
    }

    /// Bytes the disk of the directory still has for this user.
    #[cfg(unix)]
    pub fn free_bytes(&self) -> Result<u64> {
        let disk = rustix::fs::statvfs(&self.dir)
            .map_err(|e| Error::io(self.dir.display().to_string(), e.into()))?;
        Ok(disk.f_bavail.saturating_mul(disk.f_frsize))
    }

    /// The store at `dir` (created when missing) for states of `identity`: everything that has to
    /// be the same for a state to go on.
    pub fn open(dir: &Path, identity: &str) -> Result<Store> {
        create_private(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
        Ok(Store {
            dir: dir.to_path_buf(),
            identity: format!("{identity}; format {FORMAT}").replace(['\n', '\r'], " "),
        })
    }

    pub fn path_for<K: Hash>(&self, keys: &[K]) -> PathBuf {
        self.dir.join(file_name(keys))
    }

    /// Write a turn of the conversation at `path`, whose files hold it from then on; until then,
    /// and after an error, they hold what they held. Returns the bytes written.
    pub fn write<K: DiskKey>(&self, path: &Path, turn: &Turn<'_, K>) -> Result<usize> {
        let snap = turn.snap;
        let mut index = match turn.from {
            Some(from) => {
                let (index, _) = self.read_index(path)?;
                if index.end().0 != from || index.layout != turn.layout {
                    return Err(bad(path, "it does not end where the next turn starts"));
                }
                index
            }
            None => {
                let _ = self.remove(path);
                create_private(path).map_err(|e| Error::io(path.display().to_string(), e))?;
                Index {
                    identity: self.identity.clone(),
                    layout: turn.layout.to_vec(),
                    segments: Vec::new(),
                    points: Vec::new(),
                }
            }
        };
        let (from, offset) = index.end();
        let whole = snap.lo == 0 || snap.lo == from || turn.layout.is_empty();
        if from > snap.hi
            || snap.hi > turn.keys.len()
            || turn.prompt_len > turn.keys.len()
            || !whole
        {
            return Err(bad(path, "a turn without all of its rows"));
        }
        let parts = parts(snap, turn.layout, from)?;
        let mut written = 0;
        if snap.hi > from {
            let keys = encode(&turn.keys[from..snap.hi]);
            let rows: Vec<&[u8]> = snap
                .sections
                .iter()
                .zip(&parts)
                .flat_map(|(bytes, of)| [&bytes[of.rows.clone()], &bytes[of.pooled.clone()]])
                .collect();
            let len = append(&path.join(ROWS), offset, &keys, &rows)?;
            index.segments.push(Segment {
                to: snap.hi,
                offset,
                len,
                keys_checksum: crc_of(std::iter::once(&keys[..])),
                checksum: crc_of(rows.into_iter()),
            });
            written += len;
        }
        let keys = encode(&turn.keys[snap.hi..]);
        let states: Vec<&[u8]> = snap
            .sections
            .iter()
            .zip(&parts)
            .map(|(bytes, of)| &bytes[of.state.clone()])
            .collect();
        let number = index
            .points
            .iter()
            .map(|of| of.state + 1)
            .max()
            .unwrap_or(0);
        let state = state_file(path, number);
        let _ = std::fs::remove_file(&state);
        written += append(&state, 0, &keys, &states)?;
        index.points = vec![Point {
            hi: snap.hi,
            lo: if turn.layout.is_empty() { snap.lo } else { 0 },
            prompt_len: turn.prompt_len,
            more_keys: turn.keys.len() - snap.hi,
            state: number,
            keys_checksum: crc_of(std::iter::once(&keys[..])),
            checksum: crc_of(states.iter().copied()),
            lens: states.iter().map(|bytes| bytes.len()).collect(),
            meta: snap.meta.clone(),
        }];
        written += self.write_index(path, &index)?;
        tidy(path, &index);
        Ok(written)
    }

    fn write_index(&self, path: &Path, index: &Index) -> Result<usize> {
        let text = index.text();
        if text.len() > MAX_INDEX {
            return Err(bad(path, "too many turns for its index"));
        }
        let mut bytes = Vec::with_capacity(20 + text.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&(text.len() as u32).to_le_bytes());
        bytes.extend_from_slice(text.as_bytes());
        bytes.extend_from_slice(&crc_of(std::iter::once(text.as_bytes())).to_le_bytes());
        let temporary = path.join("index.tmp");
        let _ = std::fs::remove_file(&temporary);
        append(&temporary, 0, &bytes, &[])?;
        sync_dir(path);
        std::fs::rename(&temporary, path.join(INDEX))
            .map_err(|e| Error::io(path.display().to_string(), e))?;
        sync_dir(path);
        sync_dir(&self.dir);
        Ok(bytes.len())
    }

    /// The index of the conversation at `path` and its bytes; `Err` names why it is rejected.
    fn read_index(&self, path: &Path) -> Result<(Index, usize)> {
        let bytes = std::fs::File::open(path.join(INDEX))
            .and_then(|file| {
                let mut bytes = Vec::new();
                file.take(MAX_INDEX as u64 + 21).read_to_end(&mut bytes)?;
                Ok(bytes)
            })
            .map_err(|e| unread(path, "no index", e))?;
        let Some((head, rest)) = bytes.split_at_checked(16) else {
            return Err(bad(path, "a short index"));
        };
        if head[..8] != MAGIC[..] {
            return Err(bad(path, "not a prompt cache index"));
        }
        let format = u32::from_le_bytes(head[8..12].try_into().unwrap_or_default());
        if format != FORMAT {
            return Err(bad(path, &format!("format {format}, not {FORMAT}")));
        }
        let len = u32::from_le_bytes(head[12..].try_into().unwrap_or_default()) as usize;
        let (text, checksum) = rest
            .split_at_checked(len)
            .ok_or_else(|| bad(path, "a short index"))?;
        if checksum != crc_of(std::iter::once(text)).to_le_bytes() {
            return Err(bad(path, "index crc"));
        }
        let index = std::str::from_utf8(text)
            .ok()
            .and_then(Index::parse)
            .ok_or_else(|| bad(path, "an inconsistent index"))?;
        if index.identity != self.identity {
            let why = differs(&index.identity, &self.identity);
            return Err(bad(path, &format!("states of {why}")));
        }
        if length(&path.join(ROWS))? < index.end().1 {
            return Err(bad(path, "truncated rows"));
        }
        for of in &index.points {
            if Some(length(&state_file(path, of.state))?) != of.bytes() {
                return Err(bad(path, "a state of another length"));
            }
        }
        Ok((index, bytes.len()))
    }

    /// The conversation at `path` as its files have it now, without its rows and states.
    pub fn find<K: DiskKey>(&self, path: &Path) -> Result<Indexed<K>> {
        let (index, bytes) = self.read_index(path)?;
        let io = |e| unread(path, "a file is missing", e);
        let point = index.points.last().ok_or_else(|| bad(path, "no state"))?;
        let mut keys = Vec::with_capacity(point.hi + point.more_keys);
        let mut rows = std::fs::File::open(path.join(ROWS)).map_err(io)?;
        for of in index.segments.iter().take_while(|of| of.to <= point.hi) {
            rows.seek(SeekFrom::Start(of.offset as u64)).map_err(io)?;
            let count = of.to - keys.len();
            keys.extend(read_keys::<K>(path, &mut rows, count, of.keys_checksum)?);
        }
        let mut state = std::fs::File::open(state_file(path, point.state)).map_err(io)?;
        keys.extend(read_keys::<K>(
            path,
            &mut state,
            point.more_keys,
            point.keys_checksum,
        )?);
        tidy(path, &index);
        Ok(Indexed {
            path: path.to_path_buf(),
            keys,
            prompt_len: point.prompt_len,
            lo: point.lo,
            hi: point.hi,
            size: index.size(bytes),
            by_rows: !index.layout.is_empty(),
            mtime: std::fs::metadata(path.join(INDEX))
                .and_then(|of| of.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH),
        })
    }

    /// Every acceptable conversation of the directory, the least recently used first. Those whose
    /// files are wrong are deleted; returns them with the reason too. One that cannot be read now
    /// stays where it is, unused.
    pub fn index<K: DiskKey>(&self) -> (Vec<Indexed<K>>, Vec<(PathBuf, String)>) {
        let mut found = Vec::new();
        let mut rejected = Vec::new();
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return (found, rejected);
        };
        for path in entries.flatten().map(|entry| entry.path()) {
            if path.extension().is_none_or(|of| of != EXTENSION) {
                continue;
            }
            match self.find(&path) {
                Ok(conversation) => found.push(conversation),
                Err(error) if is_wrong(&error) => {
                    let _ = self.remove(&path);
                    rejected.push((path, error.to_string()));
                }
                Err(error) => {
                    tracing::warn!(%error, "prompt cache: a conversation cannot be read now");
                }
            }
        }
        found.sort_by_key(|of: &Indexed<K>| of.mtime);
        (found, rejected)
    }

    /// The snapshot of the conversation at `path` that ends at `hi` (checksums compared), marked
    /// as used now (the order of use across restarts).
    pub fn read(&self, path: &Path, hi: usize) -> Result<Snap> {
        let (index, _) = self.read_index(path)?;
        let io = |e| unread(path, "a file is missing", e);
        let point = index
            .points
            .iter()
            .find(|of| of.hi == hi)
            .ok_or_else(|| bad(path, "no state at that position"))?;
        let layouts = |at| layout_at(&index.layout, at);
        let held = |at| hi * layouts(at).row + pooled_until(layouts(at), hi);
        let segments: Vec<&Segment> = index.segments.iter().filter(|of| of.to <= hi).collect();
        let mut from = 0;
        for of in &segments {
            let sizes = (0..point.lens.len()).map(|at| {
                let layout = layouts(at);
                (of.to - from) * layout.row + pooled_until(layout, of.to)
                    - pooled_before(layout, from)
            });
            if sizes.sum::<usize>() + (of.to - from) * KEY_BYTES != of.len {
                return Err(bad(path, "a segment of another length"));
            }
            from = of.to;
        }
        let mut sections: Vec<Vec<u8>> = point
            .lens
            .iter()
            .enumerate()
            .map(|(at, &len)| vec![0u8; held(at) + len])
            .collect();
        let mut rows = std::fs::File::open(path.join(ROWS)).map_err(io)?;
        let mut from = 0;
        for of in segments {
            let skip = (of.offset + (of.to - from) * KEY_BYTES) as u64;
            rows.seek(SeekFrom::Start(skip)).map_err(io)?;
            let mut places = Vec::with_capacity(2 * sections.len());
            for (at, section) in sections.iter_mut().enumerate() {
                let layout = layouts(at);
                let first = hi * layout.row;
                let pooled =
                    first + pooled_before(layout, from)..first + pooled_until(layout, of.to);
                for place in [from * layout.row..of.to * layout.row, pooled] {
                    rows.read_exact(&mut section[place.clone()])
                        .map_err(|e| unread(path, "truncated rows", e))?;
                    places.push((at, place));
                }
            }
            let read = places
                .iter()
                .map(|(at, place)| &sections[*at][place.clone()]);
            if crc_of(read) != of.checksum {
                return Err(bad(path, "rows crc"));
            }
            from = of.to;
        }
        let mut state = std::fs::File::open(state_file(path, point.state)).map_err(io)?;
        state
            .seek(SeekFrom::Start((point.more_keys * KEY_BYTES) as u64))
            .map_err(io)?;
        for (at, section) in sections.iter_mut().enumerate() {
            state
                .read_exact(&mut section[held(at)..])
                .map_err(|e| unread(path, "a truncated state", e))?;
        }
        let states = sections
            .iter()
            .enumerate()
            .map(|(at, section)| &section[held(at)..]);
        if crc_of(states) != point.checksum {
            return Err(bad(path, "state crc"));
        }
        if let Ok(used) = std::fs::File::open(path.join(INDEX)) {
            let _ = used.set_modified(SystemTime::now());
        }
        Ok(Snap {
            lo: point.lo,
            hi,
            meta: point.meta.clone(),
            sections,
        })
    }

    /// Delete the conversation at `path`, its index first.
    pub fn remove(&self, path: &Path) -> std::io::Result<()> {
        if std::fs::symlink_metadata(path)?.is_dir() {
            let _ = std::fs::remove_file(path.join(INDEX));
            std::fs::remove_dir_all(path)
        } else {
            std::fs::remove_file(path)
        }
    }
}

/// Replace the file at `path`, open to its owner only, as a whole.
pub(crate) fn replace_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let temporary = path.with_extension("tmp");
    let _ = std::fs::remove_file(&temporary);
    private_file().open(&temporary)?.write_all(bytes)?;
    std::fs::rename(&temporary, path)
}

/// Write `first` and `rest` at `offset` of the file at `path` (made when it is not there), which
/// ends after them, and wait until the disk has them. Returns their bytes.
fn append(path: &Path, offset: usize, first: &[u8], rest: &[&[u8]]) -> Result<usize> {
    let io = |e| Error::io(path.display().to_string(), e);
    let mut file = match private_file().open(path) {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(io)?,
        made => made.map_err(io)?,
    };
    file.set_len(offset as u64).map_err(io)?;
    file.seek(SeekFrom::Start(offset as u64)).map_err(io)?;
    file.write_all(first).map_err(io)?;
    for bytes in rest {
        file.write_all(bytes).map_err(io)?;
    }
    file.sync_all().map_err(io)?;
    Ok(first.len() + rest.iter().map(|bytes| bytes.len()).sum::<usize>())
}
