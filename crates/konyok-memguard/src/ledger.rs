// SPDX-License-Identifier: Apache-2.0

//! The cross-process ledger: one small text file per user, `flock`ed while read and rewritten,
//! where every konyok process publishes what it plans to hold. A row per process:
//!
//! ```text
//! konyok-mem-ledger 1
//! <pid> <start> <planned bytes> <label> [<in-flight bytes>]
//! ```
//!
//! `in-flight` is the part of the plan still being loaded (absent: all of it); only that part can
//! be `pending` (docs/memory-guard.md): a finished load is what the OS shows, whatever it shows.
//!
//! `start` is the process's start time (`ri_proc_start_abstime`, Linux `starttime`; 0 when
//! unknown), so a row whose pid was reused by another program is recognised as stale. Rows of
//! processes that are gone are dropped by whoever takes the lock next: a crashed bench never
//! blocks the next load. The file lives in `KONYOK_MEM_LEDGER`, else
//! `~/Library/Caches/konyok/mem-ledger` (macOS), `$XDG_RUNTIME_DIR/konyok-mem-ledger` or
//! `/tmp/konyok-mem-ledger-<uid>` (Linux).

use konyok_core::{Bytes, Error, Result};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const HEADER: &str = "konyok-mem-ledger 1";

/// One process's row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub pid: u32,
    pub start: u64,
    pub planned: Bytes,
    /// The part of `planned` whose loads have not finished.
    pub inflight: Bytes,
    /// What the process is (`konyok serve`, `konyok bench`, a test binary); no whitespace.
    pub label: String,
}

impl Row {
    fn line(&self) -> String {
        let label: String = self
            .label
            .chars()
            .map(|c| if c.is_whitespace() { '_' } else { c })
            .collect();
        format!(
            "{} {} {} {} {}",
            self.pid, self.start, self.planned.0, label, self.inflight.0
        )
    }

    fn parse(line: &str) -> Option<Row> {
        let mut it = line.split_whitespace();
        let pid = it.next()?.parse().ok()?;
        let start = it.next()?.parse().ok()?;
        let planned = Bytes(it.next()?.parse().ok()?);
        let label = it.next().unwrap_or("?").to_string();
        let inflight = it
            .next()
            .and_then(|v| v.parse().ok())
            .map(Bytes)
            .unwrap_or(planned);
        Some(Row {
            pid,
            start,
            planned,
            inflight,
            label,
        })
    }
}

/// Parse a ledger file's text (unknown lines are skipped: a newer writer's extra fields or a
/// torn file never stop an admission).
pub fn parse(text: &str) -> Vec<Row> {
    text.lines()
        .filter(|l| !l.starts_with("konyok-mem-ledger") && !l.trim().is_empty())
        .filter_map(Row::parse)
        .collect()
}

/// Render rows as a ledger file.
pub fn render(rows: &[Row]) -> String {
    let mut s = String::from(HEADER);
    s.push('\n');
    for r in rows {
        s.push_str(&r.line());
        s.push('\n');
    }
    s
}

/// The ledger file.
#[derive(Debug, Clone)]
pub struct Ledger {
    path: PathBuf,
}

/// The default ledger location (see the module docs), or `None` when no directory is known.
pub fn default_path() -> Option<PathBuf> {
    if let Some(p) = konyok_config::section::<konyok_config::fixed::Mem>()
        .ledger
        .clone()
        .filter(|p| !p.is_empty())
    {
        return Some(PathBuf::from(p));
    }
    if cfg!(target_os = "macos") {
        let home = konyok_config::foreign("HOME").filter(|h| !h.is_empty())?;
        return Some(PathBuf::from(home).join("Library/Caches/konyok/mem-ledger"));
    }
    #[cfg(windows)]
    {
        let base = konyok_config::foreign("LOCALAPPDATA")
            .or_else(|| konyok_config::foreign("TEMP"))
            .filter(|d| !d.is_empty())?;
        Some(PathBuf::from(base).join("konyok").join("mem-ledger"))
    }
    #[cfg(not(windows))]
    {
        if let Some(d) = konyok_config::foreign("XDG_RUNTIME_DIR").filter(|d| !d.is_empty()) {
            return Some(PathBuf::from(d).join("konyok-mem-ledger"));
        }
        let user = rustix::process::getuid().as_raw();
        Some(PathBuf::from(format!("/tmp/konyok-mem-ledger-{user}")))
    }
}

/// An exclusive advisory lock on an open file (std's `File::lock`: `flock` on unix, `LockFileEx`
/// on Windows), released on drop (closing the file releases it too).
struct Locked(File);

impl Locked {
    /// std's advisory lock is `LockFileEx` on Windows (exclusive, blocking).
    fn take(file: File) -> std::io::Result<Locked> {
        loop {
            match file.lock() {
                Ok(()) => return Ok(Locked(file)),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

impl Ledger {
    pub fn at(path: impl Into<PathBuf>) -> Ledger {
        Ledger { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Run `f` on the rows with the file locked; when `f` returns `true` the rows are written
    /// back before the lock is released. Two processes never interleave inside `f`.
    pub fn update<R>(&self, f: impl FnOnce(&mut Vec<Row>) -> (R, bool)) -> Result<R> {
        let ctx = || self.path.display().to_string();
        if let Some(dir) = self.path.parent()
            && !dir.as_os_str().is_empty()
        {
            std::fs::create_dir_all(dir).map_err(|e| Error::io(ctx(), e))?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&self.path)
            .map_err(|e| Error::io(ctx(), e))?;
        let mut locked = Locked::take(file).map_err(|e| Error::io(ctx(), e))?;
        let mut text = String::new();
        locked
            .0
            .read_to_string(&mut text)
            .map_err(|e| Error::io(ctx(), e))?;
        let mut rows = parse(&text);
        let (r, write) = f(&mut rows);
        if write {
            let out = render(&rows);
            let w = &mut locked.0;
            w.seek(SeekFrom::Start(0))
                .and_then(|_| w.set_len(0))
                .and_then(|_| w.write_all(out.as_bytes()))
                .and_then(|_| w.flush())
                .map_err(|e| Error::io(ctx(), e))?;
        }
        Ok(r)
    }

    /// The rows as they are now (locked read, no write).
    pub fn rows(&self) -> Result<Vec<Row>> {
        self.update(|rows| (rows.clone(), false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "konyok-memguard-ledger-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        d.join("sub/mem-ledger")
    }

    /// A row without the in-flight field has all of its plan in flight.
    #[test]
    fn rows_round_trip_and_bad_lines_are_skipped() {
        let rows = vec![
            Row {
                pid: 7,
                start: 99,
                planned: Bytes::gib(3),
                inflight: Bytes::gib(1),
                label: "konyok serve".into(),
            },
            Row {
                pid: 8,
                start: 0,
                planned: Bytes::ZERO,
                inflight: Bytes::ZERO,
                label: "bench".into(),
            },
        ];
        let text = render(&rows);
        assert!(text.starts_with(HEADER));
        let back = parse(&format!("{text}garbage line\n12 x 3 y\n\n"));
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].label, "konyok_serve");
        assert_eq!(back[0].planned, Bytes::gib(3));
        assert_eq!(back[0].inflight, Bytes::gib(1));
        assert_eq!(back[1], rows[1]);
        assert_eq!(parse("1 2 300 x\n")[0].inflight, Bytes(300));
    }

    /// A shorter rewrite truncates the old text.
    #[test]
    fn update_writes_only_when_asked_and_creates_the_directory() {
        let p = tmp("update");
        let l = Ledger::at(&p);
        assert!(l.rows().unwrap().is_empty());
        let push_row = |write: bool| {
            let row = Row {
                pid: 1,
                start: 2,
                planned: Bytes::mib(5),
                inflight: Bytes::ZERO,
                label: "a".into(),
            };
            l.update(|rows| (rows.push(row), write)).unwrap();
        };
        push_row(false);
        assert!(l.rows().unwrap().is_empty(), "not written");
        push_row(true);
        l.update(|rows| {
            rows[0].planned = Bytes(1);
            ((), true)
        })
        .unwrap();
        let rows = l.rows().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].planned, Bytes(1));
        let _ = std::fs::remove_dir_all(p.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn concurrent_updates_do_not_lose_rows() {
        let p = tmp("concurrent");
        let threads: Vec<_> = (0..8u32)
            .map(|i| {
                let l = Ledger::at(&p);
                std::thread::spawn(move || {
                    for k in 0..20u64 {
                        l.update(|rows| {
                            match rows.iter_mut().find(|r| r.pid == i) {
                                Some(r) => r.planned = Bytes(r.planned.0 + 1),
                                None => rows.push(Row {
                                    pid: i,
                                    start: k,
                                    planned: Bytes(1),
                                    inflight: Bytes::ZERO,
                                    label: "t".into(),
                                }),
                            }
                            ((), true)
                        })
                        .unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let rows = Ledger::at(&p).rows().unwrap();
        assert_eq!(rows.len(), 8);
        assert!(rows.iter().all(|r| r.planned == Bytes(20)), "{rows:?}");
        let _ = std::fs::remove_dir_all(p.parent().unwrap().parent().unwrap());
    }
}
