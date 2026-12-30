// SPDX-License-Identifier: Apache-2.0

//! M3 W5-02: the files of a conversation: a turn appends its rows, and whatever happens to a
//! write or a file, what is read is a state that was written, or nothing.

use konyok_cache::disk::*;
use konyok_graph::{SectionLayout, Snap};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Hash)]
struct K(u32);
impl DiskKey for K {
    fn encode(&self) -> [u8; KEY_BYTES] {
        let mut b = [0u8; KEY_BYTES];
        b[..4].copy_from_slice(&self.0.to_le_bytes());
        b
    }
    fn decode(b: &[u8; KEY_BYTES]) -> Option<K> {
        b[4..]
            .iter()
            .all(|&x| x == 0)
            .then(|| K(u32::from_le_bytes(b[..4].try_into().unwrap())))
    }
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("konyok-pdisk-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Folder(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn keys(count: usize) -> Vec<K> {
    (0..count as u32).map(|at| K(at * 7 + 1)).collect()
}

/// Rows and pooled rows with a tail, rows alone, a state alone and tokens.
fn layout() -> Vec<SectionLayout> {
    [(3, 8, 5), (2, 0, 0), (0, 0, 0), (0, 1, 4)]
        .map(|(row, ratio, pooled)| SectionLayout { row, ratio, pooled })
        .to_vec()
}

/// What a device of [`layout`] holds after `hi` positions, its rows from `lo` on.
fn state(lo: usize, hi: usize) -> Snap {
    let rows = |bytes: usize| {
        (lo..hi).flat_map(move |at| (0..bytes).map(move |byte| (at * 31 + byte) as u8))
    };
    let pooled = (0..hi.div_ceil(8)).flat_map(|row| {
        let until = hi.min(8 * (row + 1));
        [row as u8, until as u8, (until >> 8) as u8, 7, 9]
    });
    let tokens = (0..hi as u32).flat_map(|at| (at * 7 + 1).to_le_bytes());
    Snap {
        lo,
        hi,
        meta: vec![hi as u64, 3],
        sections: vec![
            rows(3).chain(pooled).chain([hi as u8; 40]).collect(),
            rows(2).collect(),
            (0..1000).map(|at| (at * hi) as u8).collect(),
            tokens.collect(),
        ],
    }
}

fn same(a: &Snap, b: &Snap) -> bool {
    (a.lo, a.hi, &a.meta, &a.sections) == (b.lo, b.hi, &b.meta, &b.sections)
}

/// Write positions `[from, hi)` of a prompt of `hi + more` positions.
fn write(store: &Store, path: &Path, from: Option<usize>, hi: usize, more: usize) -> usize {
    let snap = state(from.unwrap_or(0), hi);
    let turn = Turn {
        keys: &keys(hi + more),
        prompt_len: hi + more,
        snap: &snap,
        layout: &layout(),
        from,
    };
    store.write(path, &turn).unwrap()
}

fn copy(from: &Path, to: &Path) {
    let _ = std::fs::remove_dir_all(to);
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
    }
}

/// Bytes of the files in `folder`.
fn taken(folder: &Path) -> u64 {
    let entries = std::fs::read_dir(folder).unwrap();
    entries
        .map(|entry| entry.unwrap().metadata().unwrap().len())
        .sum()
}

#[test]
fn turns_append_their_rows_and_every_one_reads_back_whole() {
    let folder = Folder::new("turns");
    let store = Store::open(&folder.0, "model x").unwrap();
    let path = store.path_for(&keys(5));
    let mut from = None;
    let mut length = 0;
    for (hi, more) in [(1000, 17), (1001, 0), (1064, 5), (1064, 9), (3000, 1)] {
        let written = write(&store, &path, from, hi, more);
        let rows = std::fs::metadata(path.join("rows")).unwrap().len() as usize;
        let new = hi - from.unwrap_or(0);
        assert!(rows - length <= new * (16 + 5 + 4) + 5 * (new / 8 + 2));
        assert!(written < rows - length + 1040 + more * 16 + 2000);
        length = rows;
        assert_eq!(std::fs::read_dir(&path).unwrap().count(), 3, "one state");
        let (found, rejected) = Store::open(&folder.0, "model x").unwrap().index::<K>();
        assert!(rejected.is_empty(), "{rejected:?}");
        let [found] = &found[..] else {
            panic!("{found:?}");
        };
        assert_eq!(found.keys, keys(hi + more));
        assert_eq!((found.prompt_len, found.lo, found.hi), (hi + more, 0, hi));
        assert_eq!(
            (found.size.total() as u64, found.by_rows),
            (taken(&path), true)
        );
        assert!(same(&store.read(&path, hi).unwrap(), &state(0, hi)));
        assert!(store.read(&path, hi - 1).is_err());
        from = Some(hi);
    }
}

#[test]
fn a_state_of_unknown_layout_is_kept_whole() {
    let folder = Folder::new("whole");
    let store = Store::open(&folder.0, "model x").unwrap();
    let path = store.path_for(&keys(5));
    for (lo, hi, from) in [(200, 500, None), (300, 700, Some(500))] {
        let snap = state(lo, hi);
        let turn = Turn {
            keys: &keys(hi),
            prompt_len: 400,
            snap: &snap,
            layout: &[],
            from,
        };
        store.write(&path, &turn).unwrap();
        let found = store.find::<K>(&path).unwrap();
        assert_eq!((found.lo, found.hi, found.by_rows), (lo, hi, false));
        assert_eq!((found.keys, found.prompt_len), (keys(hi), 400));
        assert!(same(&store.read(&path, hi).unwrap(), &snap));
    }
}

#[test]
fn a_state_and_the_rows_after_it_join() {
    for (first, last) in [
        (1000, 1001),
        (1001, 1003),
        (1000, 1008),
        (999, 2000),
        (8, 8),
    ] {
        let joined = join(&state(0, first), &state(first, last), &layout()).unwrap();
        assert!(same(&joined, &state(0, last)), "{first} {last}");
    }
    assert!(join(&state(0, 10), &state(11, 20), &layout()).is_err());
}

/// A turn that does not start where the files end is refused and leaves them alone.
#[test]
fn a_turn_after_other_positions_is_refused() {
    let folder = Folder::new("gap");
    let store = Store::open(&folder.0, "model x").unwrap();
    let path = store.path_for(&keys(5));
    write(&store, &path, None, 1000, 0);
    let snap = state(1010, 1100);
    let turn = Turn {
        keys: &keys(1100),
        prompt_len: 1100,
        snap: &snap,
        layout: &layout(),
        from: Some(1010),
    };
    assert!(store.write(&path, &turn).is_err());
    let foreign = Turn {
        from: Some(1000),
        ..turn
    };
    assert!(store.write(&path, &foreign).is_err());
    assert!(same(&store.read(&path, 1000).unwrap(), &state(0, 1000)));
}

/// The program stops anywhere in the second turn: every file it writes is cut at several places
/// in the order they are written, over what the first turn left.
#[test]
fn a_crash_leaves_the_state_before_or_after() {
    let folder = Folder::new("crash");
    let store = Store::open(&folder.0, "model x").unwrap();
    let path = store.path_for(&keys(5));
    write(&store, &path, None, 1000, 3);
    let before = folder.0.join("before");
    copy(&path, &before);
    write(&store, &path, Some(1000), 1500, 7);
    let after = folder.0.join("after");
    copy(&path, &after);
    let old_rows = std::fs::metadata(before.join("rows")).unwrap().len() as usize;
    let cuts = |name: &str, from: usize| -> Vec<Vec<u8>> {
        let whole = std::fs::read(after.join(name)).unwrap();
        let len = whole.len();
        [from, from + 1, (from + len) / 2, len - 1, len]
            .map(|cut| whole[..cut].to_vec())
            .to_vec()
    };
    let steps = [
        ("rows", cuts("rows", old_rows)),
        ("state-1", cuts("state-1", 0)),
        ("index.tmp", cuts("index", 0)),
    ];
    for stopped in 0..steps.len() {
        for cut in 0..5 {
            copy(&before, &path);
            for (name, of) in &steps[..stopped] {
                std::fs::write(path.join(name), of.last().unwrap()).unwrap();
            }
            let (name, of) = &steps[stopped];
            std::fs::write(path.join(name), &of[cut]).unwrap();
            let (found, rejected) = store.index::<K>();
            assert!(rejected.is_empty(), "{name} {cut}: {rejected:?}");
            assert_eq!((found[0].hi, found[0].prompt_len), (1000, 1003));
            assert_eq!(std::fs::read_dir(&path).unwrap().count(), 3);
            assert!(same(&store.read(&path, 1000).unwrap(), &state(0, 1000)));
            write(&store, &path, Some(1000), 1200, 1);
            assert_eq!(
                store.find::<K>(&path).unwrap().size.total() as u64,
                taken(&path)
            );
            assert!(same(&store.read(&path, 1200).unwrap(), &state(0, 1200)));
        }
    }
    copy(&before, &path);
    for (name, of) in &steps[..2] {
        std::fs::write(path.join(name), of.last().unwrap()).unwrap();
    }
    std::fs::copy(after.join("index"), path.join("index")).unwrap();
    assert_eq!(store.index::<K>().0[0].hi, 1500);
    assert!(same(&store.read(&path, 1500).unwrap(), &state(0, 1500)));
}

#[test]
fn damaged_and_foreign_conversations_are_rejected() {
    let folder = Folder::new("bad");
    let store = Store::open(&folder.0, "model x").unwrap();
    type Damage = fn(&mut Vec<u8>);
    let flip_last: Damage = |bytes| *bytes.last_mut().unwrap() ^= 1;
    let cut: Damage = |bytes| {
        bytes.pop();
    };
    let kept = [("rows", flip_last), ("state-0", flip_last)];
    let refused: [(&str, Damage); 10] = [
        ("rows", |bytes| bytes[4 + 5] ^= 1),
        ("rows", cut),
        ("rows", Vec::clear),
        ("state-0", |bytes| bytes[5] ^= 1),
        ("state-0", cut),
        ("state-0", |bytes| bytes.push(0)),
        ("index", flip_last),
        ("index", cut),
        ("index", |bytes| bytes[8] = 99),
        ("index", |bytes| *bytes = b"hello".to_vec()),
    ];
    let make = |name: String, (file, damage): (&str, Damage)| {
        let path = folder.0.join(name);
        write(&store, &path, None, 300, 9);
        let mut bytes = std::fs::read(path.join(file)).unwrap();
        damage(&mut bytes);
        std::fs::write(path.join(file), bytes).unwrap();
        path
    };
    for (at, damage) in refused.into_iter().enumerate() {
        make(format!("refused-{at}.hhpc"), damage);
    }
    std::fs::create_dir(folder.0.join("empty.hhpc")).unwrap();
    std::fs::write(folder.0.join("junk.hhpc"), b"hello").unwrap();
    let foreign = Store::open(&folder.0, "model y").unwrap();
    write(&foreign, &folder.0.join("foreign.hhpc"), None, 100, 0);
    for (at, damage) in kept.into_iter().enumerate() {
        let path = make(format!("kept-{at}.hhpc"), damage);
        let error = store.read(&path, 300).unwrap_err().to_string();
        assert!(error.contains("crc"), "{error}");
    }
    let (found, rejected) = store.index::<K>();
    assert_eq!((found.len(), rejected.len()), (2, 13), "{rejected:?}");
    for (path, why) in &rejected {
        assert!(!path.exists(), "{} kept ({why})", path.display());
    }
    let named = |what: &str| rejected.iter().any(|(_, why)| why.contains(what));
    assert!(named("another model") && !named("model y"), "{rejected:?}");
    write(&store, &folder.0.join("options.hhpc"), None, 100, 0);
    let (_, rejected) = Store::open(&folder.0, "model x; options {\"key\": 1}")
        .unwrap()
        .index::<K>();
    assert!(rejected.iter().all(|(_, why)| !why.contains("key")));
    assert!(foreign.index::<K>().0.is_empty());
}
