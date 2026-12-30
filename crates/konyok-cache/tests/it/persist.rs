// SPDX-License-Identifier: Apache-2.0

//! M3 W5-03: the disk tier over a mock [`DeviceDecode`]: the live sequence goes to a file, a
//! restart indexes it and a request restores from it; `model_ident` follows the files.

use crate::dev::Dev;
use konyok_cache::keys::Key;
use konyok_cache::persist::{
    DiskOpts, DiskTier, Occasion, Persisted, Stored, model_ident, probe_states,
};
use konyok_cache::snap::{CacheOpts, PromptCache};
use konyok_graph::DeviceDecode;
use std::path::PathBuf;
use std::sync::Arc;

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("konyok-persist-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn toks(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (seed * 7919 + i * 31) % 50_000)
        .collect()
}

fn run(d: &mut Dev, pk: &[u32], keep: usize) {
    for c in pk[keep..].chunks(d.chunk()) {
        d.prefill(c, None, false, None, &[]).unwrap();
    }
}

fn cache(budget: usize) -> PromptCache<Key, Stored> {
    let mut c = PromptCache::new(CacheOpts {
        min_tokens: 100,
        ..CacheOpts::default()
    });
    c.disk_budget = budget;
    c
}

/// Three turns of a conversation, each on another load: every state is restored from the files and
/// only its new rows are written.
#[test]
fn the_live_sequence_survives_restarts_on_disk() {
    let dir = tmpdir("live").join("model");
    let mut prompt = toks(1, 3000);
    let mut reused = 0;
    for turn in 0..3 {
        let mut held = cache(0);
        let tier = open(&opts(&dir), &mut held);
        assert_eq!(held.disk_len(), usize::from(turn > 0));
        let named: Vec<Key> = prompt.iter().map(|&token| Key::Tok(token)).collect();
        let (mut device, mut keys) = (by_rows(), Vec::new());
        let start = held.prepare(&mut device, &mut keys, &named, true).unwrap();
        assert_eq!(start.from_disk, turn > 0);
        assert_eq!(start.keep, reused);
        assert_eq!(device.st, Dev::expect(&prompt[..start.keep]));
        run(&mut device, &prompt, start.keep);
        keys.truncate(start.keep);
        keys.extend_from_slice(&named[start.keep..]);
        let wrote = tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
        assert_eq!((wrote, held.disk_len()), (Persisted::Queued, 1));
        let again = tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
        assert_eq!(again, Persisted::Nothing);
        tier.writer.wait();
        let bytes = tier.writer.stats().bytes as usize;
        let new = device.whole - reused;
        assert!((24 * new..24 * new + 2000).contains(&bytes), "{bytes}");
        reused = device.whole;
        prompt.extend(toks(2 + turn, 500));
    }
}

/// A request asks for a state whose last rows are still on their way to the files.
#[test]
fn a_state_is_whole_while_its_rows_are_written() {
    let dir = tmpdir("joined").join("model");
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    let mut prompt = toks(1, 3001);
    let (mut device, mut keys) = (by_rows(), Vec::new());
    for turn in 0..20 {
        let named: Vec<Key> = prompt.iter().map(|&token| Key::Tok(token)).collect();
        held.prepare(&mut device, &mut keys, &named, true).unwrap();
        run(&mut device, &prompt, keys.len());
        keys = named.clone();
        tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
        let (mut other, mut none) = (by_rows(), Vec::new());
        let start = held.prepare(&mut other, &mut none, &named, true).unwrap();
        assert!(
            start.from_disk && start.keep == device.whole,
            "{turn} {start:?}"
        );
        assert_eq!(other.st, Dev::expect(&prompt[..start.keep]));
        prompt.extend(toks(2 + turn, 300));
    }
    tier.writer.wait();
    assert_eq!((held.disk_len(), tier.writer.stats().errors), (1, 0));
}

#[test]
fn the_bytes_of_the_day_outlive_a_restart() {
    let dir = tmpdir("day").join("model");
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    let (mut device, mut keys) = live(&mut held, &toks(1, 3000));
    tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    tier.writer.wait();
    let first = tier.writer.stats();
    assert!(first.today >= 2944 * 24 && first.today == first.bytes);
    drop(tier);
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    let again = tier.writer.stats();
    assert_eq!((again.today, again.bytes), (first.today, 0));
    drop(tier);
    std::fs::write(dir.join("written"), "3 500").unwrap();
    assert_eq!(open(&opts(&dir), &mut cache(0)).writer.stats().today, 0);
}

/// Room for one file: the second conversation's replaces the first's at its second turn.
#[test]
fn dropped_snapshots_lose_their_files() {
    let dir = tmpdir("drop");
    let mut c = cache(0);
    let one = DiskOpts {
        budget: 3000 * 8 + 3000 * 16 + 8192,
        ..opts(&dir)
    };
    let mut tier = open(&one, &mut c);
    let store = tier.store.clone();
    for (seed, len, expected) in [
        (1, 2900, Persisted::Queued),
        (2, 2900, Persisted::Nothing),
        (2, 3000, Persisted::Queued),
    ] {
        let (mut device, mut keys) = live(&mut c, &toks(seed, len));
        let wrote = tier.persist_live(&mut device, &mut keys, &mut c, Occasion::Leaving);
        assert_eq!(wrote, expected);
    }
    tier.drain(&mut c, None);
    tier.writer.finish();
    let (ix, _) = store.index::<Key>();
    assert_eq!(ix.len(), 1);
    assert_eq!(ix[0].keys[0], Key::Tok(toks(2, 1)[0]));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model_ident_follows_every_shard_and_attachment() {
    let dir = tmpdir("ident");
    let m1 = dir.join("m-00001-of-00002.gguf");
    let m2 = dir.join("m-00002-of-00002.gguf");
    let mm = dir.join("mmproj.gguf");
    for p in [&m1, &m2, &mm] {
        std::fs::write(p, b"x").unwrap();
    }
    let id = model_ident(&m1, &[("mmproj", Some(&mm)), ("drafter", None)]);
    assert!(
        id.contains("m-00002-of-00002.gguf") && id.contains("mmproj.gguf"),
        "{id}"
    );
    std::fs::write(&m2, b"xy").unwrap();
    assert_ne!(
        model_ident(&m1, &[("mmproj", Some(&mm)), ("drafter", None)]),
        id
    );
    assert_ne!(
        model_ident(&m1, &[("mmproj", None), ("drafter", None)]),
        model_ident(&m1, &[("mmproj", Some(&mm)), ("drafter", None)])
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn by_rows() -> Dev {
    Dev {
        by_rows: true,
        end_only: true,
        ..Dev::new()
    }
}

/// The tier of a [`by_rows`] device; what another one saves is kept whole.
fn open(opts: &DiskOpts, cache: &mut PromptCache<Key, Stored>) -> DiskTier {
    DiskTier::open(opts, cache, by_rows().snapshot_layout()).unwrap()
}

fn opts(dir: &std::path::Path) -> DiskOpts {
    DiskOpts {
        dir: dir.to_path_buf(),
        identity: "mock".into(),
        budget: 1 << 30,
        free_floor: 0,
        min_tokens: 0,
    }
}

/// `prompt` run on a fresh device whose cache has the tier's files.
fn live(cache: &mut PromptCache<Key, Stored>, prompt: &[u32]) -> (Dev, Vec<Key>) {
    let named: Vec<Key> = prompt.iter().map(|&token| Key::Tok(token)).collect();
    let (mut device, mut keys) = (by_rows(), Vec::new());
    let start = cache
        .prepare(&mut device, &mut keys, &named, true)
        .unwrap()
        .keep;
    run(&mut device, prompt, start);
    keys.truncate(start);
    keys.extend_from_slice(&named[start..]);
    (device, keys)
}

#[cfg(unix)]
#[test]
fn files_are_private_and_the_directory_has_one_owner() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tmpdir("private").join("model");
    let mode = |path: &std::path::Path| std::fs::metadata(path).unwrap().permissions().mode();
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    let (mut device, mut keys) = live(&mut held, &toks(1, 3000));
    let wrote = tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    assert_eq!(wrote, Persisted::Queued);
    tier.writer.wait();
    assert_eq!(mode(&dir) & 0o777, 0o700);
    let inside = |folder: &std::path::Path| -> Vec<PathBuf> {
        let entries = std::fs::read_dir(folder).unwrap();
        entries.map(|entry| entry.unwrap().path()).collect()
    };
    let (folders, mut files): (Vec<PathBuf>, Vec<PathBuf>) =
        inside(&dir).into_iter().partition(|path| path.is_dir());
    assert_eq!((folders.len(), mode(&folders[0]) & 0o777), (1, 0o700));
    files.extend(inside(&folders[0]));
    assert_eq!(files.len(), 5, "{files:?}");
    for path in files {
        assert_eq!(mode(&path) & 0o777, 0o600, "{}", path.display());
    }
    assert!(DiskTier::open(&opts(&dir), &mut cache(0), Vec::new()).is_err());
    assert_eq!(held.disk_len(), 1);
    drop(tier);
    let mut again = cache(0);
    open(&opts(&dir), &mut again);
    assert_eq!(again.disk_len(), 1);
}

/// A write the disk refuses is counted, its file is forgotten and nothing is tried for a while.
#[cfg(unix)]
#[test]
fn a_failed_write_is_counted_and_pauses_the_tier() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tmpdir("failed").join("model");
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    let (mut device, mut keys) = live(&mut held, &toks(1, 3000));
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o500)).unwrap();
    if std::fs::write(dir.join("probe"), b"").is_ok() {
        return;
    }
    tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    tier.writer.wait();
    tier.settle(&mut held);
    assert_eq!((tier.writer.stats().errors, held.disk_len()), (1, 0));
    assert!(!tier.ready());
    let paused = tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    assert_eq!(paused, Persisted::Failed);
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    tier.resume();
    tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    tier.writer.wait();
    tier.settle(&mut held);
    assert_eq!((tier.writer.stats().errors, held.disk_len()), (1, 1));
}

/// A turn the disk refuses leaves the conversation at the turn before.
#[cfg(unix)]
#[test]
fn a_failed_turn_falls_back_to_the_one_before() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tmpdir("fallback").join("model");
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    let first = toks(1, 3000);
    let (mut device, mut keys) = live(&mut held, &first);
    tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    tier.writer.wait();
    let folder = tier.store.path_for(&keys);
    let mode = |mode| std::fs::Permissions::from_mode(mode);
    std::fs::set_permissions(&folder, mode(0o500)).unwrap();
    if std::fs::write(folder.join("probe"), b"").is_ok() {
        return;
    }
    let next = [first.clone(), toks(2, 900)].concat();
    let named: Vec<Key> = next.iter().map(|&token| Key::Tok(token)).collect();
    held.prepare(&mut device, &mut keys, &named, true).unwrap();
    run(&mut device, &next, keys.len());
    keys = named;
    let wrote = tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    assert_eq!(wrote, Persisted::Queued);
    tier.writer.wait();
    tier.settle(&mut held);
    std::fs::set_permissions(&folder, mode(0o700)).unwrap();
    assert_eq!((tier.writer.stats().errors, held.disk_len()), (1, 1));
    let (mut other, mut none) = (by_rows(), Vec::new());
    let start = held.prepare(&mut other, &mut none, &keys, true).unwrap();
    assert!(start.from_disk && start.keep == 2944);
    let expected = Dev::expect(&next[..start.keep]);
    let wrong = other.st.iter().zip(&expected).position(|(a, b)| a != b);
    assert_eq!((other.st.len(), wrong), (start.keep, None));
    tier.resume();
    tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    tier.writer.wait();
    tier.settle(&mut held);
    assert_eq!((tier.writer.stats().errors, held.disk_len()), (1, 1));
    assert_eq!(tier.store.find::<Key>(&folder).unwrap().hi, device.whole);
}

/// The copies that wait for their files stay charged, and are given back with them.
#[test]
fn a_waiting_copy_is_charged_until_it_is_written() {
    use konyok_cache::{Budget, MemoryReservation};
    let dir = tmpdir("charged").join("model");
    let memory = Budget::new(konyok_core::Bytes(1 << 20));
    let shared: Arc<dyn MemoryReservation> = Arc::new(memory.clone());
    let mut held = PromptCache::new(CacheOpts {
        min_tokens: 100,
        ..CacheOpts::default()
    })
    .with_memory(shared, "mock/prompt_cache".into());
    let tier = open(&opts(&dir), &mut held);
    let (mut device, mut keys) = live(&mut held, &toks(1, 3000));
    let wrote = tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    assert_eq!(wrote, Persisted::Queued);
    tier.writer.wait();
    assert_eq!(memory.used().0, 0);
    memory.set_budget(konyok_core::Bytes(1000));
    let (mut device, mut keys) = live(&mut held, &toks(2, 3000));
    let refused = tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    assert_eq!((refused, device.saves), (Persisted::Failed, 0));
}

#[test]
fn the_options_name_a_directory_per_model() {
    let extra = serde_json::json!({
        "prompt_cache_disk": true,
        "prompt_cache_dir": "/cache",
        "prompt_cache_disk_mib": 5,
        "prompt_cache_disk_free_mib": 7,
        "prompt_cache_disk_min_tokens": 9,
    });
    let named = |id: &str| DiskOpts::from_extra(&extra, id, "x".into()).unwrap();
    let opts = named("org/model:a.b");
    assert_eq!(opts.dir, PathBuf::from("/cache/org%2fmodel%3aa%2eb"));
    assert_eq!((opts.budget, opts.free_floor), (5 << 20, 7 << 20));
    assert_eq!(opts.min_tokens, 9);
    assert_ne!(named("a/b").dir, named("a_b").dir);
    assert_eq!(named("..").dir, PathBuf::from("/cache/%2e%2e"));
    for off in [
        serde_json::json!({}),
        serde_json::json!({"prompt_cache_dir": "/cache"}),
        serde_json::json!({"prompt_cache_dir": "/cache", "prompt_cache_disk": false}),
        serde_json::json!({"prompt_cache_disk": true}),
    ] {
        assert!(DiskOpts::from_extra(&off, "m", "x".into()).is_none());
    }
}

/// The states of a fixed prompt name the engine: the same for the same one, another when one bit of
/// a state differs, and the device is empty afterwards.
#[test]
fn a_probe_tells_engines_apart_by_their_states() {
    let mut device = by_rows();
    let name = probe_states(&mut device).unwrap();
    assert!(name.starts_with("128 "), "{name}");
    assert_eq!((device.pos(), device.whole), (0, 0));
    assert_eq!(probe_states(&mut by_rows()).unwrap(), name);
    let mut other = Dev {
        off_by: 1,
        ..by_rows()
    };
    assert_ne!(probe_states(&mut other).unwrap(), name);
    device.export_fails = true;
    assert!(probe_states(&mut device).is_err());
    assert_eq!(device.pos(), 0);
}

/// A short conversation gets no file, in whatever way it would come to one.
#[test]
fn short_conversations_stay_off_the_disk() {
    let dir = tmpdir("short").join("model");
    let long_only = DiskOpts {
        min_tokens: 2000,
        ..opts(&dir)
    };
    let mut held = cache(0);
    let tier = open(&long_only, &mut held);
    for (seed, len, wrote) in [(1, 1500, Persisted::Nothing), (2, 3000, Persisted::Queued)] {
        let (mut device, mut keys) = live(&mut held, &toks(seed, len));
        assert_eq!(
            tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving),
            wrote
        );
        let other: Vec<Key> = toks(9 + seed, 200).into_iter().map(Key::Tok).collect();
        held.prepare(&mut device, &mut keys, &other, true).unwrap();
    }
    assert_eq!(held.len(), 2);
    assert!(!tier.persist_parked(&mut held, Occasion::Leaving));
    tier.writer.wait();
    assert_eq!(held.disk_len(), 1);
}

/// One more turn of a conversation on a fresh device: the positions it reused and the bytes its
/// files grew by.
fn turn_on(
    tier: &DiskTier,
    held: &mut PromptCache<Key, Stored>,
    prompt: &[u32],
) -> (u64, u64, Persisted) {
    let (reused, bytes) = (held.stats().tokens_saved, tier.writer.stats().bytes);
    let (mut device, mut keys) = live(held, prompt);
    let wrote = tier.persist_live(&mut device, &mut keys, held, Occasion::Leaving);
    tier.writer.wait();
    tier.settle(held);
    let after = (held.stats().tokens_saved, tier.writer.stats().bytes);
    (after.0 - reused, after.1 - bytes, wrote)
}

/// Room for one of two conversations: the one that has it keeps it while it is used, and the other
/// writes nothing. Once the first is not used any more, the other gets its room.
#[test]
fn conversations_that_do_not_all_fit_do_not_push_each_other_out() {
    let dir = tmpdir("turns").join("model");
    let one = DiskOpts {
        budget: 3500 * 24 + 3000 * 12,
        ..opts(&dir)
    };
    let mut held = cache(0);
    let tier = open(&one, &mut held);
    let mut chats = [toks(1, 3000), toks(2, 3000)];
    for turn in 0..4 {
        for (of, chat) in chats.iter_mut().enumerate() {
            let (reused, bytes, _) = turn_on(&tier, &mut held, chat);
            match of {
                0 => assert_eq!(reused > 0, turn > 0, "turn {turn}"),
                _ => assert_eq!((reused, bytes), (0, 0), "turn {turn}"),
            }
            assert!(turn == 0 || bytes < 6000, "turn {turn} wrote {bytes}");
            chat.extend(toks(50 + turn, 64));
        }
    }
    for turn in 0..2 {
        turn_on(&tier, &mut held, &chats[1]);
        chats[1].extend(toks(70 + turn, 64));
    }
    assert!(
        turn_on(&tier, &mut held, &chats[1]).0 > 0,
        "its room is free"
    );
    assert_eq!(held.disk_len(), 1);
}

/// The files take what the setting says, less when the disk has less, and nothing when it has nothing.
#[test]
fn the_room_follows_the_disk() {
    let dir = tmpdir("room").join("model");
    let mut held = cache(0);
    drop(open(&opts(&dir), &mut held));
    assert_eq!(held.disk_budget, 1 << 30);
    let all = DiskOpts {
        budget: usize::MAX,
        ..opts(&dir)
    };
    let tier = open(&all, &mut held);
    let share = held.disk_budget as f64 / tier.store.free_bytes().unwrap() as f64;
    assert!((0.9..1.1).contains(&share), "{share}");
    drop(tier);
    let full = DiskOpts {
        free_floor: u64::MAX,
        ..opts(&dir)
    };
    let tier = open(&full, &mut held);
    assert_eq!(held.disk_budget, 0);
    assert_eq!(turn_on(&tier, &mut held, &toks(1, 3000)).1, 0);
}

/// A device without room for a state costs the prompt one reading, not the files; one that calls the
/// state invalid costs the files.
#[test]
fn a_restore_without_memory_keeps_the_files() {
    let dir = tmpdir("memory").join("model");
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    let chat = toks(1, 3000);
    turn_on(&tier, &mut held, &chat);
    let named: Vec<Key> = chat.iter().map(|&token| Key::Tok(token)).collect();
    for (no_memory, left) in [(true, 1), (false, 0)] {
        let mut device = Dev {
            no_memory,
            import_fails: !no_memory,
            ..by_rows()
        };
        let start = held
            .prepare(&mut device, &mut Vec::new(), &named, true)
            .unwrap();
        assert_eq!((start.keep, start.load_error.is_some()), (0, true));
        assert_eq!(held.disk_len(), left, "without memory: {no_memory}");
    }
}

/// Files that cannot be opened now are neither used nor deleted.
#[cfg(unix)]
#[test]
fn files_out_of_reach_are_kept() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tmpdir("reach").join("model");
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    let chat = toks(1, 3000);
    turn_on(&tier, &mut held, &chat);
    let folder = tier
        .store
        .path_for(&chat.iter().map(|&t| Key::Tok(t)).collect::<Vec<_>>());
    drop(tier);
    let allow = |file: &str, mode| {
        let rights = std::fs::Permissions::from_mode(mode);
        std::fs::set_permissions(folder.join(file), rights).unwrap();
    };
    for file in ["index", "rows", "state-0"] {
        allow(file, 0);
        if std::fs::File::open(folder.join(file)).is_ok() {
            return;
        }
        let mut held = cache(0);
        let tier = open(&opts(&dir), &mut held);
        assert_eq!(held.disk_len(), 0, "{file}");
        drop(tier);
        allow(file, 0o600);
    }
    let mut held = cache(0);
    let tier = open(&opts(&dir), &mut held);
    allow("state-0", 0);
    assert_eq!(turn_on(&tier, &mut held, &chat).0, 0);
    allow("state-0", 0o600);
    assert!(turn_on(&tier, &mut held, &chat).0 > 0, "it was kept");
}

/// The same bytes under another layout are another engine's.
#[test]
fn another_layout_starts_anew() {
    let dir = tmpdir("layout").join("model");
    let mut held = cache(0);
    turn_on(&open(&opts(&dir), &mut held), &mut held, &toks(1, 3000));
    let other = vec![konyok_graph::SectionLayout {
        row: 8,
        ratio: 1,
        pooled: 0,
    }];
    assert_ne!(other, by_rows().snapshot_layout());
    let mut held = cache(0);
    let tier = DiskTier::open(&opts(&dir), &mut held, other).unwrap();
    assert_eq!(held.disk_len(), 0);
    assert!(turn_on(&tier, &mut held, &toks(1, 3000)).1 > 0);
    assert_eq!(tier.writer.stats().errors, 0);
}

/// A state whose rows are gone and that nobody writes is an error at once.
#[test]
fn a_state_without_its_rows_is_not_waited_for() {
    use konyok_cache::disk::{Size, Store};
    use konyok_cache::persist::{DiskRef, Waiting};
    let dir = tmpdir("base");
    let half = DiskRef {
        path: dir.join("gone.hhpc"),
        store: Store::open(&dir, "x").unwrap(),
        hi: 128,
        size: Size::default(),
        by_rows: true,
        pending: std::sync::Mutex::new(Some(Waiting {
            snap: Arc::new(konyok_graph::Snap {
                lo: 64,
                hi: 128,
                ..Default::default()
            }),
            hold: None,
        })),
        written: std::sync::Mutex::new(std::sync::mpsc::channel().1),
        fetched: std::sync::Mutex::new(None),
    };
    assert!(half.read(&by_rows().snapshot_layout()).is_err());
}

/// A snapshot that can never fit does not keep the one behind it off the disk.
#[test]
fn a_snapshot_over_the_room_does_not_hold_up_the_next() {
    let dir = tmpdir("starve").join("model");
    let small = DiskOpts {
        budget: 2000 * 24 + 8192,
        ..opts(&dir)
    };
    let mut held = cache(0);
    let tier = open(&small, &mut held);
    for (seed, len) in [(1, 3000), (2, 1500)] {
        let (mut device, mut keys) = live(&mut held, &toks(seed, len));
        let other: Vec<Key> = toks(9 + seed, 200).into_iter().map(Key::Tok).collect();
        held.prepare(&mut device, &mut keys, &other, true).unwrap();
    }
    assert!(tier.persist_parked(&mut held, Occasion::Leaving));
    assert!(!tier.persist_parked(&mut held, Occasion::Leaving));
    tier.writer.wait();
    assert_eq!((held.len(), held.disk_len()), (2, 1));
}

/// While a conversation goes on it is written after enough new positions only; what is left goes to
/// disk when it leaves the memory.
#[test]
fn a_running_conversation_is_written_after_many_new_positions() {
    let dir = tmpdir("often").join("model");
    let seldom = DiskOpts {
        min_tokens: 1000,
        ..opts(&dir)
    };
    let mut held = cache(0);
    let tier = open(&seldom, &mut held);
    let mut chat = toks(1, 900);
    let mut wrote = Vec::new();
    for turn in 0..6 {
        let (mut device, mut keys) = live(&mut held, &chat);
        let ended = Occasion::TurnEnded;
        wrote.push(tier.persist_live(&mut device, &mut keys, &mut held, ended));
        tier.writer.wait();
        chat.extend(toks(10 + turn, 400));
    }
    let (queued, nothing) = (Persisted::Queued, Persisted::Nothing);
    assert_eq!(wrote, [nothing, queued, nothing, nothing, queued, nothing]);
    let (mut device, mut keys) = live(&mut held, &chat);
    let left = tier.persist_live(&mut device, &mut keys, &mut held, Occasion::Leaving);
    assert_eq!((left, held.disk_len()), (queued, 1));
}
