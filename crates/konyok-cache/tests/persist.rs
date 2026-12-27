// SPDX-License-Identifier: Apache-2.0

//! M3 W5-03: the disk tier over a mock [`DeviceDecode`]: the live sequence goes to a file, a
//! restart indexes it and a request restores from it; `model_ident` follows the files.
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/dev.rs"]
mod dev;

use dev::Dev;
use konyok_cache::disk::Store;
use konyok_cache::keys::Key;
use konyok_cache::persist::{DiskRef, DiskTier, Stored, Writer, model_ident};
use konyok_cache::snap::{CacheOpts, PromptCache};
use konyok_graph::DeviceDecode;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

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

#[test]
fn the_live_sequence_survives_a_restart_on_disk() {
    let dir = tmpdir("live");
    let store = Store::open(&dir, "mock").unwrap();
    let mut tier = DiskTier {
        store: store.clone(),
        writer: Writer::start(store.clone()),
        persist_ms: 0,
    };
    let mut c = cache(1 << 30);
    let (mut d, mut keys) = (Dev::new(), Vec::new());
    let a = toks(1, 3000);
    let pk: Vec<Key> = a.iter().map(|&t| Key::Tok(t)).collect();
    let o = c.prepare(&mut d, &mut keys, &pk, true).unwrap();
    run(&mut d, &a, o.keep);
    keys.extend_from_slice(&pk);
    tier.persist_live(&mut d, &mut keys, &mut c);
    assert_eq!(c.disk_len(), 1);
    tier.persist_live(&mut d, &mut keys, &mut c);
    assert_eq!(c.disk_len(), 1);
    tier.writer.finish();

    let (ix, rej) = store.index::<Key>();
    assert!(rej.is_empty(), "{rej:?}");
    assert_eq!((ix.len(), &ix[0].keys), (1, &pk));
    let mut c = cache(1 << 30);
    for i in ix {
        let r = DiskRef {
            path: i.path,
            store: store.clone(),
            pending: Mutex::new(None),
        };
        assert!(c.add_disk(
            i.keys,
            i.prompt_len,
            i.lo,
            Stored::Disk(Arc::new(r)),
            i.bytes
        ));
    }
    let mut a2 = a.clone();
    a2.extend(toks(2, 500));
    let pk2: Vec<Key> = a2.iter().map(|&t| Key::Tok(t)).collect();
    let (mut d, mut keys) = (Dev::new(), Vec::new());
    let o = c.prepare(&mut d, &mut keys, &pk2, true).unwrap();
    assert!(o.from_disk && o.keep >= 2900, "{o:?}");
    assert_eq!(d.st, Dev::expect(&a2[..o.keep]));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dropped_snapshots_lose_their_files() {
    let dir = tmpdir("drop");
    let store = Store::open(&dir, "mock").unwrap();
    let mut tier = DiskTier {
        store: store.clone(),
        writer: Writer::start(store.clone()),
        persist_ms: 0,
    };
    let mut c = cache(3000 * 8 + 3000 * 16 + 8192);
    let mut d = Dev::new();
    for seed in [1, 2] {
        let a = toks(seed, 3000);
        let keys: Vec<Key> = a.iter().map(|&t| Key::Tok(t)).collect();
        d.truncate(0);
        run(&mut d, &a, 0);
        let s = d.export(0, a.len()).unwrap();
        assert!(tier.add(&mut c, &keys, a.len(), Arc::new(s)).is_some());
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
