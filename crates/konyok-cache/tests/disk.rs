// SPDX-License-Identifier: Apache-2.0

//! M3 W5-02: prompt cache files (moved from `ds:pdisk.rs`).
#![allow(clippy::unwrap_used, clippy::panic)]

use konyok_cache::disk::*;
use konyok_core::Result;
use std::borrow::Cow;
use std::path::PathBuf;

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
#[derive(Debug, PartialEq)]
struct S {
    n: u64,
    a: Vec<u8>,
    b: Vec<u8>,
}
impl DiskSnap for S {
    fn meta(&self) -> Vec<u64> {
        vec![self.n]
    }
    fn sections(&self) -> Vec<Cow<'_, [u8]>> {
        vec![Cow::Borrowed(&self.a), Cow::Borrowed(&self.b)]
    }
    fn rebuild(meta: &[u64], mut s: Vec<Vec<u8>>) -> Result<S> {
        let b = s.pop().unwrap();
        let a = s.pop().unwrap();
        Ok(S { n: meta[0], a, b })
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("konyok-pdisk-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn sample(n: usize) -> (Vec<K>, S) {
    let keys: Vec<K> = (0..n as u32).map(|i| K(i * 7 + 1)).collect();
    let s = S {
        n: n as u64,
        a: (0..n * 3).map(|i| (i * 13) as u8).collect(),
        b: vec![5u8; 40_000_000],
    };
    (keys, s)
}

#[test]
fn round_trip_and_index() {
    let d = tmpdir("rt");
    let st = Store::open(&d, "model x").unwrap();
    let (keys, s) = sample(5000);
    let p = st.path_for(&keys);
    let n = st.write(&p, &keys, 4000, 3000, 5000, &s).unwrap();
    assert_eq!(n as u64, std::fs::metadata(&p).unwrap().len());
    let (ix, rej) = st.index::<K>();
    assert!(rej.is_empty(), "{rej:?}");
    assert_eq!(ix.len(), 1);
    assert_eq!(
        (
            ix[0].keys == keys,
            ix[0].prompt_len,
            ix[0].lo,
            ix[0].hi,
            ix[0].bytes
        ),
        (true, 4000, 3000, 5000, n)
    );
    let (r, lo, hi): (S, _, _) = st.read::<K, S>(&p).unwrap();
    assert_eq!((r == s, lo, hi), (true, 3000, 5000));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn corrupt_truncated_and_foreign_files_are_rejected() {
    let d = tmpdir("bad");
    let st = Store::open(&d, "model x").unwrap();
    let (keys, s) = sample(3000);
    let write = |name: &str| {
        let p = d.join(name);
        st.write(&p, &keys, 2000, 0, 3000, &s).unwrap();
        p
    };
    let p = write("payload.hhpc");
    let mut b = std::fs::read(&p).unwrap();
    let l = b.len();
    b[l - 10] ^= 0xff;
    std::fs::write(&p, &b).unwrap();
    assert!(
        st.read::<K, S>(&p)
            .is_err_and(|e| e.to_string().contains("payload crc"))
    );
    let p = write("header.hhpc");
    let mut b = std::fs::read(&p).unwrap();
    b[30] ^= 1;
    std::fs::write(&p, &b).unwrap();
    let p = write("keys.hhpc");
    let mut b = std::fs::read(&p).unwrap();
    let hlen = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    b[16 + hlen + 4 + 5] ^= 1;
    std::fs::write(&p, &b).unwrap();
    let p = write("short.hhpc");
    let b = std::fs::read(&p).unwrap();
    std::fs::write(&p, &b[..b.len() - 1]).unwrap();
    let p = write("format.hhpc");
    let mut b = std::fs::read(&p).unwrap();
    b[8] = 99;
    std::fs::write(&p, &b).unwrap();
    std::fs::write(d.join("junk.hhpc"), b"hello").unwrap();
    std::fs::write(d.join(".tmp-x.hhpc-1"), b"partial").unwrap();
    let other = Store::open(&d, "model y").unwrap();
    let (k2, s2) = sample(100);
    other
        .write(&d.join("foreign.hhpc"), &k2, 50, 0, 100, &s2)
        .unwrap();
    let (ix, rej) = st.index::<K>();
    let names: Vec<String> = ix
        .iter()
        .map(|i| i.path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["payload.hhpc"], "{rej:?}");
    assert_eq!(rej.len(), 7, "{rej:?}");
    for (p, why) in &rej {
        assert!(!p.exists(), "{} kept ({why})", p.display());
    }
    assert!(
        rej.iter().any(|(_, w)| w.contains("another model")),
        "{rej:?}"
    );
    let (ix2, _) = other.index::<K>();
    assert!(ix2.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}
