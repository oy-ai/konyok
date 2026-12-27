// SPDX-License-Identifier: Apache-2.0

//! Split GGUF (`shards.rs`, W1-07) and the file places of `WeightSource` (N05), on tiny shards
//! written with `GgufWriter`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use konyok_core::{ErrorKind, GgmlType};
use konyok_loader::gguf::{GgufFile, GgufValue, GgufWriter};
use konyok_loader::source::sha256_hex;
use konyok_loader::{WeightSource, open_weights, shards};
use std::path::{Path, PathBuf};

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("shards-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn shard(d: &Path, k: usize, n: usize) -> PathBuf {
    d.join(format!("m-{k:05}-of-{n:05}.gguf"))
}

/// Shard `k` of `n` holding f32 tensors `names`, tensor `i` filled with `k * 10 + i`.
fn write(d: &Path, k: usize, n: usize, names: &[&str]) -> PathBuf {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", GgufValue::Str("tiny".into()))
        .kv("split.no", GgufValue::U32(k as u32 - 1));
    for (i, t) in names.iter().enumerate() {
        let v = (k * 10 + i) as f32;
        w.tensor(
            t,
            &[2, 3],
            GgmlType::F32,
            [v; 6].iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
    }
    let p = shard(d, k, n);
    w.write(&p).unwrap();
    p
}

fn three(d: &Path) -> Vec<PathBuf> {
    vec![
        write(d, 1, 3, &["a", "b"]),
        write(d, 2, 3, &["c"]),
        write(d, 3, 3, &["d", "e"]),
    ]
}

#[test]
fn gguf_places() {
    let d = dir("one");
    let p = d.join("one.gguf");
    let mut w = GgufWriter::new();
    w.tensor("x", &[4], GgmlType::F32, vec![7; 16])
        .tensor("y", &[3], GgmlType::F32, vec![9; 12]);
    w.write(&p).unwrap();
    let g = GgufFile::open(&p).unwrap();
    assert_eq!(g.files(), vec![p.clone()]);
    let whole = g.file_bytes(0).unwrap();
    for name in ["x", "y"] {
        let pl = g.place(name).unwrap();
        assert_eq!(pl.file, 0);
        assert_eq!(
            pl.offset,
            g.data_offset() as u64 + g.tensor_infos()[name].offset
        );
        let (o, l) = (pl.offset as usize, pl.len as usize);
        assert_eq!(
            &whole.as_slice()[o..o + l],
            g.tensor(name).unwrap().bytes.as_slice()
        );
    }
    assert!(g.file_bytes(1).is_err());
    assert_eq!(g.place("z").unwrap_err().kind(), ErrorKind::NotFound);
}

#[test]
fn three_shards() {
    let d = dir("three");
    let paths = three(&d);
    let s = shards::open(&paths[0]).unwrap();
    assert_eq!(s.format(), "gguf_shards");
    assert_eq!(s.files(), paths);
    assert_eq!(s.tensor_names(), ["a", "b", "c", "d", "e"]);
    assert_eq!(
        s.metadata().get("split.no").and_then(|v| v.as_u64()),
        Some(0)
    );
    for (name, file, v) in [
        ("a", 0, 10.0f32),
        ("b", 0, 11.0),
        ("c", 1, 20.0),
        ("e", 2, 31.0),
    ] {
        let t = s.tensor(name).unwrap();
        assert_eq!(t.shape, [2, 3]);
        assert_eq!(&t.bytes.as_slice()[..4], v.to_le_bytes());
        let pl = s.place(name).unwrap();
        assert_eq!(pl.file, file);
        let (o, l) = (pl.offset as usize, pl.len as usize);
        assert_eq!(
            &s.file_bytes(file).unwrap().as_slice()[o..o + l],
            t.bytes.as_slice()
        );
    }
    let lines: String = paths
        .iter()
        .map(|p| {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            format!("{name}  {}\n", sha256_hex(&std::fs::read(p).unwrap()))
        })
        .collect();
    assert_eq!(s.weights_sha256().unwrap(), sha256_hex(lines.as_bytes()));
    let w = open_weights(&paths[0]).unwrap();
    assert_eq!(w.format(), "gguf_shards");
    assert_eq!(w.tensor_names().len(), 5);
}

#[test]
fn duplicate_tensor() {
    let d = dir("dup");
    let first = write(&d, 1, 2, &["a", "b"]);
    write(&d, 2, 2, &["b"]);
    let e = shards::open(&first).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Format, "{e}");
    assert!(e.to_string().contains("duplicate tensor"), "{e}");
}

#[test]
fn too_many_shards() {
    let d = dir("many");
    let first = write(&d, 1, 4097, &["a"]);
    let e = shards::open(&first).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Format, "{e}");
    assert!(e.to_string().contains("too many shards"), "{e}");
}

#[test]
fn missing_shard() {
    let d = dir("missing");
    let first = write(&d, 1, 3, &["a"]);
    write(&d, 3, 3, &["c"]);
    let e = shards::open(&first).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Io, "{e}");
    assert!(e.to_string().contains("m-00002-of-00003.gguf"), "{e}");
}
