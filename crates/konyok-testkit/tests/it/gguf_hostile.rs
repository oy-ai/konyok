// SPDX-License-Identifier: Apache-2.0

//! Hostile GGUF files: every finding of the 2026-12 GGUF audit as a regression test. Each file is a
//! tiny synthetic GGUF built with `GgufWriter` (docs/security.md lists the threat model).

use konyok_core::{GgmlType, SharedBytes};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{
    GgufFile, GgufType, GgufValue, GgufWriter, MAX_ARRAY_ELEMS, MAX_TENSOR_NAME_LEN,
};
use konyok_loader::source::{MetaValue, Metadata, WeightSource};
use std::path::Path;

fn parse(b: Vec<u8>) -> konyok_core::Result<GgufFile> {
    GgufFile::from_bytes(Path::new("hostile.gguf"), SharedBytes::from_vec(b))
}

fn f32_bytes(n: usize) -> Vec<u8> {
    (0..n).flat_map(|i| (i as f32).to_le_bytes()).collect()
}

/// Memory amplification: a u8 array element is 1 byte on disk but a 32-byte `MetaValue` in memory.
/// The parser must refuse before allocating (the audit measured 6.6 GB RSS from a 200 MB file).
#[test]
fn metadata_array_amplification_is_refused_before_allocation() {
    let n = MAX_ARRAY_ELEMS + 1;
    let mut w = GgufWriter::new();
    w.kv("k", GgufValue::Array(GgufType::U8, Vec::new()));
    let mut b = w.to_bytes().unwrap();
    let hdr = 4 + 4 + 8 + 8 + (8 + 1) + 4 + 4;
    b.truncate(hdr);
    b.extend_from_slice(&(n as u64).to_le_bytes());
    b.resize(b.len() + n, 7);
    let e = parse(b).unwrap_err().to_string();
    assert!(e.contains("exceeds the limit"), "{e}");
}

/// The in-memory metadata budget also holds across many arrays each under the per-array limit.
#[test]
fn metadata_total_budget() {
    let per = 512 * 1024;
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&40u64.to_le_bytes());
    for i in 0..40 {
        let k = format!("k{i}");
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(per as u64).to_le_bytes());
        b.resize(b.len() + per * 8, 0);
    }
    let e = parse(b).unwrap_err().to_string();
    assert!(e.contains("metadata exceeds"), "{e}");
}

/// A zero dimension let the other dimensions be anything up to i64::MAX with a 0-byte payload.
#[test]
fn zero_dimension_is_refused() {
    let mut w = GgufWriter::new();
    w.raw_tensor_info("t", &[0, 1 << 62, 1 << 62], GgmlType::F32, 0);
    let e = parse(w.to_bytes().unwrap()).unwrap_err().to_string();
    assert!(e.contains("dimension 0"), "{e}");
}

/// Two tensors at the same offset after a tensor of a type the build does not know used to alias.
#[test]
fn tensors_cannot_alias_after_an_unknown_type() {
    let mut w = GgufWriter::new();
    w.raw_tensor_info("unk", &[64], GgmlType(12345), 0);
    w.raw_tensor_info("a", &[8], GgmlType::F32, 0);
    let mut b = w.to_bytes().unwrap();
    b.resize(b.len() + 64, 0);
    let e = parse(b).unwrap_err().to_string();
    assert!(e.contains("overlaps"), "{e}");

    let mut w = GgufWriter::new();
    w.raw_tensor_info("unk", &[64], GgmlType(12345), 0);
    w.raw_tensor_info("a", &[64], GgmlType::F32, 32);
    w.raw_tensor_info("b", &[8], GgmlType::F32, 64);
    let mut b = w.to_bytes().unwrap();
    b.resize(b.len() + 512, 0);
    let e = parse(b).unwrap_err().to_string();
    assert!(e.contains("overlaps"), "{e}");

    let mut w = GgufWriter::new();
    w.raw_tensor_info("unk", &[64], GgmlType(12345), 0);
    w.raw_tensor_info("a", &[8], GgmlType::F32, 64);
    let mut b = w.to_bytes().unwrap();
    b.resize(b.len() + 128, 0);
    let g = parse(b).unwrap();
    assert_eq!(g.tensor("a").unwrap().bytes.len(), 32);
    assert!(g.tensor("unk").is_err());
}

/// Untrusted names must not reach logs raw: no control characters, bounded length.
#[test]
fn names_in_errors_are_escaped_and_bounded() {
    let key = format!("\x1b[2J\x1b[31mPWNED\nfake log line{}", "x".repeat(10_000));
    let mut w = GgufWriter::new();
    w.kv(&key, GgufValue::U32(1));
    let mut b = w.to_bytes().unwrap();
    b.truncate(b.len() - 40);
    let kend = 4 + 4 + 8 + 8 + 8 + key.len();
    b.truncate(kend + 4 + 2);
    let e = parse(b).unwrap_err().to_string();
    assert!(!e.contains('\x1b') && !e.contains('\n'), "{e:?}");
    assert!(e.len() < 400, "{} bytes", e.len());

    let mut w = GgufWriter::new();
    w.tensor(
        &"n".repeat(MAX_TENSOR_NAME_LEN + 1),
        &[8],
        GgmlType::F32,
        f32_bytes(8),
    );
    let e = parse(w.to_bytes().unwrap()).unwrap_err().to_string();
    assert!(e.contains("exceeds the limit"), "{e}");
}

/// Too many tensors / keys are refused before any allocation.
#[test]
fn huge_counts_are_refused() {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(1u64 << 40).to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    assert!(parse(b).is_err());
}

/// The first shard of a split model holds only metadata and may end before the data padding.
#[test]
fn metadata_only_shard_opens() {
    let mut w = GgufWriter::new();
    w.kv("split.count", GgufValue::U16(2));
    let mut b = w.to_bytes().unwrap();
    while b.last() == Some(&0) && b.len().is_multiple_of(32) {
        b.pop();
    }
    let g = parse(b).unwrap();
    assert!(g.tensor_names().is_empty());
}

/// `block_count = 2^36` used to allocate 2^36 layer-kind strings (1.6 TB) and abort.
#[test]
fn absurd_layer_count_is_refused() {
    let spec = ArchSpec::from_toml(
        r#"
id = "toy"
family = "causal_lm"
[match]
gguf_architecture = ["toy"]
[hparams]
n_layer = { key = "{arch}.block_count" }
[layers]
count = "n_layer"
kinds = { uniform = { kind = "attn" } }
[tensors]
tok_embd = "token_embd.weight"
[blocks.attn]
wq = "blk.{i}.attn_q.weight"
"#,
    )
    .unwrap();
    let mut m = Metadata::default();
    m.0.insert("general.architecture".into(), MetaValue::Str("toy".into()));
    m.0.insert("toy.block_count".into(), MetaValue::UInt(1 << 36));
    let e = spec.resolve(&m).unwrap_err().to_string();
    assert!(e.contains("layer count"), "{e}");
    m.0.insert("toy.block_count".into(), MetaValue::UInt(2));
    spec.resolve(&m).unwrap();
}

/// Weight maps are private and read-only.
#[test]
fn mapped_file_reads_back() {
    let dir =
        konyok_testkit::tiny::temp_root().join(format!("konyok-hostile-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("m.gguf");
    let mut w = GgufWriter::new();
    w.tensor("a", &[8], GgmlType::F32, f32_bytes(8));
    w.write(&p).unwrap();
    let g = GgufFile::open(&p).unwrap();
    assert_eq!(g.tensor("a").unwrap().bytes.as_slice(), &f32_bytes(8)[..]);
    std::fs::remove_dir_all(&dir).unwrap();
}
