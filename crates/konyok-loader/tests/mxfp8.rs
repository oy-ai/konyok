// SPDX-License-Identifier: Apache-2.0

//! The load-time MXFP8 repack ([`konyok_loader::mxfp8::repack`]) on GGUF and safetensors sources.
//!
//! * `gguf_bf16_trunk_repacks_exactly`: a GGUF laid out like `ox-ox`'s Nano `BF16-MXFP4` file (the
//!   QAT tensors as BF16 rounded to their FP8 grid, at Nano's names and shapes, next to plain BF16
//!   projections, a norm vector and an F32 tensor), read back through the GGUF reader: the grid
//!   tensors come back as MXFP8 equal value for value, every other one is kept.
//! * `gguf_with_the_private_type_is_refused`: a file cannot name MXFP8's private type.
//! * `tiny_safetensors_grid` (needs `KONYOK_MXFP8_NANO=<dir of the official Nano safetensors>`; skips
//!   without it; reads a few tensors, no model load): on the real checkpoint, the raw BF16 master
//!   weights are refused, the same weights rounded to their `qscale_weight` grid (what the GGUF
//!   conversion stores) repack exactly, with the checkpoint's own scale in every block, and the
//!   non-QAT projections are refused.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{DType, GgmlType};
use konyok_loader::WeightSource;
use konyok_loader::gguf::{GgufFile, GgufWriter};
use konyok_loader::mxfp8::{Repacked, repack};
use konyok_quant::mxfp8::{
    BLOCK_BYTES, QK, decode_block, e4m3_to_f32, e8m0_to_f32, encode_block_scaled,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn bf16_values(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
        .collect()
}

/// On-grid values (`e4m3 · 2^(e − 127)`, `e` in Nano's 112..=120 per block).
fn on_grid(rng: &mut Rng, n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n / QK {
        let s = e8m0_to_f32(112 + (rng.next() % 9) as u8);
        v.extend((0..QK).map(|_| {
            let mut q = (rng.next() & 0xFF) as u8;
            if q & 0x7F == 0x7F {
                q ^= 1;
            }
            e4m3_to_f32(q) * s
        }));
    }
    v
}

/// Ordinary BF16 weights (8 significant bits).
fn plain(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let u = (rng.next() % 2001) as f32 / 1000.0 - 1.0;
            f32::from_bits((u * 0.02).to_bits() & 0xFFFF_0000)
        })
        .collect()
}

fn check_equal(t: &konyok_loader::RawTensor, want: &[f32]) {
    let cols = *t.shape.last().unwrap();
    let rb = cols / QK * BLOCK_BYTES;
    let mut v = [0f32; QK];
    for (r, row) in t.bytes.as_slice().chunks_exact(rb).enumerate() {
        for (b, block) in row.as_chunks::<BLOCK_BYTES>().0.iter().enumerate() {
            decode_block(block, &mut v);
            for j in 0..QK {
                let w = want[r * cols + b * QK + j];
                assert_eq!(
                    v[j].to_bits(),
                    w.to_bits(),
                    "{} [{r}, {}]",
                    t.name,
                    b * QK + j
                );
            }
        }
    }
}

#[test]
fn gguf_bf16_trunk_repacks_exactly() {
    let mut rng = Rng(7);
    let specs: [(&str, [usize; 2], bool); 9] = [
        ("blk.5.attn_q.weight", [4096, 3072], true),
        ("blk.5.attn_k.weight", [256, 3072], true),
        ("blk.5.attn_output.weight", [3072, 4096], true),
        ("blk.5.indexer.attn_q_b.weight", [512, 3072], true),
        ("blk.5.ffn_up_shexp.weight", [4096, 3072], true),
        ("blk.1.ffn_down.weight", [3072, 12288], true),
        ("blk.40.nextn.eh_proj.weight", [3072, 6144], true),
        ("blk.0.attn_q.weight", [3072, 3072], false),
        ("blk.5.ffn_latent_down.weight", [768, 3072], false),
    ];
    let mut writer = GgufWriter::new();
    let mut want = Vec::new();
    for (name, shape, grid) in specs {
        let n = shape[0] * shape[1];
        let v = if grid {
            on_grid(&mut rng, n)
        } else {
            plain(&mut rng, n)
        };
        writer.tensor(name, &shape, GgmlType::BF16, bf16_bytes(&v));
        want.push((name, v, grid));
    }
    let norm = plain(&mut rng, 3072);
    writer.tensor(
        "blk.5.ffn_norm.weight",
        &[3072],
        GgmlType::BF16,
        bf16_bytes(&norm),
    );
    writer.tensor(
        "blk.5.ffn_exp_probs_b.bias",
        &[512],
        GgmlType::F32,
        vec![0u8; 512 * 4],
    );
    let bytes = writer.to_bytes().unwrap();
    let f = GgufFile::from_bytes(
        std::path::Path::new("nano-like.gguf"),
        konyok_core::SharedBytes::from_vec(bytes),
    )
    .unwrap();
    for (name, v, grid) in &want {
        let t = f.tensor(name).unwrap();
        assert_eq!(t.dtype, DType::BF16);
        match repack(&t).unwrap() {
            Repacked::Mxfp8(m) => {
                assert!(grid, "{name}: plain BF16 repacked");
                assert_eq!(m.ggml_type, Some(GgmlType(1008)));
                assert_eq!(m.shape, t.shape);
                assert_eq!(m.bytes.len(), t.bytes.len() / 64 * 33);
                check_equal(&m, v);
                assert_eq!(bf16_values(t.bytes.as_slice()), *v);
            }
            Repacked::NotExact(r) => assert!(!grid, "{name}: refused at {r:?}"),
            Repacked::NotApplicable => panic!("{name}: not applicable"),
        }
    }
    for name in ["blk.5.ffn_norm.weight", "blk.5.ffn_exp_probs_b.bias"] {
        let t = f.tensor(name).unwrap();
        assert!(
            matches!(repack(&t).unwrap(), Repacked::NotApplicable),
            "{name}"
        );
    }
}

/// A GGUF that names the engine-private type is refused with an error that says why.
#[test]
fn gguf_with_the_private_type_is_refused() {
    let mut writer = GgufWriter::new();
    writer.tensor(
        "blk.0.attn_q.weight",
        &[1, QK],
        GgmlType(1008),
        vec![0u8; BLOCK_BYTES],
    );
    let error = GgufFile::from_bytes(
        std::path::Path::new("private-type.gguf"),
        konyok_core::SharedBytes::from_vec(writer.to_bytes().unwrap()),
    )
    .unwrap_err();
    let text = error.to_string();
    assert!(
        text.contains("type 1008 (mxfp8) cannot be loaded from a file"),
        "{text}"
    );
}

/// The official checkpoint: BF16 master weights + `qscale_weight` (F32 powers of two).
#[test]
fn tiny_safetensors_grid() {
    let Ok(dir) = std::env::var("KONYOK_MXFP8_NANO") else {
        eprintln!("KONYOK_MXFP8_NANO not set: skipped");
        return;
    };
    let mut shards: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    shards.sort();
    let srcs: Vec<_> = shards
        .iter()
        .map(|p| konyok_loader::safetensors::SafetensorsSource::open(p).unwrap())
        .collect();
    let get = |name: &str| -> konyok_loader::RawTensor {
        for s in &srcs {
            if let Ok(t) = s.tensor(name) {
                return t;
            }
        }
        panic!("{name}: not in {dir}");
    };
    let quant_aware = [
        "layers.5.attention.wq",
        "layers.5.attention.wk",
        "layers.5.attention.wv",
        "layers.5.attention.wo",
        "layers.5.attention.indexer.wq_b",
        "layers.5.shared_experts.w1",
        "layers.5.shared_experts.w2",
        "layers.1.ffn.ffn.w1",
        "layers.1.ffn.ffn.w2",
        "mtp_linear",
    ];
    for base in quant_aware {
        let w = get(&format!("{base}.weight"));
        let q = get(&format!("{base}.qscale_weight"));
        let (rows, cols) = (w.shape[0], w.shape[1]);
        assert_eq!(q.shape, vec![rows, cols / QK], "{base}");
        let r = repack(&w).unwrap();
        assert!(matches!(r, Repacked::NotExact(_)), "{base}: raw BF16 {r:?}");
        let vals = bf16_values(w.bytes.as_slice());
        let scales: Vec<f32> = q
            .bytes
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut packed = Vec::with_capacity(rows * cols / QK * BLOCK_BYTES);
        let mut grid = Vec::with_capacity(rows * cols);
        let mut d = [0f32; QK];
        for (i, &s) in scales.iter().enumerate() {
            let bits = s.to_bits();
            assert!(
                bits & 0x7F_FFFF == 0 && s > 0.0,
                "{base}: scale {s} is not a power of two"
            );
            let e = (bits >> 23) as u8;
            let block = encode_block_scaled(&vals[i * QK..(i + 1) * QK], e);
            decode_block(&block, &mut d);
            grid.extend_from_slice(&d);
            packed.extend_from_slice(&block);
        }
        let g = konyok_loader::RawTensor {
            name: w.name.clone(),
            dtype: DType::BF16,
            ggml_type: None,
            shape: w.shape.clone(),
            bytes: konyok_core::SharedBytes::from_vec(bf16_bytes(&grid)),
        };
        assert_eq!(bf16_values(g.bytes.as_slice()), grid, "{base}");
        let Repacked::Mxfp8(m) = repack(&g).unwrap() else {
            panic!("{base}: the grid-rounded tensor did not repack");
        };
        check_equal(&m, &grid);
        let mb = m.bytes.as_slice();
        let (mut same, mut total) = (0usize, 0usize);
        for (i, block) in mb.as_chunks::<BLOCK_BYTES>().0.iter().enumerate() {
            let want = &packed[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
            if want[1..].iter().any(|&c| e4m3_to_f32(c & 0x7F) > 224.0) {
                total += 1;
                same += usize::from(block[..] == *want);
            }
        }
        eprintln!(
            "{base} [{rows}, {cols}]: raw BF16 refused; grid-rounded repacked exactly, {} -> {} bytes; checkpoint scale kept in {same}/{total} full-range blocks",
            w.bytes.len(),
            mb.len()
        );
        assert_eq!(same, total, "{base}");
    }
    for name in [
        "layers.0.attention.wq.weight",
        "layers.5.gate.weight",
        "layers.5.routed_expert_down_proj.weight",
        "layers.5.routed_expert_up_proj.weight",
    ] {
        let r = repack(&get(name)).unwrap();
        assert!(matches!(r, Repacked::NotExact(_)), "{name}: {r:?}");
        eprintln!("{name}: plain BF16, refused");
    }
}
