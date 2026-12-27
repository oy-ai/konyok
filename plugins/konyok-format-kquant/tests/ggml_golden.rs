// SPDX-License-Identifier: Apache-2.0

//! Every block format against ggml's own `to_float` (the libggml-base of Homebrew ggml 0.29.0,
//! which llama.cpp 0.9.0 serves the live models with): `tests/golden/*.bin`, made by
//! `tools/ggml-tables/{blocks.py,golden.c}` from real blocks of the DeepSeek V4.1 Flash and Hy4
//! GGUFs and from random blocks. Bit-exact: the hash of each block's f32 bits must match.
#![allow(clippy::unwrap_used)]

use konyok_core::GgmlType;
use konyok_quant::format_for_ggml;

fn fnv(v: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

#[test]
fn every_fixture_matches_ggml_bit_for_bit() {
    konyok_core::link_plugins!(konyok_format_kquant);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    assert!(files.len() >= 20, "fixtures missing in {}", dir.display());
    let mut bad = Vec::new();
    for p in files {
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[..4], b"HHGQ");
        let (t, bb, be, nb) = (
            u32le(&b, 4),
            u32le(&b, 8) as usize,
            u32le(&b, 12) as usize,
            u32le(&b, 16) as usize,
        );
        let f = format_for_ggml(GgmlType(t)).unwrap();
        assert_eq!(
            (f.block_bytes(), f.block_elems()),
            (bb, be),
            "{}",
            p.display()
        );
        let blocks = &b[20..20 + nb * bb];
        let hashes = &b[20 + nb * bb..20 + nb * bb + 8 * nb];
        let first: Vec<f32> = b[20 + nb * bb + 8 * nb..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut out = vec![0f32; be];
        let mut wrong = 0;
        for i in 0..nb {
            f.decode_block(&blocks[i * bb..(i + 1) * bb], &mut out)
                .unwrap();
            if i == 0 {
                for (j, (g, w)) in out.iter().zip(&first).enumerate() {
                    assert!(
                        g.to_bits() == w.to_bits(),
                        "{} block 0 value {j}: {g} vs ggml {w}",
                        p.display()
                    );
                }
            }
            if fnv(&out) != u64::from_le_bytes(hashes[8 * i..8 * i + 8].try_into().unwrap()) {
                wrong += 1;
            }
        }
        eprintln!(
            "{}: {nb} blocks, {wrong} differ",
            p.file_name().unwrap().to_string_lossy()
        );
        if wrong > 0 {
            bad.push(p.display().to_string());
        }
    }
    assert!(bad.is_empty(), "not bit-exact: {bad:?}");
}

konyok_backend::with_cube! {
    /// The reference decoder of the `#[cube]` DeepSeek GEMVs (`konyok_quant::cube::kq_gemv_iq`, the
    /// `#[konyok_kernel]` tests' f64 weights) is ggml's too: the same fixtures, bit for bit.
    #[test]
    fn cube_gemv_reference_matches_ggml_bit_for_bit() {
        use konyok_quant::cube::kq_gemv_iq::{DskFmt, dequant_block};
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
        let mut seen = std::collections::BTreeMap::new();
        for p in std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()) {
            let b = std::fs::read(&p).unwrap();
            let fmt = match u32le(&b, 4) {
                11 => DskFmt::Q3K,
                16 => DskFmt::Iq2Xxs,
                17 => DskFmt::Iq2Xs,
                22 => DskFmt::Iq2S,
                18 => DskFmt::Iq3Xxs,
                21 => DskFmt::Iq3S,
                39 => DskFmt::Mxfp4,
                _ => continue,
            };
            let (bb, be, nb) = (u32le(&b, 8) as usize, u32le(&b, 12) as usize, u32le(&b, 16) as usize);
            assert_eq!((fmt.block_bytes(), fmt.qk()), (bb, be));
            let blocks = &b[20..20 + nb * bb];
            let hashes = &b[20 + nb * bb..20 + nb * bb + 8 * nb];
            let mut out = vec![0f32; be];
            for i in 0..nb {
                dequant_block(fmt, &blocks[i * bb..(i + 1) * bb], &mut out);
                let want = u64::from_le_bytes(hashes[8 * i..8 * i + 8].try_into().unwrap());
                assert_eq!(fnv(&out), want, "{} block {i}", p.display());
            }
            *seen.entry(format!("{fmt:?}")).or_insert(0) += nb;
        }
        eprintln!("{seen:?}");
        assert_eq!(seen.len(), 7, "a DeepSeek format has no fixture: {seen:?}");
    }
}
