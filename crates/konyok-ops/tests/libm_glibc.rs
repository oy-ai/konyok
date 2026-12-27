// SPDX-License-Identifier: Apache-2.0

//! `konyok_ops::libm` against the pinned x86-64 glibc fingerprint (`tools/mac/libm-fingerprint.
//! x86_64-linux-gnu.json`, written on the Linux CUDA box by the same computation as
//! `cargo run -p konyok-ops --example libm_fingerprint`).
//!
//! This is the fail-before/pass-after test for the glibc reimplementation: with `f32::exp` (the
//! host libm) the `expf` and `sigmoidf` hashes are Apple's on macOS and differ; with
//! [`konyok_ops::libm`] they equal the reference on every OS.
//!
//! Only the functions [`konyok_ops::libm`] implements are asserted. `powf` still differs and is
//! listed in the module's TODO; asserting it here would only pin the host libm. (The `_rope` angle sets are built with the host `powf` of six constants, which agrees.)

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_ops::libm;

const N: usize = 1 << 20;

fn fnv(bits: impl Iterator<Item = u64>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bits {
        for byte in b.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// `n` points evenly spaced on `[lo, hi]`, computed in f64 and rounded once — the example's
/// `linspace`, which the reference hashes were produced with.
fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (lo + (hi - lo) * i as f64 / (n - 1) as f64) as f32)
        .collect()
}

fn hash_of(v: &[f32]) -> String {
    format!("{:016x}", fnv(v.iter().map(|x| u64::from(x.to_bits()))))
}

/// The reference JSON is a flat `"name": "hash"` object; read the one key we need.
fn reference(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/mac/libm-fingerprint.x86_64-linux-gnu.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let key = format!("\"{name}\": \"");
    let at = text
        .find(&key)
        .unwrap_or_else(|| panic!("{name} not in {path:?}"))
        + key.len();
    text[at..].split('"').next().unwrap().to_string()
}

#[test]
fn expf_matches_glibc_on_the_whole_f32_range() {
    let xs = linspace(-104.0, 89.0, N);
    let got = hash_of(&xs.iter().map(|&x| libm::expf(x)).collect::<Vec<_>>());
    assert_eq!(got, reference("expf"), "expf over [-104, 89]");
}

#[test]
fn logf_matches_glibc_on_the_positive_normals() {
    let (lo, hi) = (0x0080_0000u32, 0x7f7f_ffffu32);
    let step = (hi - lo) / N as u32;
    let xs: Vec<f32> = (0..N as u32)
        .map(|i| f32::from_bits(lo + i * step))
        .collect();
    let got = hash_of(&xs.iter().map(|&x| libm::logf(x)).collect::<Vec<_>>());
    assert_eq!(got, reference("logf"), "logf over the positive normals");
}

#[test]
fn softplusf_matches_glibc() {
    let xs = linspace(-30.0, 30.0, N);
    let got = hash_of(&xs.iter().map(|&x| libm::softplusf(x)).collect::<Vec<_>>());
    assert_eq!(got, reference("softplusf"), "softplusf over [-30, 30]");
}

#[test]
fn sigmoidf_matches_glibc() {
    let xs = linspace(-30.0, 30.0, N);
    let got = hash_of(&xs.iter().map(|&x| libm::sigmoidf(x)).collect::<Vec<_>>());
    assert_eq!(got, reference("sigmoidf"), "sigmoidf over [-30, 30]");
}

#[test]
fn siluf_is_the_ggml_formula() {
    for &x in &[-8.0f32, -1.0, -0.0, 0.0, 0.5, 1.0, 3.0, 20.0] {
        assert_eq!(libm::siluf(x), x / (1.0 + libm::expf(-x)));
    }
}

#[test]
fn sinf_cosf_match_glibc() {
    let lin = linspace(0.0, 300_000.0, N);
    let got = hash_of(&lin.iter().map(|&x| libm::sinf(x)).collect::<Vec<_>>());
    assert_eq!(got, reference("sinf"), "sinf over [0, 300000]");
    let got = hash_of(&lin.iter().map(|&x| libm::cosf(x)).collect::<Vec<_>>());
    assert_eq!(got, reference("cosf"), "cosf over [0, 300000]");
}

/// The RoPE angles of the M1 models (`examples/libm_fingerprint.rs::rope_angles`).
fn rope_angles() -> Vec<f32> {
    let mut out = Vec::new();
    for &theta in &[10_000.0f32, 1_000_000.0, 10_000_000.0] {
        for &n_rot in &[64usize, 128] {
            let theta_scale = theta.powf(-2.0 / n_rot as f32);
            let mut p = 0u32;
            while p <= 262_144 {
                let mut th = p as f32;
                for _ in 0..n_rot / 2 {
                    out.push(th);
                    th *= theta_scale;
                }
                p += if p < 4096 { 1 } else { 97 };
            }
        }
    }
    out
}

#[test]
fn rope_sinf_cosf_match_glibc() {
    let a = rope_angles();
    let got = hash_of(&a.iter().map(|&x| libm::cosf(x)).collect::<Vec<_>>());
    assert_eq!(got, reference("cosf_rope"), "cosf on the RoPE angles");
    let got = hash_of(&a.iter().map(|&x| libm::sinf(x)).collect::<Vec<_>>());
    assert_eq!(got, reference("sinf_rope"), "sinf on the RoPE angles");
}
