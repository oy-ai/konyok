// SPDX-License-Identifier: Apache-2.0

//! Fingerprint of the platform libm over the inputs the `GgmlCpu` emulation feeds it.
//!
//! The L2 bit-exact path calls `expf` (online softmax in `konyok-attn::ggml_cpu`, the softmax tails in
//! `konyok-ops::ggml`, GDN sigmoid/softplus in `konyok-gdn::ggml`), `logf` (softplus), `powf` and
//! `cosf`/`sinf` (the RoPE tables of `konyok-attn::rope`). The pinned oracle is llama.cpp-hh on x86-64
//! glibc, so the engine equals it bit for bit only where the libm returns glibc's bits. `expf`,
//! `sigmoidf`, `logf` and `softplusf` are [`konyok_ops::libm`]'s own glibc transcription and therefore
//! agree on every OS; `powf`, `cosf`/`sinf` (and the `_rope` pair, whose inputs are built with
//! `powf`) still go through the *host* libm — glibc by construction on linux-gnu, but macOS
//! libsystem_m and the Windows CRT are different implementations. This tool says, on a new host,
//! whether they agree:
//!
//! ```text
//! cargo run --release -p konyok-ops --example libm_fingerprint                 # print the fingerprint
//! cargo run --release -p konyok-ops --example libm_fingerprint -- --check tools/mac/libm-fingerprint.x86_64-linux-gnu.json
//! cargo run --release -p konyok-ops --example libm_fingerprint -- --dump DIR   # raw result bits per function
//! ```
//!
//! `--check` exits 1 when any function's hash differs; `--dump` writes `<fn>.bin` (little-endian
//! result bits, input order) so two hosts can be diffed value by value (`cmp -l a.bin b.bin`).
//! The inputs are deterministic (no RNG crate, no time), so a fingerprint is a pure function of
//! the libm (and of the f32 arithmetic that builds the RoPE angles, which is IEEE-exact).
#![allow(clippy::print_stdout)]

use konyok_ops::libm;
use std::collections::BTreeMap;
use std::io::Write as _;

const N: usize = 1 << 20;

/// The functions on the L2 (bonsai, `GgmlCpu`) logits path. The others are informational: `tanhf`
/// (tanh-GELU: Laya, judged at 1e-4), the f64 pair (the sampler, after the logits).
const L2_PATH: &[&str] = &[
    "expf",
    "sigmoidf",
    "softplusf",
    "logf",
    "powf",
    "cosf_rope",
    "sinf_rope",
    "cosf",
    "sinf",
];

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

/// `n` points evenly spaced on `[lo, hi]` (computed in f64, rounded once).
fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (lo + (hi - lo) * i as f64 / (n - 1) as f64) as f32)
        .collect()
}

/// Every `step`-th positive normal f32 (log-uniform coverage of the whole range).
fn positive_normals(n: usize) -> Vec<f32> {
    let (lo, hi) = (0x0080_0000u32, 0x7f7f_ffffu32);
    let step = (hi - lo) / n as u32;
    (0..n as u32)
        .map(|i| f32::from_bits(lo + i * step))
        .collect()
}

/// The RoPE angles exactly as `konyok_attn::rope::cos_sin` (`FreqConvention::Ggml`) builds them:
/// `theta_scale = theta^(-2/n_rot)`, `th *= theta_scale` per pair, for the thetas and widths of
/// the M1 models and positions up to 262144 (bonsai's context).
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

type Case = (&'static str, Vec<u64>);

fn cases() -> Vec<Case> {
    let f = |v: Vec<f32>| {
        v.into_iter()
            .map(|x| u64::from(x.to_bits()))
            .collect::<Vec<_>>()
    };
    let d = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let exp_in = linspace(-104.0, 89.0, N);
    let small = linspace(-30.0, 30.0, N);
    let pos = positive_normals(N);
    let rope = rope_angles();
    let lin = linspace(0.0, 300_000.0, N);
    let mut pow_in = Vec::with_capacity(1 << 20);
    for x in linspace(1e-3, 1e7, 1024) {
        for y in linspace(-3.0, 3.0, 1024) {
            pow_in.push((x, y));
        }
    }
    vec![
        ("expf", f(exp_in.iter().map(|&x| libm::expf(x)).collect())),
        (
            "sigmoidf",
            f(small.iter().map(|&x| libm::sigmoidf(x)).collect()),
        ),
        (
            "softplusf",
            f(small.iter().map(|&x| libm::softplusf(x)).collect()),
        ),
        ("logf", f(pos.iter().map(|&x| libm::logf(x)).collect())),
        ("powf", f(pow_in.iter().map(|(x, y)| x.powf(*y)).collect())),
        ("cosf_rope", f(rope.iter().map(|x| x.cos()).collect())),
        ("sinf_rope", f(rope.iter().map(|x| x.sin()).collect())),
        ("cosf", f(lin.iter().map(|x| x.cos()).collect())),
        ("sinf", f(lin.iter().map(|x| x.sin()).collect())),
        ("tanhf", f(small.iter().map(|x| x.tanh()).collect())),
        (
            "exp_f64",
            d(exp_in.iter().map(|&x| f64::from(x).exp()).collect()),
        ),
        (
            "ln_f64",
            d(pos.iter().map(|&x| f64::from(x).ln()).collect()),
        ),
    ]
}

fn parse_check(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|l| {
            let mut parts = l.split('"').skip(1).step_by(2);
            Some((parts.next()?.to_string(), parts.next()?.to_string()))
        })
        .filter(|(k, _)| k != "host" && k != "n")
        .collect()
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let cases = cases();
    let mut got = BTreeMap::new();
    for (name, bits) in &cases {
        got.insert(
            name.to_string(),
            format!("{:016x}", fnv(bits.iter().copied())),
        );
    }
    if let Some(dir) = flag("--dump") {
        std::fs::create_dir_all(&dir)?;
        for (name, bits) in &cases {
            let mut f = std::fs::File::create(format!("{dir}/{name}.bin"))?;
            let wide = name.ends_with("_f64");
            for b in bits {
                if wide {
                    f.write_all(&b.to_le_bytes())?;
                } else {
                    f.write_all(&(*b as u32).to_le_bytes())?;
                }
            }
        }
    }
    let host = format!(
        "{}-{}-{}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        if cfg!(target_env = "gnu") {
            "gnu"
        } else {
            "other"
        }
    );
    println!("{{");
    println!("  \"host\": \"{host}\",");
    for (k, v) in &got {
        println!("  \"{k}\": \"{v}\",");
    }
    println!(
        "  \"n\": \"{}\"",
        cases.iter().map(|c| c.1.len()).sum::<usize>()
    );
    println!("}}");
    if let Some(path) = flag("--check") {
        let want = parse_check(&std::fs::read_to_string(&path)?);
        let mut bad = 0;
        for (k, v) in &want {
            let l2 = L2_PATH.contains(&k.as_str());
            let tag = if l2 { "L2 path" } else { "informational" };
            match got.get(k) {
                Some(g) if g == v => eprintln!("libm {k}: same as {path}"),
                Some(g) => {
                    bad += usize::from(l2);
                    eprintln!("libm {k} ({tag}): DIFFERS ({g} vs {v}): dump both hosts, cmp -l");
                }
                None => {
                    bad += usize::from(l2);
                    eprintln!("libm {k} ({tag}): missing here");
                }
            }
        }
        if bad > 0 {
            eprintln!(
                "{bad} L2-path libm functions differ from {path}: CPU logits are not expected to \
                 equal the x86 goldens bit for bit (docs/mac-bringup.md, step 5)"
            );
            std::process::exit(1);
        }
    }
    Ok(())
}
