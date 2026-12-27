// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]

//! `konyok-kernel`: the runtime half of [`konyok_kernel`] (the attribute, `konyok-kernel-macros`).
//!
//! A kernel family implements `Problem` once (seeded inputs for a case, the production launch,
//! one launch per knob configuration, baseline implementations such as the hand-written MSL
//! kernel, the buffers the ggml reference reads) and a reference function `fn(&P) -> Reference`
//! (the exact f64 result and `Σ|terms|` per output). `#[konyok_kernel(...)]` over the `#[cube]`
//! kernel then generates the tests (`check`), the registry entry (`Kernel`, collected with
//! `inventory`, read by `konyok_bench::kernels::run`) and the knob table (`<KERNEL>_KNOBS`, which the
//! autotuner's candidate list is built from: [`product`]).
//!
//! Tolerances ([`Tol`]) are relative to `Σ|terms|` of each output (the natural scale of a dot
//! product's rounding error): `rel(x)` = `x·Σ|w·x|`, `order(c)` = `c·k·2⁻²⁴·Σ|w·x|` (the f32
//! summation bound for `k` terms). Baselines are checked against the reference with the same
//! bound and the kernel against each baseline within twice it.
//!
//! `tune`: the cold autotuner (`tune::ColdTuner`), winners cached per (device, kernel, shape)
//! in the process and, with `KONYOK_TUNE_CACHE`, on disk.
//!
//! Devices: `devices` opens `cpu`, `metal:0`, `vulkan:0` and `cuda:0` where the build has the
//! runtime (`KONYOK_KERNEL_DEVICES=metal:0,...` narrows the list); a problem that cannot run on a
//! device returns [`konyok_core::Error::Unsupported`] from `Problem::new` and the device is skipped.

pub use inventory;
pub use konyok_core::{Error, Result};
pub use konyok_kernel_macros::konyok_kernel;

/// One comptime parameter of a kernel and the values it is tuned / swept over.
#[derive(Debug, Clone, Copy)]
pub struct Knob {
    /// The parameter's name (`nr`, `lpb`, ...).
    pub name: &'static str,
    /// The comptime values it is swept / tuned over.
    pub values: &'static [usize],
}

/// One knob configuration: a value per knob (in declaration order) and its label
/// (`nr2_lpb2_pr1_ks4`), or a problem's own encoding (`Problem::configs`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Config {
    /// The configuration's label: the knob values joined with `_`.
    pub label: String,
    /// One value per knob, in declaration order.
    pub values: Vec<usize>,
}

impl Config {
    /// The value of knob `name` of `knobs`.
    pub fn get(&self, knobs: &[Knob], name: &str) -> Option<usize> {
        let i = knobs.iter().position(|k| k.name == name)?;
        self.values.get(i).copied()
    }
}

/// Every combination of the knobs' values (the first knob varies slowest); none for no knobs.
pub fn product(knobs: &[Knob]) -> Vec<Config> {
    if knobs.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<Vec<usize>> = vec![Vec::new()];
    for k in knobs {
        out = out
            .into_iter()
            .flat_map(|p| {
                k.values.iter().map(move |&v| {
                    let mut q = p.clone();
                    q.push(v);
                    q
                })
            })
            .collect();
    }
    out.into_iter()
        .map(|values| Config {
            label: knobs
                .iter()
                .zip(&values)
                .map(|(k, v)| format!("{}{v}", k.name))
                .collect::<Vec<_>>()
                .join("_"),
            values,
        })
        .collect()
}

/// The error bound of an output, relative to its `Σ|terms|`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tol {
    /// `x · Σ|terms|`.
    Rel(f64),
    /// `c · k · 2⁻²⁴ · Σ|terms|`, `k` the reduction length (the case's `cols`).
    Order(f64),
}

impl Tol {
    /// The bound for a reduction over `k` terms.
    pub fn bound(self, k: usize) -> f64 {
        match self {
            Tol::Rel(x) => x,
            Tol::Order(c) => c * k as f64 * 2f64.powi(-24),
        }
    }
}

/// A bench case of a registered kernel: `label` (`model.site`), the shape.
#[derive(Debug, Clone, Copy)]
pub struct BenchShape {
    /// The bench-table label (`model.site`).
    pub label: &'static str,
    /// Output rows of the weight matrix.
    pub rows: usize,
    /// The reduction length.
    pub cols: usize,
    /// Tokens per call (1 = single-token decode).
    pub tokens: usize,
}

impl BenchShape {
    /// The bench-table case name: `label rows×cols` (`… tN` for N > 1 tokens), as the
    /// hand-written benches named them (bench-gate keys stay the same).
    pub fn case(&self) -> String {
        if self.tokens > 1 {
            format!(
                "{} {}x{} t{}",
                self.label, self.rows, self.cols, self.tokens
            )
        } else {
            format!("{} {}x{}", self.label, self.rows, self.cols)
        }
    }
}

/// What a problem is built for.
#[derive(Debug, Clone, Copy)]
pub struct Case {
    /// The format (`q8_0`, `q6_K`, `q4_K`, …: ggml's type names).
    pub fmt: &'static str,
    /// Output rows of the weight matrix.
    pub rows: usize,
    /// The reduction length.
    pub cols: usize,
    /// Tokens per call (1 = single-token decode).
    pub tokens: usize,
    /// Benches: MiB of weight copies to cycle over so the system cache cannot hold them (decode
    /// streams every weight once per token); tests: 0 (one copy).
    pub cold_mb: usize,
}

/// Copies of `bytes` for `cold_mb` MiB (at least one, at most `cap`).
pub fn copies(bytes: usize, cold_mb: usize, cap: usize) -> usize {
    ((cold_mb << 20).div_ceil(bytes.max(1))).clamp(1, cap.max(1))
}

/// The exact result of a case: per output, the f64 value and `Σ|terms|` (the error scale).
#[derive(Debug, Clone, Default)]
pub struct Reference {
    /// The exact f64 value of each output.
    pub exact: Vec<f64>,
    /// `Σ|terms|` of each output (the error scale).
    pub mag: Vec<f64>,
}

/// The work of one call, for throughput columns.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Work {
    /// Bytes the kernel must read: GB/s.
    pub bytes: f64,
    /// Floating-point operations: TFLOPS (when > 0).
    pub flops: f64,
}

/// A small deterministic generator (an LCG; inputs, not statistics).
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

impl Rng {
    /// A generator seeded from a string (a test's kernel, format and shape).
    pub fn from_label(s: &str) -> Rng {
        Rng(s.bytes().fold(0x9e37_79b9_7f4a_7c15u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        }))
    }
    /// The next u64 of the sequence.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    /// Uniform on a 1e-4 grid of [-1, 1].
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() % 20001) as f32 / 10000.0 - 1.0
    }
    /// `n` values of [`Rng::unit`].
    pub fn activations(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
    /// `n` random bytes.
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next_u64() as u8).collect()
    }
}

/// `SplitMix64`: the seeded input generator of the keep-or-kill rows (`src/kk/<pair>.rs`).
#[derive(Debug, Clone)]
pub struct SplitMix(pub u64);

impl SplitMix {
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
        const M1: u64 = 0xBF58_476D_1CE4_E5B9;
        const M2: u64 = 0x94D0_49BB_1331_11EB;
        self.0 = self.0.wrapping_add(GAMMA);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(M1);
        let z = (z ^ (z >> 27)).wrapping_mul(M2);
        z ^ (z >> 31)
    }
    /// A value in [0, 1): the top 24 bits of [`SplitMix::next`].
    pub fn pos(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// A value in [-1, 1): [`SplitMix::pos`] scaled.
    pub fn unit(&mut self) -> f32 {
        self.pos() * 2.0 - 1.0
    }
}

pub mod kk;
pub mod knobs;
konyok_backend::with_cube! {
    mod cube;
    pub use cube::*;
    /// Device launchers (konyok M4-C1).
    pub mod launch;
    /// IR pins of `#[cube]` kernel instances.
    pub mod pin;
    pub mod tune;
}
