// SPDX-License-Identifier: Apache-2.0

//! `--prefill-gemm` / the serve config's `[metal] prefill_gemm`: the activation precision of the
//! Metal prefill GEMM on the matrix units (`konyok_quant::cube::tensor_ops`), process-wide.
//!
//! - `int8` (default since 2026-12-02, perf-all: "everything that wins"): activations int8 per
//!   token (absmax / 127) on the int8 matrix units; bonsai-27B pp512 ~1560-1730 t/s on the M5
//!   Ultra. Lossy: next-token KL ~1.2e-4 vs f32 (research/quake-tricks/bit-hacks).
//! - `half`: activations scaled per token by a power of two and rounded to half, one matmul per
//!   tile. The precision class of llama.cpp's Metal `kernel_mul_mm`, without its overflow above
//!   65504; pp512 ~1400 t/s before the scale was added.
//! - `hilo`: f32-accurate (activations as hi + lo halves, two matmuls, f32 accumulation): the
//!   11-09 bring-up numerics with no drift; pp512 ~916 t/s.
//! - `half-big` (half only for weights with a side >= 16384) and `off` (the simdgroup f32 GEMM):
//!   experiments.
//!
//! The serve config's `[metal] precision = "fast" | "half" | "exact"` names the same choice by
//! intent: `fast` = `int8`, `half` = `half`, `exact` = `hilo`, and sets `numerics` with it.
//!
//! All of them set the engine key `quant.gemm.tops`, in the order of every engine key: the config
//! file, then `KONYOK_QGEMM_TOPS=<same values>`, then the flag, which wins. Only the F32 numerics
//! profile on a Metal runtime that takes hand-written MSL, with 2-bit (Q2_0 / PQ2_0) weights, uses
//! this GEMM; everything else ignores the setting, with one exception: a model on the Metal plan
//! executor (Qwen4, DeepSeek V4.1, Hy4) computes prompts in half precision whatever is set, so it
//! refuses to load with `hilo`, `half-big` or `off`.

use konyok_core::{Error, Result};

/// The values `--prefill-gemm` accepts.
pub const VALUES: &[&str] = &["int8", "half", "hilo", "half-big", "off", "fast", "exact"];

/// Validates `v` (one of [`VALUES`]).
pub fn parse(v: &str) -> Result<&str> {
    if VALUES.contains(&v.trim()) {
        Ok(v.trim())
    } else {
        Err(Error::InvalidInput(format!(
            "prefill GEMM mode {v:?}: expected one of {}",
            VALUES.join(", ")
        )))
    }
}

konyok_backend::with_cube! {
    /// Fixes the process-wide prefill GEMM mode (before the first prefill).
    pub fn select(v: &str) -> Result<()> {
        use konyok_quant::cube::tensor_ops::{TopsSelect, select};
        let sel = TopsSelect::parse(parse(v)?)
            .ok_or_else(|| Error::Internal(format!("prefill GEMM mode {v:?}")))?;
        select(sel)?;
        tracing::info!(mode = sel.name(), "prefill GEMM activations");
        Ok(())
    }

    /// The mode in effect (reported by `bench` / `dump`).
    pub fn current() -> &'static str {
        konyok_quant::cube::tensor_ops::selected().name()
    }
}

konyok_backend::without_cube! {
    /// No CubeCL runtime in this build: the value is checked and has no effect.
    pub fn select(v: &str) -> Result<()> {
        parse(v).map(|_| ())
    }

    /// No CubeCL runtime in this build.
    pub fn current() -> &'static str {
        "n/a"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_parse() {
        for v in VALUES {
            assert_eq!(parse(v).unwrap(), *v);
        }
        assert!(parse("f16").is_err());
    }
}
