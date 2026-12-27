// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O, konyok M4-C1): keep-or-kill (konyok-m4 §4.3). One [`KeepOrKill`] entry per row of
//! the matrix (`src/kk/<pair>.rs` of konyok-quant, konyok-attn, konyok-gdn; template T-KK): the skeleton
//! (contender) against one hand kernel (incumbent) on one back end, over the shapes of
//! `fixtures/kk/shapes.json`. The timing bodies and [`verdict`] are M4-C7: an incumbent is kept
//! on a back end iff on some device of it and some shape its median is >= 3 % below the
//! contender's, else killed.
//!

use konyok_core::{Plugin, Result, declare_registry};
use serde::{Deserialize, Serialize};

/// One bench shape: a weight's format and size, and the rows of the call.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KkShape {
    pub fmt: String,
    pub rows: u32,
    pub cols: u32,
    /// Rows of the call (T in {1, 4, 512}).
    pub t: u32,
}

/// The medians of one shape on one device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KkTime {
    pub device: String,
    pub shape: KkShape,
    pub incumbent_ns: f64,
    pub contender_ns: f64,
}

/// The fate of an incumbent on a back end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Keep,
    Kill,
}

/// One keep-or-kill case (`id()` = the pair name, `<incumbent>_vs_<contender>`).
pub trait KeepOrKill: Plugin {
    /// Launcher id of the skeleton (`q.sk_gemv`).
    fn contender(&self) -> &'static str;
    /// The incumbent: a launcher id, or `file::symbol` for a Metal-native kernel of M3.
    fn incumbent(&self) -> &'static str;
    /// Weight formats (konyok-quant ids); empty for attend / gdn / norm cases.
    fn formats(&self) -> &'static [&'static str];
    /// `metal`, `cuda` or `cube`.
    fn backend(&self) -> &'static str;
    /// The bench shapes (each one exists in `fixtures/headers/*.json`).
    fn shapes(&self) -> Vec<KkShape>;
    /// The contender against its f64 reference on `dev` on `shape` scaled to <= 64 rows; the
    /// incumbent launches or answers `Unsupported`.
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()>;
    /// Cold medians of both on `dev` (M4-C7 harness; 3 interleaved rounds).
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime>;
}

declare_registry!(
    /// Every keep-or-kill case.
    pub KkRegistry => dyn KeepOrKill
);

/// The margin an incumbent must win by on some (device, shape) of its back end to be kept: its
/// median at most `1 − KEEP_MARGIN` of the contender's.
pub const KEEP_MARGIN: f64 = 0.03;

/// M4-C7: the verdict of an incumbent on a back end from all its timings there: [`Verdict::Keep`]
/// iff on some device and some shape its median is ≥ [`KEEP_MARGIN`] below the contender's
/// (`incumbent_ns ≤ 0.97 · contender_ns`), else [`Verdict::Kill`]. No timings, or a timing that is
/// not a positive finite number, is an error (a verdict is never taken on missing data).
pub fn verdict(times: &[KkTime]) -> Result<Verdict> {
    if times.is_empty() {
        return Err(konyok_core::Error::InvalidInput(
            "keep-or-kill: no timings".into(),
        ));
    }
    let ok = |x: f64| x.is_finite() && x > 0.0;
    if let Some(t) = times
        .iter()
        .find(|t| !ok(t.incumbent_ns) || !ok(t.contender_ns))
    {
        return Err(konyok_core::Error::InvalidInput(format!(
            "keep-or-kill: bad timing on {} {:?}: incumbent {} ns, contender {} ns",
            t.device, t.shape, t.incumbent_ns, t.contender_ns
        )));
    }
    let keep = times
        .iter()
        .any(|t| t.incumbent_ns <= (1.0 - KEEP_MARGIN) * t.contender_ns);
    Ok(if keep { Verdict::Keep } else { Verdict::Kill })
}

/// What a keep-or-kill row (`src/kk/<pair>.rs`, template T-KK) imports: `use konyok_kernel::kk::prelude::*;`.
pub mod prelude {
    pub use super::{KeepOrKill, KkRegistry, KkShape, KkTime};
    pub use crate::SplitMix;
    pub use burn::tensor::{Int, Tensor, TensorData};
    pub use konyok_backend::Device;
    pub use konyok_core::{Error, ErrorKind, Plugin, Result};
    konyok_backend::with_cube! {
        pub use crate::launch::{LaunchCx, LaunchRegistry};
        pub use konyok_backend::burn_cubecl::CubeBackend;
        pub use konyok_backend::burn_cubecl::tensor::CubeTensor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(inc: f64, con: f64) -> KkTime {
        KkTime {
            device: "d".into(),
            shape: KkShape {
                fmt: "q8_0".into(),
                rows: 1,
                cols: 32,
                t: 1,
            },
            incumbent_ns: inc,
            contender_ns: con,
        }
    }

    #[test]
    fn verdict_keeps_a_three_percent_win_anywhere() {
        assert_eq!(
            verdict(&[t(100.0, 100.0), t(97.0, 100.0)]).unwrap(),
            Verdict::Keep
        );
        assert_eq!(
            verdict(&[t(98.0, 100.0), t(120.0, 100.0)]).unwrap(),
            Verdict::Kill
        );
        assert!(verdict(&[]).is_err());
        assert!(verdict(&[t(f64::NAN, 1.0)]).is_err());
        assert!(verdict(&[t(1.0, 0.0)]).is_err());
    }
}
