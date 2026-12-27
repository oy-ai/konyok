// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The CubeCL IR of this module's kernels as a GPU launches them (a unit per logical thread),
//! pinned in `fixtures/ir-pins/konyok-ops.txt` ([`konyok_kernel::pin`]; `KONYOK_IR_BLESS=1`
//! rewrites it). A key names the launch, not the kernel's arguments, so a new argument that leaves
//! the generated code alone keeps the pin.
//!

use super::kernel;
use konyok_core::Result;
use konyok_kernel::pin::{self, Pins};

/// Adds `$op/$key`: the kernel struct with one token per runtime argument between the brackets,
/// then its comptime arguments in order.
macro_rules! launch {
    ($pins:expr, $op:expr, $key:expr, $kernel:ty [$($arg:tt)*] $(, $value:expr)*) => {
        $pins.add($op, "f32", &$key, || {
            let (settings, device, target) = pin::cx(true);
            pin::ir(&<$kernel>::new(
                settings,
                device,
                target,
                $({ let _ = stringify!($arg); pin::Arg::arg() },)*
                $($value),*
            ))
        })
    };
}

/// Every count of logical threads a GPU can select: `rms_norm_threads`, `gated_threads` and the
/// key width of `gdn_qkv` round to a power of two in 32..=256, and a GPU has a unit for each.
/// `plane=32` is a device with one plane width (CUDA), `plane=0` any other.
fn rows(pins: &mut Pins) {
    for threads in [32, 64, 128, 256] {
        let key = format!("threads={threads}");
        launch!(pins, "rms_norm", key, kernel::rms_norm_kernel::RmsNormKernel [t t t s s s s], threads, threads);
        launch!(pins, "rms_norm_gated", key, kernel::rms_norm_gated_kernel::RmsNormGatedKernel [t t t t s s s s], threads, threads);
        launch!(pins, "gdn_qkv", key, kernel::gdn_qkv_kernel::GdnQkvKernel [t t t t s s s s], 128, threads, threads);
        let wide = format!("{key},width={threads}");
        launch!(pins, "gdn_qkv", wide, kernel::gdn_qkv_kernel::GdnQkvKernel [t t t t s s s s], threads, threads, threads);
        for plane in [0, 32] {
            for flag in [false, true] {
                let key = format!("threads={threads},plane={plane},flag={flag}");
                launch!(pins, "ngpt_residual", key, kernel::ngpt_residual_kernel::NgptResidualKernel [t t t t t s s s s], flag, threads, threads, plane);
                launch!(pins, "glu_norm", key, kernel::glu_norm_kernel::GluNormKernel [t t t t t t s s s s], u32::from(flag), flag, threads, threads, plane);
                let mixed = format!("threads={threads},plane={plane},sigmoid={flag},scaled={}", !flag);
                launch!(pins, "glu_norm", mixed, kernel::glu_norm_kernel::GluNormKernel [t t t t t t s s s s], u32::from(flag), !flag, threads, threads, plane);
            }
        }
    }
    for units in [64, 256] {
        let key = format!("units={units}");
        launch!(pins, "argmax_part", key, kernel::argmax_part_kernel::ArgmaxPartKernel [t t t s s s], units);
        launch!(pins, "argmax_final", key, kernel::argmax_final_kernel::ArgmaxFinalKernel [t t t s], units);
    }
}

/// Every block the fused Hadamard takes (a power of two up to 8192), with the units it launches.
fn transforms(pins: &mut Pins) {
    for block in (0..=13).map(|power| 1usize << power) {
        let threads = (block / 2).clamp(1, 256);
        let key = format!("block={block},threads={threads}");
        launch!(pins, "fwht", key, kernel::fwht_kernel::FwhtKernel [t t s s], block, threads);
        for inverse in [false, true] {
            let key = format!("{key},inverse={inverse}");
            launch!(pins, "hadamard", key, kernel::hadamard_kernel::HadamardKernel [t t t s s s s s s s], block, threads, inverse);
        }
    }
}

/// The kernels that end in a transform of one block, for every output form and every value of
/// `KONYOK_NORM_PF`.
fn producers(pins: &mut Pins) {
    let threads = super::PRO_THREADS;
    let block = crate::tensor::PROLOGUE_BLOCK;
    let mut loads = vec![(0, false, true), (0, true, false), (0, false, false)];
    loads.extend((1..=8).map(|steps| (steps, false, false)));
    for (half, codes) in [(false, false), (true, false), (false, true)] {
        let key = format!("half={half},q8={codes}");
        launch!(pins, "swiglu_hadamard", key, kernel::swiglu_hadamard_kernel::SwigluHadamardKernel [t t t t t t s s s s t t t], half, block, codes, threads);
        launch!(pins, "gate_hadamard", key, kernel::gate_hadamard_kernel::GateHadamardKernel [t t t t t t s s s s s s s t t t], half, block, codes, threads);
        for summed in [false, true] {
            for &(steps, early, columns) in &loads {
                let key = format!("{key},has_b={summed},steps={steps},cols_pre={early},cols_ab={columns}");
                launch!(pins, "norm_hadamard", key, kernel::norm_hadamard_kernel::NormHadamardKernel [t t t t t t t t s s s s s s s t t t], summed, half, half, block, threads, steps, early, columns, codes, threads);
                if half {
                    let key = format!("{key},skip_normed=false");
                    launch!(pins, "norm_hadamard", key, kernel::norm_hadamard_kernel::NormHadamardKernel [t t t t t t t t s s s s s s s t t t], summed, half, false, block, threads, steps, early, columns, codes, threads);
                }
            }
        }
    }
    for half in [false, true] {
        for width in [32, 64, 128, 256, 512, 1024] {
            let key = match width {
                128 => format!("half={half}"),
                _ => format!("half={half},width={width}"),
            };
            launch!(pins, "norm_gated_hadamard", key, kernel::norm_gated_hadamard_kernel::NormGatedHadamardKernel [t t t t t t t s s s s s s s s], width, half, block, threads, threads);
        }
    }
}

#[test]
fn ir_pins() -> Result<()> {
    let mut pins = Pins::default();
    rows(&mut pins);
    transforms(&mut pins);
    producers(&mut pins);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ir-pins/konyok-ops.txt");
    pins.check(&path)?;
    Ok(())
}
