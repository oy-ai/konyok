// SPDX-License-Identifier: Apache-2.0

//! Task M4-L05 (H), template T-L: launcher `ops.swiglu_hadamard` (konyok-m4 §3.2 / §9).
//!
//! Wraps `swiglu_hadamard_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 2219–2254).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [flags[0], flags[1], rows, n, block].
//! Bufs: [g, u, signs, out0, out1].
//!

use konyok_kernel::launch::prelude::*;

/// Units per cube of the producer (the wrapper's `PRO_THREADS` = `crate::tensor::PROLOGUE_BLOCK
/// / 4` = 256): the FWHT block is `4 · PRO_THREADS`.
const PRO_THREADS: usize = crate::tensor::PROLOGUE_BLOCK / 4;

/// `ops.swiglu_hadamard`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.swiglu_hadamard"
    }
}

impl Launcher for L {
    /// The wrapper's launch shape, without a device: one `swiglu_hadamard_kernel` dispatch on the
    /// padded grid of `rows · (n / block)` cubes (`konyok_backend::cube_count`), 256 units a cube (the
    /// cube dim is the kernel's, not a dispatch field). `sizes` are the bytes of the kernel's nine
    /// tensor bindings in signature order (`g, u, signs, mid, out, out_h, xq, xd, xs`; the four
    /// scalar arguments are not bindings, `half` / `block` / `q8` are comptime). The Q8_1 branch is
    /// the wrapper's (`q8::regs_layout` + `q8::wanted` + `!half`): the codes of `rows · n` values
    /// in `[rows·n / 32]` scratch blocks of 10 i32 words (`q8::scratch` / `q8::views`: the whole
    /// buffer is `xq`, the scale and sum views `xd` and `xs`), when the Q8 GEMV is on —
    /// `DevCaps::runtime` stands in for the `client.name()` of `q8::producer_on`. A shape the
    /// kernel cannot index (`block == 0`, `n % block != 0`; the wrapper's caller validates those)
    /// answers `None`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [_, f1, rows, n, block] = <&[u32; 5]>::try_from(a).ok()?;
        let (half, rows, n, block) = (*f1 != 0, *rows as usize, *n as usize, *block as usize);
        if block == 0 || !n.is_multiple_of(block) {
            return None;
        }
        let kn = crate::knobs::kernels::get();
        let q8 = !half
            && crate::q8::regs_layout(block, PRO_THREADS)
            && kn.q8_fuse
            && kn.gemv_q8.unwrap_or(caps.runtime == "cuda")
            && (rows * n) > 0
            && (rows * n).is_multiple_of(32);
        let nb = rows * n / 32;
        let f32s = |v: usize| v as u64 * 4;
        let (gx, gy, gz) = konyok_backend::padded_grid(rows * (n / block));
        Some(vec![Disp {
            name: "swiglu_hadamard_kernel".to_string(),
            grid: [gx, gy, gz],
            sizes: vec![
                f32s(rows * n),
                f32s(rows * n),
                f32s(n),
                f32s(rows * n),
                if half { 4 } else { f32s(rows * n) },
                if half { f32s(rows * n) / 2 } else { 2 },
                if q8 { f32s(10 * nb) } else { 4 },
                if q8 { f32s(nb) } else { 4 },
                if q8 { f32s(nb) } else { 4 },
            ],
            info: Vec::new(),
        }])
    }

    /// Unpacks `a` and `bufs` and calls [`crate::cube::swiglu_hadamard_into`], the wrapper's
    /// launch: nothing is allocated, `mid` and `out` are the trailing `bufs`, written in place.
    /// `q8` stays `None`: the header fixes `bufs` = [g, u, signs, out0, out1] (no code buffers;
    /// the plan's `Form::Q8` replaces the wrapper's scratch, konyok-m4 X05), so this launcher
    /// never writes the codes.
    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if self.describe(a, cx.caps).is_none() {
            return Err(Error::Unsupported(format!(
                "ops.swiglu_hadamard: args {a:?} on {}",
                cx.caps.runtime
            )));
        }
        let [f0, f1, rows, n, block] = <&[u32; 5]>::try_from(a).map_err(|_| {
            Error::Format(format!(
                "ops.swiglu_hadamard: args {a:?}: want [flags[0], flags[1], rows, n, block]"
            ))
        })?;
        let [g, u, signs, mid, out] = <&[CubeTensor; 5]>::try_from(bufs).map_err(|_| {
            Error::Format(format!(
                "ops.swiglu_hadamard: {} bufs: want [g, u, signs, out0, out1]",
                bufs.len()
            ))
        })?;
        crate::cube::swiglu_hadamard_into(
            [g, u, signs],
            [mid, out],
            None,
            [*rows as usize, *n as usize, *block as usize],
            [*f0 != 0, *f1 != 0],
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
