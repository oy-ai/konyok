// SPDX-License-Identifier: Apache-2.0

//! Task M4-L18 (H), template T-L: launcher `attn.combine_gate_hadamard` (konyok-m4 §3.2 / §9).
//!
//! Wraps `run_gate_hadamard` (`git show 4c1df10:crates/konyok-attn/src/cube.rs` lines 2509–2633).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same fusion config, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S2 (`konyok-attn/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the scalar parameters of S2's `combine_gate_hadamard_into`, in its signature
//! order: `[n, d, block, splits, g_stride, g_off, want, has_signs, q8]`.
//! Bufs: the tensor parameters of that `_into`, then its outputs:
//! `[part, gate, ranges, signs, gated, out, xq, xd, xs]`.
//!

use konyok_kernel::launch::prelude::*;

/// `attn.combine_gate_hadamard`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.combine_gate_hadamard"
    }
}

impl Launcher for L {
    /// The fusion config and the shape refusals of [`run_gate_hadamard`] that `a` carries, and the
    /// one dispatch of `combine_gate_hadamard_into`: grid `padded_grid(n / block)`, cube dim
    /// `block / 4` (= 256 for the only block, 1024), the bytes of the kernel's nine tensor
    /// bindings. The launch shape needs no device fact, so `caps` is not read; the
    /// device-dependent half of the `fused` check (`use_fused(&device, ..)`) and the refusals on
    /// tensors `a` does not carry (`batch`, `seq_q`, the gate / signs shapes) are branches no
    /// fixture exercises: the launcher is only consulted where the wrapper already launched.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = caps;
        let [n, d, block, splits, g_stride, g_off, want, has_signs, q8] = a else {
            return None;
        };
        use konyok_ops::tensor::{Fusion, fusion_on};
        let fused = fusion_on(Fusion::Combine)
            && fusion_on(Fusion::Gate)
            && fusion_on(Fusion::Hadamard)
            && fusion_on(Fusion::Prologue)
            && !konyok_config::section::<konyok_config::fixed::Fusion>().disable_combine_gate;
        if !fused
            || *block != 1024
            || !n.is_multiple_of(*block)
            || u64::from(*g_off) + u64::from(*d) > u64::from(*g_stride)
        {
            return None;
        }
        let (n, d, block) = (*n as usize, *d as usize, *block as usize);
        let heads = n.checked_div(d)?;
        let gate = 4 * heads * (*g_stride as usize);
        let q8 = *q8 != 0;
        let signs = if *has_signs != 0 { 4 * n } else { gate };
        let view = if q8 { (n / 32) * 40 } else { 4 * n };
        let sizes: Vec<u64> = [
            4 * heads * (*splits as usize) * (d + 2),
            gate,
            signs,
            4 * n,
            4 * n,
            if *want > 0 { 16 } else { 8 },
            view,
            view,
            view,
        ]
        .into_iter()
        .map(|v| v as u64)
        .collect();
        let (gx, gy, gz) = konyok_backend::padded_grid(n / block);
        Some(vec![Disp {
            name: "combine_gate_hadamard_kernel".into(),
            grid: [gx, gy, gz],
            sizes,
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {

        let _ = konyok_core::Error::not_yet("M4-A16");
        let _ = cx;
        let [n, d, block, splits, g_stride, g_off, want, has_signs, q8] = a else {
            return Err(Error::InvalidInput(format!(
                "attn.combine_gate_hadamard: expected 9 args, got {}",
                a.len()
            )));
        };
        let [part, gate, ranges, signs, gated, out, xq, xd, xs] = bufs else {
            return Err(Error::InvalidInput(format!(
                "attn.combine_gate_hadamard: expected 9 bufs, got {}",
                bufs.len()
            )));
        };
        crate::cube::combine_gate_hadamard_into(
            [part, gate, ranges, signs],
            [gated, out, xq, xd, xs],
            [*n, *d, *block, *splits, *g_stride, *g_off, *want].map(|v| v as usize),
            [*has_signs != 0, *q8 != 0],
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
