// SPDX-License-Identifier: Apache-2.0

//! Task M4-L22 (H), template T-L: launcher `gdn.conv_qkv` (konyok-m4 §3.2 / §9).
//!
//! Wraps `conv_qkv_cube` (`git show 4c1df10:crates/konyok-gdn/src/cube_kernels/imp.rs` lines 1628–1668).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S4 (`konyok-gdn/src/cube_kernels/imp.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [t, channels, taps, nk, nv, d, eps bits] (the `gdn.conv_qkv` scope of
//! `conv_qkv_into`, as the fixtures record it; window rows = taps − 1).
//! Bufs: [x [t, channels], window [taps − 1, channels], weight [channels, taps], q [t·nk·d],
//! k [t·nk·d], v [t·nv·d], new_window [taps − 1, channels]].
//!

use konyok_kernel::launch::prelude::*;

/// `gdn.conv_qkv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "gdn.conv_qkv"
    }
}

/// The info words of one `#[cube]` launch as the wgpu tap records them (`ltrace::wgpu_dispatch`:
/// the `u64` words of `resources.info.data`, each saturated to `u32::MAX`), for 32-bit addressing
/// (cubecl-core 0.11 `codegen/{info,scalars,metadata}.rs`; worked example: `dev/short_conv.rs`
/// of L66). A stream of `u32` values packed two per `u64` word (little endian, each section
/// padded to a whole word): the tensors' `TensorMeta { len, rank }`, the `f32` scalars, the `u32`
/// scalars (declaration order within a type), then every buffer's length, every tensor's shape
/// offset and stride offset, then all shapes and all strides (contiguous, row-major).
fn cube_info(tensors: &[&[u64]], f32s: &[u32], u32s: &[u64]) -> Vec<u32> {
    fn words(vals: &[u64], out: &mut Vec<u32>) {
        for pair in vals.chunks(2) {
            let w = pair[0] | (pair.get(1).copied().unwrap_or(0) << 32);
            out.push(u32::try_from(w).unwrap_or(u32::MAX));
        }
    }
    let numel = |s: &[u64]| s.iter().product::<u64>();
    let mut out = Vec::new();
    let metas: Vec<u64> = tensors
        .iter()
        .flat_map(|s| [numel(s), s.len() as u64])
        .collect();
    words(&metas, &mut out);
    words(
        &f32s.iter().map(|&f| u64::from(f)).collect::<Vec<_>>(),
        &mut out,
    );
    words(u32s, &mut out);
    let mut stat: Vec<u64> = tensors.iter().map(|s| numel(s)).collect();
    let mut offs = Vec::new();
    let mut off = 0_u64;
    for s in tensors {
        offs.push(off);
        off += s.len() as u64;
    }
    stat.extend(offs.iter().copied());
    stat.extend(offs.iter().map(|o| off + o));
    words(&stat, &mut out);
    let mut dynm: Vec<u64> = tensors.iter().flat_map(|s| s.iter().copied()).collect();
    for s in tensors {
        let mut st = vec![1_u64; s.len()];
        for i in (0..s.len().saturating_sub(1)).rev() {
            st[i] = st[i + 1] * s[i + 1];
        }
        dynm.extend(st);
    }
    words(&dynm, &mut out);
    out
}

impl Launcher for L {
    /// The knob and the shape checks of the wrapper's caller (`forward_qkv`) that need no device,
    /// then `conv_qkv_into`'s one `conv_qkv_kernel` dispatch: grid = `padded_grid(t · (2·nk + nv))`,
    /// the seven f32 bindings `[x [t, ch], window [taps − 1, ch], weight [ch, taps], q [t·nk·d],
    /// k [t·nk·d], v [t·nv·d], new_window [taps − 1, ch]]`, and on wgpu the info words
    /// ([`cube_info`]; f32 scalar `eps`, u32 scalars `t, taps, nk, nv`; the cube dim
    /// `d.next_power_of_two().clamp(32, 256)` is not recorded).
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [t, ch, taps, nk, nv, d, eps] = *a else {
            return None;
        };
        let [t, ch, taps, nk, nv, d] = [t, ch, taps, nk, nv, d].map(u64::from);
        if !crate::knobs::kernels::get().conv_qkv {
            return None;
        }
        let rows = taps.checked_sub(1)?;
        if d == 0 || d > 256 || taps == 0 || ch != (2 * nk + nv) * d || t < rows {
            return None;
        }
        let cubes = t * (2 * nk + nv);
        if cubes > u64::from(u32::MAX) || t * ch > u64::from(u32::MAX) {
            return None;
        }
        let (x, y, z) = konyok_backend::padded_grid(cubes as usize);
        let shapes: [&[u64]; 7] = [
            &[t, ch],
            &[rows, ch],
            &[ch, taps],
            &[t * nk * d],
            &[t * nk * d],
            &[t * nv * d],
            &[rows, ch],
        ];
        let info = if caps.runtime.starts_with("wgpu") {
            cube_info(&shapes, &[eps], &[t, taps, nk, nv])
        } else {
            Vec::new()
        };
        Some(vec![Disp {
            name: "konyok_gdn::cube_kernels::imp::conv_qkv_kernel::ConvQkvKernel".to_string(),
            grid: [x, y, z],
            sizes: shapes
                .iter()
                .map(|s| s.iter().product::<u64>() * 4)
                .collect(),
            info,
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let (Ok([t, ch, taps, nk, nv, d, eps]), [x, window, weight, q, k, v, new_window]) =
            (<[u32; 7]>::try_from(a), bufs)
        else {
            return Err(Error::InvalidInput(format!(
                "gdn.conv_qkv: expected 7 args [t, channels, taps, nk, nv, d, eps bits] and 7 bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        };
        let want = |v: &[u32]| v.iter().map(|&n| n as usize).collect::<Vec<_>>();
        let rows = taps.saturating_sub(1);
        let io = [
            (x, want(&[t, ch])),
            (window, want(&[rows, ch])),
            (weight, want(&[ch, taps])),
            (q, want(&[t * nk * d])),
            (k, want(&[t * nk * d])),
            (v, want(&[t * nv * d])),
            (new_window, want(&[rows, ch])),
        ];
        for (i, (buf, shape)) in io.iter().enumerate() {
            let have: Vec<usize> = buf.meta.shape().iter().copied().collect();
            if have != *shape {
                return Err(Error::InvalidInput(format!(
                    "gdn.conv_qkv: buf {i} has shape {have:?}, args {a:?} need {shape:?}"
                )));
            }
        }
        crate::cube_kernels::conv_qkv_into(
            x,
            window,
            weight,
            [q, k, v, new_window],
            [nk as usize, nv as usize, d as usize],
            f32::from_bits(eps),
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
