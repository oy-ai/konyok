// SPDX-License-Identifier: Apache-2.0

//! Task M4-L66 (H), template T-L: launcher `gdn.short_conv` (konyok-m4 §3.2 / §9).
//!
//! Wraps `short_conv_cube` (`git show 4c1df10:crates/konyok-gdn/src/cube_kernels/imp.rs` lines 1669–1711).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S4 (`konyok-gdn/src/cube_kernels/imp.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [b, t, channels, taps] (the `gdn.short_conv` scope of `short_conv_into`, as the
//! fixtures record it; window rows = taps − 1).
//! Bufs: [x, window, weight, out0, out1].
//! Expected on Vulkan (instantiated from M4-J0's fixtures).
//!

use konyok_backend::DeviceKind;
use konyok_kernel::launch::prelude::*;

/// `gdn.short_conv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "gdn.short_conv"
    }
}

/// CubeCL's largest static cube count per dimension that every runtime takes unsplit; above it
/// `calculate_cube_count_elemwise` spreads the cubes over y / z by the device's `max_cube_count`,
/// which [`DevCaps`] does not carry, so `describe` refuses (no fixture reaches it).
const MAX_CUBES_X: u64 = 65_535;

/// `CubeDim::new(client, n)` (cubecl-runtime 0.11 `server/base.rs`) over [`DevCaps`] on a GPU
/// (`num_cpu_cores = None`): planes of `plane_size_max` lanes, a power-of-two plane count
/// `min(8, 2^⌊log2 max(1, n / plane)⌋)`, capped by `max_units / plane`, at least 1.
fn cube_units(n: u64, caps: &DevCaps) -> Option<u64> {
    let plane = u64::from(caps.plane[1]);
    if plane == 0 {
        return None;
    }
    let count = 1_u64 << (n / plane).max(1).ilog2().min(3);
    let limit = u64::from(caps.max_units) / plane;
    Some(plane * count.min(limit).max(1))
}

/// The info words of one `#[cube]` launch as the wgpu tap records them (`ltrace::wgpu_dispatch`:
/// the `u64` words of `resources.info.data`, each saturated to `u32::MAX`), for 32-bit addressing
/// (cubecl-core 0.11 `codegen/{info,scalars,metadata}.rs`, the default `AddressType::U32`). The
/// buffer is a stream of `u32` values packed two per `u64` word (little endian, each section
/// padded to a whole word), in this order:
/// 1. the scalars, grouped by type; the `usize` (= u32 here) group first: each tensor argument's
///    `TensorMeta { len, rank }` (registered with the tensor), then the kernel's own `u32`
///    scalars in declaration order — one group, as `usize` lowers to `u32`;
/// 2. the static metadata: every buffer's length (elements), every tensor's shape offset, every
///    tensor's stride offset (offsets into section 3, strides after all shapes);
/// 3. the dynamic metadata: all shapes, then all strides (contiguous, row-major).
///
/// `tensors` = the shapes of the tensor bindings in binding order; `scalars` = the `u32` scalars.
fn cube_info(tensors: &[&[u64]], scalars: &[u64]) -> Vec<u32> {
    fn words(vals: &[u64], out: &mut Vec<u32>) {
        for pair in vals.chunks(2) {
            let lo = pair[0];
            let hi = pair.get(1).copied().unwrap_or(0);
            let w = lo | (hi << 32);
            out.push(u32::try_from(w).unwrap_or(u32::MAX));
        }
    }
    let numel = |s: &[u64]| s.iter().product::<u64>();
    let mut scal = Vec::new();
    for s in tensors {
        scal.extend([numel(s), s.len() as u64]);
    }
    scal.extend_from_slice(scalars);
    let mut stat: Vec<u64> = tensors.iter().map(|s| numel(s)).collect();
    let mut offs = Vec::new();
    let mut off = 0_u64;
    for s in tensors {
        offs.push(off);
        off += s.len() as u64;
    }
    stat.extend(offs.iter().copied());
    stat.extend(offs.iter().map(|o| off + o));
    let mut dynm: Vec<u64> = tensors.iter().flat_map(|s| s.iter().copied()).collect();
    for s in tensors {
        let mut st = vec![1_u64; s.len()];
        for i in (0..s.len().saturating_sub(1)).rev() {
            st[i] = st[i + 1] * s[i + 1];
        }
        dynm.extend(st);
    }
    let mut out = Vec::new();
    words(&scal, &mut out);
    words(&stat, &mut out);
    words(&dynm, &mut out);
    out
}

impl Launcher for L {
    /// `short_conv_into`'s checks (no launch when there is no unit or no tap), then its one
    /// `short_conv_kernel` dispatch over `n = max(b·t·ch, b·(taps − 1)·ch)` units: cube dim
    /// [`cube_units`], grid `⌈n / units⌉` cubes on x, the five f32 bindings `[x [b, t, ch],
    /// window [b, taps − 1, ch], weight [ch, taps], out [b, t, ch], new_window [b, taps − 1, ch]]`,
    /// and on wgpu the info words ([`cube_info`]; scalars `t, ch, taps, win_units`). Refused: the
    /// CubeCL CPU runtime (its cube dim follows the host's core count, not in [`DevCaps`]) and
    /// cube counts CubeCL would spread over y / z.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [b, t, ch, taps] = <[u32; 4]>::try_from(a).ok()?;
        let (b, t, ch, taps) = (u64::from(b), u64::from(t), u64::from(ch), u64::from(taps));
        let w = taps.saturating_sub(1);
        let win_units = b * w * ch;
        let n = (b * t * ch).max(win_units);
        if n == 0 || taps == 0 {
            return None;
        }
        if matches!(caps.kind, DeviceKind::Cpu) {
            return None;
        }
        let units = cube_units(n, caps)?;
        let cubes = n.div_ceil(units);
        if cubes > MAX_CUBES_X || n > u64::from(u32::MAX) {
            return None;
        }
        let shapes: [&[u64]; 5] = [
            &[b, t, ch],
            &[b, w, ch],
            &[ch, taps],
            &[b, t, ch],
            &[b, w, ch],
        ];
        let info = if caps.runtime.starts_with("wgpu") {
            cube_info(&shapes, &[t, ch, taps, win_units])
        } else {
            Vec::new()
        };
        Some(vec![Disp {
            name: "konyok_gdn::cube_kernels::imp::short_conv_kernel::ShortConvKernel".to_string(),
            grid: [cubes as u32, 1, 1],
            sizes: shapes
                .iter()
                .map(|s| s.iter().product::<u64>() * 4)
                .collect(),
            info,
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let (Ok([b, t, ch, taps]), [x, window, weight, out, new_window]) =
            (<[u32; 4]>::try_from(a), bufs)
        else {
            return Err(Error::InvalidInput(format!(
                "gdn.short_conv: expected 4 args [b, t, channels, taps] and 5 bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        };
        let want = |v: &[u32]| v.iter().map(|&d| d as usize).collect::<Vec<_>>();
        let w = taps.saturating_sub(1);
        let io = [
            (x, want(&[b, t, ch])),
            (window, want(&[b, w, ch])),
            (weight, want(&[ch, taps])),
            (out, want(&[b, t, ch])),
            (new_window, want(&[b, w, ch])),
        ];
        for (k, (buf, shape)) in io.iter().enumerate() {
            let have: Vec<usize> = buf.meta.shape().iter().copied().collect();
            if have != *shape {
                return Err(Error::InvalidInput(format!(
                    "gdn.short_conv: buf {k} has shape {have:?}, args {a:?} need {shape:?}"
                )));
            }
        }
        crate::cube_kernels::short_conv_into(x, window, weight, [out, new_window]);
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
