// SPDX-License-Identifier: Apache-2.0

//! Task M4-L64 (H), template T-L: launcher `gdn.chunk` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gdn_cube_chunked` (`git show 4c1df10:crates/konyok-gdn/src/cube_kernels/imp.rs` lines 1440–1593).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S4 (`konyok-gdn/src/cube_kernels/imp.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [b, t, hk, hv, d, raw] (the `chunk_into` scope order the M4-J0 fixtures record,
//! `fixtures/launch/bonsai-metal-gdn-chunk`).
//! Bufs: [q, k, v, g, beta, dt_bias, a, state, out, state_out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures).
//!

use konyok_backend::DeviceKind;
use konyok_backend::burn_cubecl::kernel::into_contiguous;
use konyok_kernel::launch::prelude::*;

use crate::CHUNK;
use crate::cube_kernels::{chunk_into, chunks_per_group, rows_per_cube};

/// `gdn.chunk`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "gdn.chunk"
    }
}

/// Args: `[b, t, hk, hv, d, raw]`.
const ARGS: usize = 6;
/// Bufs: `[q, k, v, g, beta, dt_bias, a, state, out, state_out]`.
const BUFS: usize = 10;
/// The largest cube count of one grid axis the wgpu runtimes report
/// (`max_compute_workgroups_per_dimension`); past it CubeCL spreads the count over y / z, which
/// [`DevCaps`] cannot tell, so such a launch answers `None`.
const MAX_CUBES: u64 = 65_535;

/// The problem of `a`: `(b, t, hk, hv, d, raw)`, or `None` where `chunk_into` does not run (`t`
/// 0: the wrapper launches nothing and returns the state) or the shape is no GDN call.
fn dims(a: &[u32]) -> Option<[usize; 6]> {
    let [b, t, hk, hv, d, raw] = <[u32; ARGS]>::try_from(a).ok()?;
    let [b, t, hk, hv, d] = [b, t, hk, hv, d].map(|x| x as usize);
    let ok = b > 0 && t > 0 && hk > 0 && hv > 0 && d > 0 && hv.is_multiple_of(hk) && raw <= 1;
    ok.then_some([b, t, hk, hv, d, raw as usize])
}

/// `CubeDim::new(&client, units)` then `calculate_cube_count_elemwise` over the caps (GPU branch:
/// the caps carry no CPU-core count): `plane_size_max` lanes times a power-of-two plane count
/// (at most 8, at most `max_units / plane`). `None` past one grid axis.
fn elemwise(units: u64, caps: &DevCaps) -> Option<u32> {
    let plane = u64::from(caps.plane[1].max(1));
    let limit = u64::from(caps.max_units) / plane;
    let max_planes = (units / plane).max(1);
    let planes = 1u64 << max_planes.ilog2().min(3);
    let cube = plane * limit.min(planes).max(1);
    let cubes = units.div_ceil(cube);
    (cubes <= MAX_CUBES).then_some(cubes as u32)
}

/// A contiguous f32 tensor binding: its shape (elements).
struct Bind(Vec<u64>);

impl Bind {
    fn len(&self) -> u64 {
        self.0.iter().product()
    }
    fn strides(&self) -> Vec<u64> {
        let mut s = vec![1u64; self.0.len()];
        for i in (0..self.0.len().saturating_sub(1)).rev() {
            s[i] = s[i + 1] * self.0[i + 1];
        }
        s
    }
}

/// u32 values packed two per u64 info word (the second half 0 when odd).
fn pack(v: &[u64], out: &mut Vec<u64>) {
    for p in v.chunks(2) {
        out.push(p[0] | (p.get(1).copied().unwrap_or(0) << 32));
    }
}

/// One `#[cube]` dispatch as the wgpu launch tap records it: the f32 bytes of every binding and
/// the info words. The info (`cubecl-core` `InfoBuilder`, 32-bit addressing, u64 words, each
/// recorded as `u32::try_from(w).unwrap_or(u32::MAX)` by `ltrace::wgpu_dispatch`): one word per
/// binding ahead of the scalars, beyond u32 in every recording (`u32::MAX`); the scalars grouped
/// by type (f32, then u32), each group packed two per word; the static metadata (every binding's
/// length in elements, the shape offsets, the stride offsets) packed; then the shapes and the
/// strides of every binding, packed.
fn disp(kernel: &str, grid: [u32; 3], binds: &[Bind], f32s: &[u32], u32s: &[u32]) -> Disp {
    let mut words = vec![u64::MAX; binds.len()];
    for group in [f32s, u32s] {
        let g: Vec<u64> = group.iter().map(|&x| u64::from(x)).collect();
        pack(&g, &mut words);
    }
    let ranks: Vec<u64> = binds.iter().map(|b| b.0.len() as u64).collect();
    let n_shapes: u64 = ranks.iter().sum();
    let offs: Vec<u64> = ranks
        .iter()
        .scan(0u64, |acc, r| {
            let o = *acc;
            *acc += r;
            Some(o)
        })
        .collect();
    let mut stat: Vec<u64> = binds.iter().map(Bind::len).collect();
    stat.extend(&offs);
    stat.extend(offs.iter().map(|o| n_shapes + o));
    pack(&stat, &mut words);
    let mut dynamic: Vec<u64> = binds.iter().flat_map(|b| b.0.clone()).collect();
    dynamic.extend(binds.iter().flat_map(Bind::strides));
    pack(&dynamic, &mut words);
    Disp {
        name: format!("konyok_gdn::cube_kernels::imp::{kernel}"),
        grid,
        sizes: binds.iter().map(|b| b.len() * 4).collect(),
        info: words
            .into_iter()
            .map(|w| u32::try_from(w).unwrap_or(u32::MAX))
            .collect(),
    }
}

impl Launcher for L {
    /// `chunk_into`'s launches: per group of `chunks_per_group(b, hv, d)` chunks of [`CHUNK`]
    /// tokens, the four elemwise preparation kernels (gates, rows, inverse, U/W) into the
    /// group's scratch, then the scan (one cube of `rows_per_cube(d)` units per value head and
    /// row block, `b` along y) from the previous group's state into the next.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [b, t, hk, hv, d, raw] = dims(a)?;
        if caps.kind == DeviceKind::Cpu {
            return None;
        }
        let c = CHUNK;
        let rows = rows_per_cube(d);
        let total = t.div_ceil(c);
        let group = chunks_per_group(b, hv, d).min(total);
        let scale = (1.0f32 / (d as f32).sqrt()).to_bits();
        let sh = |v: &[usize]| Bind(v.iter().map(|&x| x as u64).collect());
        let (t32, hk32, hv32, raw32) = (t as u32, hk as u32, hv as u32, raw as u32);
        let mut out = Vec::new();
        let mut c0 = 0;
        while c0 < total {
            let n = group.min(total - c0);
            let (t0, t1) = (c0 * c, ((c0 + n) * c).min(t));
            let (t0, t1, n32) = (t0 as u32, t1 as u32, n as u32);
            let triples = b * hv * n;
            let q = || sh(&[b, t, hk, d]);
            let v = || sh(&[b, t, hv, d]);
            let gate = || sh(&[b, t, hv]);
            let head = || sh(&[hv]);
            let gcum = || sh(&[b, hv, n, c]);
            let mat = || sh(&[b, hv, n, c, c]);
            let uw = || sh(&[b, hv, n, c, d]);
            let state = || sh(&[b, hv, d, d]);
            let units = [triples, triples * c, triples * c, triples * d].map(|u| u as u64);
            let [g0, g1, g2, g3] = units.map(|u| elemwise(u, caps));
            let (g0, g1, g2, g3) = (g0?, g1?, g2?, g3?);
            let units = units.map(|u| u as u32);
            out.push(disp(
                "gdn_prep_gates_kernel::GdnPrepGatesKernel",
                [g0, 1, 1],
                &[gate(), gate(), head(), head(), gcum(), gcum()],
                &[],
                &[t32, t0, t1, n32, hv32, raw32, units[0]],
            ));
            out.push(disp(
                "gdn_prep_rows_kernel::GdnPrepRowsKernel",
                [g1, 1, 1],
                &[q(), q(), gcum(), gcum(), mat(), mat()],
                &[],
                &[t32, t0, t1, n32, hk32, hv32, units[1]],
            ));
            out.push(disp(
                "gdn_prep_inverse_kernel::GdnPrepInverseKernel",
                [g2, 1, 1],
                &[mat(), mat()],
                &[],
                &[units[2]],
            ));
            out.push(disp(
                "gdn_prep_uw_kernel::GdnPrepUwKernel",
                [g3, 1, 1],
                &[q(), v(), gcum(), gcum(), mat(), uw(), uw()],
                &[],
                &[t32, t0, t1, n32, hk32, hv32, units[3]],
            ));
            out.push(disp(
                "gdn_chunk_scan_kernel::GdnChunkScanKernel",
                [(hv * (d / rows)) as u32, b as u32, 1],
                &[q(), q(), gcum(), mat(), uw(), uw(), state(), v(), state()],
                &[scale],
                &[t32, t0, t1, n32, hk32, hv32],
            ));
            c0 += n;
        }
        Some(out)
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if a.len() != ARGS || bufs.len() != BUFS {
            return Err(Error::InvalidInput(format!(
                "gdn.chunk: expected {ARGS} args and {BUFS} bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        }
        let [b, t, hk, hv, d, raw] = dims(a).ok_or_else(|| {
            Error::Unsupported(format!(
                "gdn.chunk: {a:?} is no chunked launch (t >= 1, hv a multiple of hk, raw 0 / 1)"
            ))
        })?;
        let [q, k, v, g, beta, dt_bias, alpha, state, out, state_out] = bufs else {
            return Err(Error::Internal("gdn.chunk: bufs".into()));
        };
        let state = into_contiguous(state.clone());
        chunk_into(
            [q, k, v, g, beta, dt_bias, alpha],
            &state,
            [out, state_out],
            [b, t, hk, hv, d],
            raw != 0,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
