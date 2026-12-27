// SPDX-License-Identifier: Apache-2.0

//! Task M4-L10 (H), template T-L: launcher `ops.kv_store` (konyok-m4 §3.2 / §9).
//!
//! Wraps `kv_store_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 2065–2119; `KvStoreKernel<f16 or f32>` by the pool dtype).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [at[0..4], mode, dev_row, dev_page, t, heads, dim (k's shape), half (pool is f16)].
//! Bufs: [k, v, step, table, k_pool, v_pool] (the pools are the outputs, written in place).
//!

use konyok_kernel::launch::prelude::*;

/// `ops.kv_store`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.kv_store"
    }
}

impl Launcher for L {
    /// The one dispatch of `kv_store_kernel` (`ops:2065–2119`): an elemwise grid over
    /// `units = heads * m * d` (the `elemwise` shape of the cited wrapper, over [`DevCaps`]) and
    /// the bytes of its six tensor bindings. The wrapper's one device branch is the f16 pool
    /// instance (`half`), which needs f16 on the device; the `dev_page` branch reads the page
    /// through the sequence's device block table, whose length `a` does not carry, so it answers
    /// `None`. A short argument list (no launch can carry it) is `None` too.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [_, m, _, _, _, _, dev_page, k_h, k_t, k_d, half] = a else {
            return None;
        };
        if *half != 0 && !caps.f16 {
            return None;
        }
        if *dev_page != 0 {
            return None;
        }
        let units = u64::from(*k_h) * u64::from(*m) * u64::from(*k_d);
        let plane = u64::from(caps.plane[1].max(1));
        let limit = (u64::from(caps.max_units) / plane).max(1);
        let pcm = units.max(1) / plane;
        let mut plane_count = 1;
        while plane_count * 2 <= pcm && plane_count < 8 {
            plane_count *= 2;
        }
        let dim_y = limit.min(plane_count).max(1);
        let cubes = units.max(1).div_ceil(plane * dim_y) as u32;
        let esize: u64 = if *half != 0 { 2 } else { 4 };
        let kv = 4 * u64::from(*k_h) * u64::from(*k_t) * u64::from(*k_d);
        let step = 4 * crate::step::WORDS as u64;
        Some(vec![Disp {
            name: "kv_store_kernel".into(),
            grid: [cubes, 1, 1],
            sizes: vec![kv, kv, esize * units, esize * units, step, step],
            info: vec![],
        }])
    }

    /// Unpacks `a` and `bufs` and issues the cited wrapper's launch through `kv_store_into`
    /// (M4-S1e): nothing is allocated, the trailing pools are written in place.
    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [
            t0,
            m,
            page,
            row,
            mode,
            dev_row,
            dev_page,
            _k_h,
            _k_t,
            _k_d,
            _half,
        ] = a
        else {
            return Err(Error::Internal(format!(
                "ops.kv_store: expected 11 args, got {}",
                a.len()
            )));
        };
        let [k, v, step, table, k_pool, v_pool] = bufs else {
            return Err(Error::Internal(format!(
                "ops.kv_store: expected 6 bufs, got {}",
                bufs.len()
            )));
        };
        let at = [*t0, *m, *page, *row].map(usize::try_from);
        let [Ok(t0), Ok(m), Ok(page), Ok(row)] = at else {
            return Err(Error::Internal(
                "ops.kv_store: an `at` index does not fit usize".into(),
            ));
        };
        crate::cube::kv_store_into(
            [k, v, step, table],
            [k_pool, v_pool],
            [t0, m, page, row],
            *mode,
            [*dev_row != 0, *dev_page != 0],
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
