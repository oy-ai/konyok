// SPDX-License-Identifier: Apache-2.0

//! Task M4-L16 (H), template T-L: launcher `attn.flash_vec` (konyok-m4 §3.2 / §9).
//!
//! Wraps `flash_vec_into` (`konyok-attn/src/cube.rs`, made by M4-S2): the vec branch of
//! `FlashCubeOps::flash_partials` (`git show 4c1df10:crates/konyok-attn/src/cube.rs` lines
//! 1401–1557), with `vec_plan`, `vec_qpp`, `choose_splits_vec` (2274–2317). Per decision
//! M4-A5 this id is the vec branch ONLY: the generic `flash_partials_kernel` branch is
//! `attn.flash_partials` (M4-A7) and `flash_direct` is `attn.flash_direct` (M4-A8).
//! `describe` = that wrapper's applicability checks and launch shape (grid, the bytes of every
//! binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with no
//! device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form; nothing is allocated, outputs are the trailing `bufs`,
//! written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): `[scale, dims[0..9], batch, pg, seg32, half]` (M4-A5; `dims` =
//! `[n_head, group, seq_q, n_head_kv, page_tokens, max_pages, dev_want, key_extent, head_dim]`,
//! `pg` / `seg32` as `vec_plan` picks them, `half` = the KV pools are f16). Splits, qpp and the
//! grid come from `vec_geom`'s arithmetic over the `attn.fa` knobs and `caps` (`caps.runtime` is
//! `client.name()`); `kdepth`, `seg32` and `dev` are comptime attributes of the kernel and shape
//! no recorded field.
//! Bufs: `[q, k_pool, v_pool, table, ranges, out]` (`out` = `[rows, max_splits, head_dim + 2]`,
//! `rows` = `batch · n_head · seq_q`).
//!

use konyok_kernel::launch::prelude::*;

/// The kernel of the launch: one dispatch per launch.
const KERNEL: &str = "flash_vec_kernel";

/// The fixed arg list of the id (M4-A5): `[scale, dims[0..9], batch, pg, seg32, half]`.
fn unpack(a: &[u32]) -> Option<(f32, [u32; 9], usize, usize, bool, bool)> {
    if a.len() != 14 {
        return None;
    }
    let [scale, dims @ .., batch, pg, seg32, half] = a else {
        return None;
    };
    let dims: [u32; 9] = dims.try_into().ok()?;
    Some((
        f32::from_bits(*scale),
        dims,
        *batch as usize,
        *pg as usize,
        *seg32 != 0,
        *half != 0,
    ))
}

/// `attn.flash_vec`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.flash_vec"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let (_scale, dims, batch, pg, _seg32, half) = unpack(a)?;
        let [
            n_head,
            _group,
            seq_q,
            n_head_kv,
            page_tokens,
            max_pages,
            dev_want,
            key_extent,
            head_dim,
        ] = dims;
        let head_dim = head_dim as usize;
        let fa = crate::knobs::fa::get();
        let fits = fa.vec != 0
            && caps.plane_ops
            && caps.plane[0] >= 32
            && head_dim.is_multiple_of(32)
            && head_dim <= 512
            && caps.max_units >= 32;
        if !fits || pg == 0 {
            return None;
        }
        let qpp = if seq_q as usize >= 8 {
            match fa.qpp {
                q @ (1 | 2 | 4 | 8) => q,
                _ => 4,
            }
        } else {
            1
        };
        let q_blocks = (seq_q as usize).div_ceil(qpp);
        let base_planes = batch * n_head as usize * q_blocks;
        let splits = crate::cube::vec_target(base_planes, head_dim, crate::split_plan::DEFAULT_CUS)
            .plan(key_extent as usize)
            .splits as u32;
        let max_splits = if dev_want > 0 {
            dev_want.clamp(1, 256)
        } else {
            splits
        };
        let n_planes = base_planes * max_splits as usize;
        let cubes = n_planes.div_ceil(pg);
        let cx = cubes.min(65_535);
        let cy = cubes.div_ceil(cx);
        let kv = if half { 2 } else { 4 };
        let b = batch as u64;
        let hq = n_head as u64;
        let sq = seq_q as u64;
        let d = head_dim as u64;
        let pages = b * max_pages as u64;
        let hkv = n_head_kv as u64;
        let pt = page_tokens as u64;
        let splits = max_splits as u64;
        let sizes = vec![
            4 * b * hq * sq * d,
            kv * pages * hkv * pt * d,
            kv * pages * hkv * pt * d,
            4 * b * max_pages as u64,
            4 * b * sq * 2,
            4 * b * hq * sq * splits * (d + 2),
        ];
        Some(vec![Disp {
            name: KERNEL.into(),
            grid: [cx as u32, cy as u32, 1],
            sizes,
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {

        let _ = konyok_core::Error::not_yet("M4-A16");
        let _ = cx;
        let (scale, dims, batch, pg, seg32, _half) = unpack(a).ok_or_else(|| {
            Error::InvalidInput(format!(
                "attn.flash_vec: expected 14 args [scale, dims[0..9], batch, pg, seg32, half], got {}",
                a.len()
            ))
        })?;
        if pg == 0 {
            return Err(Error::InvalidInput(
                "attn.flash_vec: pg must be >= 1".into(),
            ));
        }
        let [q, k_pool, v_pool, table, ranges, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "attn.flash_vec: expected 6 bufs [q, k_pool, v_pool, table, ranges, out], got {}",
                bufs.len()
            )));
        };
        crate::cube::flash_vec_into(
            [q, k_pool, v_pool, table, ranges],
            out,
            scale,
            dims,
            batch,
            (pg, seg32),
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
