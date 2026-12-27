// SPDX-License-Identifier: Apache-2.0

//! Task M4-L63 (H), template T-L: launcher `attn.flash_mma` (konyok-m4 §3.2 / §9).
//!
//! Wraps `flash_mma` (`git show 4c1df10:crates/konyok-attn/src/cube.rs` lines 2149–2220) with `mma_plan` (2091–2148).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S2 (`konyok-attn/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [scale, dims[0..9]].
//! Bufs: [q, k_pool, v_pool, table, ranges, out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures).
//!

use konyok_kernel::launch::prelude::*;

/// `attn.flash_mma`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.flash_mma"
    }
}

/// The env statics of `mma_plan`: the `KONYOK_FA_MMA` override, the minimum query count and the
/// 16-row blocks per cube (`KONYOK_FA_MMA_ROWS / 16`: 8 by default, or 4).
fn env_statics() -> (Option<bool>, usize, usize) {
    let on = match crate::knobs::fa::get().mma.as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    };
    let nrb = if crate::knobs::fa::get().mma_rows == 64 {
        4
    } else {
        8
    };
    (on, crate::knobs::fa::get().mma_min.max(1), nrb)
}

/// `mma_plan` (`git show 4c1df10:crates/konyok-attn/src/cube.rs` 2091–2148) over `caps` (never
/// `client.properties()`) and the same env statics, with no device: the applicability checks and
/// the launch geometry (`fo`, `fs`, `nrb`), or `None` where the wrapper refuses. The test force
/// of `mma_plan` (`MMA_FORCE`) is not a device fact; no fixture exercises it.
fn plan(
    caps: &DevCaps,
    seq_q: usize,
    head_dim: usize,
    group: usize,
) -> Option<(usize, usize, usize)> {
    let (env, min_q, nrb) = env_statics();
    let on = if caps.runtime == "cuda" {
        false
    } else {
        env.unwrap_or(caps.runtime == "wgpu<spirv>")
    };
    if !on || seq_q < min_q {
        return None;
    }
    let fits = head_dim.is_multiple_of(16)
        && (16..=256).contains(&head_dim)
        && caps.plane[0] >= 16
        && 64 * nrb / caps.plane[0] as usize * 256 <= 16 * nrb * 36
        && (1..=16 * nrb).contains(&group)
        && (16 * nrb) % group == 0
        && caps.plane[1] <= 64
        && caps.max_units >= 64 * nrb as u32
        && caps.plane_ops
        && caps.cmma.contains(&[16, 16, 16]);
    if !fits {
        return None;
    }
    let npl_min = 64 * nrb / caps.plane[1].max(1) as usize;
    Some((
        (head_dim / 16 * nrb).div_ceil(npl_min),
        (2 * nrb).div_ceil(npl_min),
        nrb,
    ))
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let dims: [u32; 9] = a.get(1..10)?.try_into().ok()?;
        let [
            n_head,
            group,
            seq_q,
            n_head_kv,
            page_tokens,
            max_pages,
            _want,
            key_extent,
            head_dim,
        ] = dims;
        let (group, seq_q, key_extent, head_dim) = (
            group as usize,
            seq_q as usize,
            key_extent as usize,
            head_dim as usize,
        );
        let (_fo, _fs, nrb) = plan(caps, seq_q, head_dim, group)?;
        let batch = 1usize;
        let qpc = 16 * nrb / group;
        let q_blocks = seq_q.div_ceil(qpc);
        let base = batch * n_head_kv as usize * q_blocks;
        let want = crate::knobs::fa::get().mma_cubes.unwrap_or(80).max(1);
        let splits = want
            .div_ceil(base)
            .min(key_extent.div_ceil(512))
            .clamp(1, 64);
        let n_cubes = base * splits;
        let cx = n_cubes.min(65_535);
        let cy = n_cubes.div_ceil(cx);
        let rows = batch * n_head as usize * seq_q;
        let pool =
            (batch * max_pages as usize * n_head_kv as usize * page_tokens as usize * head_dim * 2)
                as u64;
        Some(vec![Disp {
            name: "flash_mma_kernel".into(),
            grid: [cx as u32, cy as u32, 1],
            sizes: vec![
                (rows * head_dim * 4) as u64,
                pool,
                pool,
                (batch * max_pages as usize * 4) as u64,
                (batch * seq_q * 8) as u64,
                (rows * splits * (head_dim + 2) * 4) as u64,
            ],
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if a.len() < 10 || bufs.len() != 6 {
            return Err(Error::InvalidInput(
                "attn.flash_mma: a = [scale, dims[0..9]], bufs = [q, k_pool, v_pool, table, ranges, out]".into(),
            ));
        }
        if self.describe(a, cx.caps).is_none() {
            return Err(Error::Unsupported(
                "attn.flash_mma: the caps refuse this launch".into(),
            ));
        }
        Err(Error::Internal(
            "attn.flash_mma: blocked on the M4-S2 `flash_mma_into` wrapper (konyok-attn/src/cube.rs)"
                .into(),
        ))
    }
}

konyok_core::register!(LaunchRegistry, L);
