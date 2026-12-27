// SPDX-License-Identifier: Apache-2.0

//! Task M4-L21 (H), template T-L: launcher `attn.fa_tile` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `msl_fa_tile::partials_into` (`crates/konyok-attn/src/msl_fa_tile.rs`, M4-S3b); the `wide` branch (`msl_fa_wide::applies`) is one more `describe` arm.
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): S3b's list (as S3a: `[dims[0..9], scale bits, batch]`), element for element (M4-A rule, decision 12-09).
//! Bufs: `[q, k_pool, v_pool, table, ranges, out]`.
//!

use konyok_kernel::launch::prelude::*;

/// One MSL info word as the recorder stores it (`ltrace`: `u32::try_from(v).unwrap_or(u32::MAX)`;
/// every word of this launch fits in `u32`).
fn word(v: u64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// A threadgroup's work (`msl_fa_tile.rs` 108–126 — `Layout` is private there, copied): `hpt`
/// query heads of one KV group × `dh` head-dim halves × `qblk` blocks of 8 queries, one
/// simdgroup each (`nsg = hpt · dh · qblk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    hpt: usize,
    dh: usize,
    qblk: usize,
}

impl Layout {
    fn nsg(self) -> usize {
        self.hpt * self.dh * self.qblk
    }
    /// Queries per threadgroup.
    fn qb(self) -> usize {
        8 * self.qblk
    }
}

/// Head-dim halves per query block (`msl_fa_tile.rs` 161–172 — private there, copied): 2 for
/// `d > 128`, 1 otherwise.
fn halves(d: usize) -> usize {
    match crate::knobs::fa::get()
        .tile_dh
        .filter(|v| *v == 1 || *v == 2)
    {
        Some(v) => v,
        None if d > 128 => 2,
        None => 1,
    }
}

/// Key block for head dim `d` (`msl_fa_tile.rs` 87–95 — private there, copied).
fn bk(d: usize) -> usize {
    match crate::knobs::fa::get()
        .tile_bk
        .filter(|v| *v == 8 || *v == 16 || *v == 32)
    {
        Some(v) if v * d <= 4096 => v,
        _ => 16,
    }
}

/// Threadgroup bytes (`msl_fa_tile.rs` 154–159 — private there, copied).
fn smem(d: usize, l: Layout) -> usize {
    let bk = bk(d);
    2 * 2 * bk * d + l.nsg() * (8 * bk * (4 + 2) + 64 * 4)
}

/// The layout for head dim `d` and GQA group `group` (`msl_fa_tile.rs` 128–152 — private there,
/// copied): 8 simdgroups with `hpt` 4 where the group allows, else 2 or 1; groups divisible by 3
/// at d 256: 12 simdgroups of 6 heads.
fn layout(d: usize, group: usize) -> Layout {
    let (eh, eq) = (
        crate::knobs::fa::get().tile_hpt,
        crate::knobs::fa::get().tile_qblk,
    );
    let dh = halves(d);
    let small = if group.is_multiple_of(2) { 2 } else { 1 };
    let def = if group.is_multiple_of(4) {
        4
    } else if group.is_multiple_of(6) && dh == 2 {
        6
    } else {
        small
    };
    let hpt = eh
        .filter(|&h| h > 0 && group.is_multiple_of(h))
        .unwrap_or(def);
    let blocks = |hpt: usize| (8 / (hpt * dh)).max(1);
    let l = Layout {
        hpt,
        dh,
        qblk: eq.filter(|&q| q > 0).unwrap_or_else(|| blocks(hpt)),
    };
    if l.nsg() <= 16 && smem(d, l) <= 32_768 {
        l
    } else {
        Layout {
            hpt: small,
            dh,
            qblk: blocks(small),
        }
    }
}

/// `attn.fa_tile`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.fa_tile"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if a.len() != 11 {
            return None;
        }
        let dims: [u32; 9] = a[..9].try_into().ok()?;
        let scale = a[9];
        let batch = a[10] as usize;
        let [
            n_head,
            group,
            seq_q,
            n_head_kv,
            page_tokens,
            max_pages,
            _dev_want,
            _key_extent,
            head_dim,
        ] = dims;
        let min = crate::knobs::fa::get().tile;
        if min == 0
            || (seq_q as usize) < min
            || !caps.msl
            || !(head_dim as usize).is_multiple_of(16)
            || !(32..=256).contains(&(head_dim as usize))
            || group == 0
        {
            return None;
        }
        let l = layout(head_dim as usize, group as usize);
        let (splits, split_len) = crate::msl_fa_tile::splits(dims, batch);
        let (b, hq, sq, hkv, pt, mp, d) = (
            batch as u64,
            u64::from(n_head),
            u64::from(seq_q),
            u64::from(n_head_kv),
            u64::from(page_tokens),
            u64::from(max_pages),
            u64::from(head_dim),
        );
        let q = 4 * b * hq * sq * d;
        let pool = 4 * b * mp * hkv * pt * d;
        let out = 4 * b * hq * sq * splits as u64 * (d + 2);
        Some(vec![Disp {
            name: "konyok_fa_tile".into(),
            grid: [
                n_head / l.hpt as u32,
                (seq_q as usize).div_ceil(l.qb()) as u32,
                (batch * splits) as u32,
            ],
            sizes: vec![q, pool, pool, 4 * b * mp, 4 * b * sq * 2, out],
            info: vec![
                word(u64::from(n_head)),
                word(u64::from(group)),
                word(u64::from(seq_q)),
                word(u64::from(n_head_kv)),
                word(u64::from(page_tokens)),
                word(u64::from(max_pages)),
                word(u64::from(scale)),
                word(splits as u64),
                word(split_len as u64),
            ],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if a.len() != 11 || bufs.len() != 6 {
            return Err(Error::InvalidInput(
                "attn.fa_tile: a = [dims[0..9], scale bits, batch], bufs = [q, k_pool, v_pool, \
                 table, ranges, out]"
                    .into(),
            ));
        }
        if self.describe(a, cx.caps).is_none() {
            return Err(Error::Unsupported(
                "attn.fa_tile: the caps refuse this launch".into(),
            ));
        }
        let dims: [u32; 9] = a[..9].try_into().map_err(|_| {
            Error::InvalidInput("attn.fa_tile: a = [dims[0..9], scale bits, batch]".into())
        })?;
        let [q, k_pool, v_pool, table, ranges, out] = bufs else {
            return Err(Error::InvalidInput("attn.fa_tile: expected 6 bufs".into()));
        };
        crate::msl_fa_tile::partials_into(
            q,
            k_pool,
            v_pool,
            table,
            ranges,
            f32::from_bits(a[9]),
            dims,
            a[10] as usize,
            out,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
