// SPDX-License-Identifier: Apache-2.0

//! Task M4-L19 (H), template T-L: launcher `attn.fa_dec` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `msl_fa_dec::partials_into` (`crates/konyok-attn/src/msl_fa_dec.rs`, M4-S3a); `describe` refuses where `msl_fa_dec::applies` is false.
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its `ltrace::scope("attn.fa_dec", &a)` line (S3a: `[dims[0..9], scale bits, batch]`), element for element (M4-A rule, decision 12-09).
//! Bufs: `[q, k_pool, v_pool, table, ranges, out]`.
//!

use konyok_kernel::launch::prelude::*;

/// Simdgroups per threadgroup of the generated kernel (`KONYOK_FA_DEC_NSG`, default 4;
/// `msl_fa_dec::nsg` — private there, copied).
fn nsg() -> usize {
    crate::knobs::fa::get()
        .dec_nsg
        .filter(|v| matches!(*v, 1 | 2 | 4 | 8))
        .unwrap_or(4)
}

/// `attn.fa_dec`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.fa_dec"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let chunk = a.first_chunk::<11>()?;
        let dims = chunk[..9].try_into().ok()?;
        let [
            n_head,
            group,
            seq_q,
            n_head_kv,
            page_tokens,
            max_pages,
            _want,
            _key_extent,
            head_dim,
        ] = dims;
        let batch = chunk[10] as usize;
        let (r, d) = ((group * seq_q) as usize, head_dim as usize);
        if !caps.msl || crate::knobs::fa::get().dec == Some(false) {
            return None;
        }
        if seq_q >= 16 || !matches!(head_dim, 128 | 256) || !(1..=8).contains(&r) {
            return None;
        }
        if 4 * r * (d + nsg() * (d + 2)) > 32768 {
            return None;
        }
        let (splits, split_len) = crate::msl_fa_dec::splits(dims, batch);
        let rows = batch * (n_head * seq_q) as usize;
        let pool = batch * max_pages as usize * n_head_kv as usize * page_tokens as usize * d * 2;
        Some(vec![Disp {
            name: "konyok_fa_dec".into(),
            grid: [n_head_kv, splits as u32, batch as u32],
            sizes: vec![
                (rows * d * 4) as u64,
                pool as u64,
                pool as u64,
                (batch * max_pages as usize * 4) as u64,
                (batch * seq_q as usize * 8) as u64,
                (rows * splits * (d + 2) * 4) as u64,
            ],
            info: vec![
                n_head,
                group,
                seq_q,
                n_head_kv,
                page_tokens,
                max_pages,
                chunk[9],
                splits as u32,
                split_len as u32,
            ],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let Some(chunk) = a.first_chunk::<11>() else {
            return Err(Error::InvalidInput(
                "attn.fa_dec: a = [dims[0..9], scale bits, batch]".into(),
            ));
        };
        let dims = chunk[..9]
            .try_into()
            .map_err(|_| Error::InvalidInput("attn.fa_dec: dims".into()))?;
        let Some([q, k_pool, v_pool, table, ranges, out]) = bufs.first_chunk::<6>() else {
            return Err(Error::InvalidInput(
                "attn.fa_dec: bufs = [q, k_pool, v_pool, table, ranges, out]".into(),
            ));
        };
        if self.describe(a, cx.caps).is_none() {
            return Err(Error::Unsupported(
                "attn.fa_dec: the caps refuse this launch".into(),
            ));
        }
        crate::msl_fa_dec::partials_into(
            q,
            k_pool,
            v_pool,
            table,
            ranges,
            f32::from_bits(chunk[9]),
            dims,
            chunk[10] as usize,
            out,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
