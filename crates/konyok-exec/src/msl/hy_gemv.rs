// SPDX-License-Identifier: Apache-2.0

//! The Hy4 Q8_0 row GEMVs (`hy:msl.rs:12–34`, moved verbatim; the generator's only edit is the
//! `NSG_KS` path). Part `hy_gemv:12` (`MslRegistry`): its source is the `nr` = 2, 4, 8 kernels that the
//! old `hy` library appends after `HY`.

use super::ds_gemv::{GROUP_LINES, gemv_head, gemv_store};
use crate::metal::fmt::NSG_KS;
use crate::plan::{LibFmts, MslPart, MslRegistry};
use konyok_core::{Plugin, register};

/// Q8_0 GEMV with `nr` rows per threadgroup (deepseek41's `ds_gemv_q8` has 1): short-K matrices
/// (q_b K 2048, wv_b K 512, wk_b K 192) give a threadgroup too little to read at one row.
/// Buffers / info as `ds_gemv_q8`; grid (rows / nr, 1, T), 32 * NSG_KS threads.
pub fn gemv_q8_nr(nr: usize) -> String {
    let nsg = NSG_KS;
    let row = format!("(int)tg.x * {nr}");
    let store = gemv_store("tiisg == 0 && sgitg == 0", nr);
    format!(
        r#"{head}
    {group}float res[{nr}];
    mv_q8_ks<{nr}, {nsg}>(w, rb, rows, r0, y, K, tiisg, sgitg, kq_sh, res);
    {store}
}}
"#,
        head = gemv_head(&format!("hy_gemv_q8_r{nr}"), &row, 32 * nsg),
        group = GROUP_LINES
    )
}

/// Part `hy_gemv:12`.
pub struct HyGemv;

impl Plugin for HyGemv {
    fn id(&self) -> &'static str {
        "hy_gemv:12"
    }
}

impl MslPart for HyGemv {
    fn flavor(&self) -> &'static str {
        "hy"
    }
    fn ord(&self) -> u32 {
        12
    }
    fn src(&self, _f: &LibFmts) -> String {
        [2, 4, 8].map(gemv_q8_nr).concat()
    }
}

register!(MslRegistry, HyGemv);
