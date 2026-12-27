// SPDX-License-Identifier: Apache-2.0

//! L-q-13 (H, T-L): `q:metal/msl.rs` 2172–2220 (`QEP` and its `_ep`
//! variants), moved verbatim from `plugins/konyok-model-qwen4exp/src/metal/msl.rs` at an earlier branch
//! `0715498`. The doc comment at 2222–2227 is `ATTN_FA_SG`'s and is not moved here.
//! Part `q_ep:2155`: `QEP` (format-free prefix), then the `_ep` variant of each
//! glu2 pair's and each down pair's kernel (`q_gemv`'s generators), in the old `library`'s order.

use crate::metal::fmt::Fmt;
use crate::plan::{LibFmts, MslPart, MslRegistry};
use konyok_core::Plugin;

/// One entry of a streamed layer's expert pointer table (`metal::stream`): the GPU addresses of the
/// expert's gate, up and down matrices.
pub const QEP: &str = "\nstruct QEP { device const uchar* g; device const uchar* u; device const uchar* d; ulong pad; };\n";

/// `q_glu2_<g>_<s>_ep`: the decode gate/up kernel reading the routed experts through a pointer table
/// (bound in place of both banks) instead of `bank + id * stride`.
pub fn ep_glu2(src: &str, g: Fmt, sh: Fmt) -> String {
    let (a, b) = (g.tag(), sh.tag());
    src.replacen(
        &format!("q_glu2_{a}_{b}("),
        &format!("q_glu2_{a}_{b}_ep("),
        1,
    )
    .replace("wg + (ulong)e * info[4]", "((device const QEP*)wg)[e].g")
    .replace("wu + (ulong)e * info[5]", "((device const QEP*)wu)[e].u")
}

/// `q_down_<d>_<s>_ep`: the decode down kernel through a pointer table.
pub fn ep_down(src: &str, d: Fmt, sh: Fmt) -> String {
    let (a, b) = (d.tag(), sh.tag());
    src.replacen(
        &format!("q_down_{a}_{b}("),
        &format!("q_down_{a}_{b}_ep("),
        1,
    )
    .replace(
        "w + (ulong)ids[z] * info[3]",
        "((device const QEP*)w)[ids[z]].d",
    )
}

/// The prefill GEMM-id (tensor-op or Metal 3 source, tiled or not) reading the expert of each bucket
/// through a pointer table bound as `wbase` (`pair`: gate in the first half of the grid, up in the second).
#[allow(dead_code)]
pub fn ep_gemm_id((entry, src): (String, String), pair: bool) -> Option<(String, String)> {
    let old = "    device const uchar* w = wsel + (ulong)ex * info[4];\n";
    if !src.contains(old) {
        return None;
    }
    let new = if pair {
        "    device const uchar* w = second ? ((device const QEP*)wbase)[ex].u : ((device const QEP*)wbase)[ex].g;\n"
    } else {
        "    device const uchar* w = ((device const QEP*)wbase)[ex].d;\n"
    };
    let e2 = format!("{entry}_ep");
    let mut s = src.replacen(&entry, &e2, 1).replace(old, new);
    let at = s.find("[[max_total_threads_per_threadgroup")?;
    s.insert_str(at, QEP);
    Some((e2, s))
}

/// The part of `q:metal/msl.rs` at line 2155.
pub struct QEp;

impl Plugin for QEp {
    fn id(&self) -> &'static str {
        "q_ep:2155"
    }
}

impl MslPart for QEp {
    fn flavor(&self) -> &'static str {
        "q"
    }
    fn ord(&self) -> u32 {
        2155
    }
    fn src(&self, f: &LibFmts) -> String {
        use super::q_gemv::{down_kernel, glu2_kernel};
        let mut s = QEP.to_string();
        for (g, sh) in &f.glu2 {
            s += &ep_glu2(&glu2_kernel(*g, *sh), *g, *sh);
        }
        for (d, sh) in &f.down {
            s += &ep_down(&down_kernel(*d, *sh), *d, *sh);
        }
        s
    }
}

pub static Q_EP: QEp = QEp;
konyok_core::register!(MslRegistry, Q_EP);
