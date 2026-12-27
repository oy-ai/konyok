// SPDX-License-Identifier: Apache-2.0

//! Task F-q-03 (H;  §3.6; stub from S-q-0): the MSL source generators the q
//! fragments compile with `e.pso_src(..)`: `splitk_gemm`, `moe_stage`, `moe_tiled`, `sg8_id` of
//! `plugins/konyok-model-qwen4exp/src/metal/mod.rs` (`420–476` at `4c1df10`, `@m 622–707`; the
//! functions of these names on an earlier branch), moved unchanged (they are pure string functions).
//!
//! Replace the `not_yet` bodies; the signatures stay. Accept: `cargo test -p konyok-exec --test
//! mk_q_src` (each generator against the old engine's on fixed inputs: the old functions are
//! private, so the test pins the texts' entry names and markers) and the prefill rows of the
//! fragments that compile them.

#![allow(dead_code)]

use crate::plan::{LibFmts, MslRegistry};
use konyok_core::{Error, Result};
use konyok_quant::cube::kq::KqFmt;
use konyok_quant::cube::tensor_ops::TopsTile;

/// konyok-quant's single-weight GEMM with K split over the grid's z (entry `<entry>_sk`).
pub(crate) fn splitk_gemm(entry: &str, src: &str) -> Result<(String, String)> {
    let e2 = format!("{entry}_sk");
    let mut s = src.replacen(entry, &e2, 1);
    s = s
        .replace("array<int, 2>({1, K})", "array<int, 2>({1, XS})")
        .replace("t0 * K", "t0 * XS")
        .replace("(device half*)xa", "(device half*)xz");
    let marker = "    const ulong plane = (ulong)N * (ulong)K;";
    let at = s.find(marker).unwrap_or(0);
    s.insert_str(
        at,
        "    const int XS = (int)info[5];\n    w += (ulong)tg.z * info[6];\n    out += (ulong)tg.z * (ulong)N * (ulong)rows;\n    device const half* xz = xa + (ulong)tg.z * (ulong)K;\n",
    );
    Ok((e2, s))
}

/// The GEMM-id source with the vectorised staging of `f` in place of `dq16_<tag>`.
pub(crate) fn moe_stage(es: (String, String), f: KqFmt) -> Result<(String, String)> {
    let (entry, src) = es;
    if std::env::var("KONYOK_Q4X_MOE_DQ16").is_ok_and(|v| v != "0")
        || !matches!(f, KqFmt::Q4K | KqFmt::Q5K | KqFmt::Q5_1)
    {
        return Ok((entry, src));
    }
    let tag = f.tag();
    let call = format!("dq16_{tag}(wr, k0, v);");
    if !src.contains(&call) {
        return Ok((entry, src));
    }
    let e2 = format!("{entry}_vst");
    let stage = MslRegistry::require("q_moe_pre:2308")?.src(&LibFmts::default());
    let s = src
        .replacen(&entry, &e2, 1)
        .replace(&call, &format!("qst16_{tag}(wr, k0, dst); continue;"))
        .replacen(
            "using namespace mpp::tensor_ops;",
            &format!("{stage}\nusing namespace mpp::tensor_ops;"),
            1,
        );
    Ok((e2, s))
}

/// The GEMM-id source over expert-sorted row tiles (`q_moe_tiles`).
pub(crate) fn moe_tiled(es: (String, String), pair: bool, rt: usize) -> Result<(String, String)> {
    let (entry, src) = es;
    let e2 = format!("{entry}_tl");
    let mut s = src.replacen(&entry, &e2, 1);
    let pick_old = if pair {
        "    const uint na = (uint)info[5];\n    const bool second = tg.z >= na;\n    const uint zz = second ? tg.z - na : tg.z;\n"
    } else {
        "    const uint zz = tg.z;\n"
    };
    let pick_new = format!(
        "    device const uint* tl = (device const uint*)inv;\n    if (tg.x >= tl[0]) {{ return; }}\n    const uint zz = tl[2 + 2 * tg.x];\n    const int tt0 = (int)tl[3 + 2 * tg.x];\n{}",
        if pair {
            "    const bool second = tg.z != 0;\n"
        } else {
            ""
        }
    );
    let skip = format!("    if ((int)tg.x * {rt} >= cnt) {{ return; }}\n");
    let lp = format!("    for (int t0 = (int)tg.x * {rt}; t0 < cnt; t0 += (int)tgs.x * {rt}) {{\n");
    if !s.contains(pick_old) || !s.contains(&skip) || !s.contains(&lp) {
        return Err(Error::Internal("moe_tiled: GEMM-id source shape".into()));
    }
    s = s
        .replacen(pick_old, &pick_new, 1)
        .replacen(&skip, "", 1)
        .replacen(&lp, "    for (int t0 = tt0; t0 < cnt; t0 += cnt) {\n", 1);
    Ok((e2, s))
}

/// konyok-quant's Metal 3 GEMM-id layout of `tile` (8 simdgroups).
pub(crate) fn sg8_id(tile: TopsTile, f: KqFmt, pair: bool) -> Result<(String, String)> {
    konyok_quant::cube::moe::gemm_id_source_sg8(
        tile,
        konyok_quant::cube::tensor_ops::TopsMode::Half,
        f,
        pair,
    )
    .ok_or_else(|| Error::Internal(format!("sg8_id: no simdgroup 8x8 layout for tile {tile:?}")))
}

/// F-q-03 accept: `cargo test -p konyok-exec --lib mk::q_src` (the generators' entries and the edits
/// the old functions make; the old ones are private to the plugin).
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn splitk_renames_and_offsets() {
        let src = "kernel void g(device half* xa) {\n    const ulong plane = (ulong)N * (ulong)K;\n    x(array<int, 2>({1, K}), t0 * K, (device half*)xa);\n}\n";
        let (e, s) = splitk_gemm("g", src).unwrap();
        assert_eq!(e, "g_sk");
        assert!(s.starts_with("kernel void g_sk("));
        assert!(s.contains("const int XS = (int)info[5];"));
        assert!(s.contains("w += (ulong)tg.z * info[6];"));
        assert!(
            s.contains("array<int, 2>({1, XS})")
                && s.contains("t0 * XS")
                && s.contains("(device half*)xz")
        );
        assert!(s.find("const int XS").unwrap() < s.find("const ulong plane").unwrap());
    }
}
