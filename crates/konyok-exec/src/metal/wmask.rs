// SPDX-License-Identifier: Apache-2.0

//! Task W1-03 (H): which bound buffers a dispatch writes, by kernel name (`write_mask` of
//! `ds:metal/mtl.rs:304–351` as [`ds`], `q:metal/mtl.rs:308–355` as [`q`]; unknown = all).

/// W1-03. The write mask of a ds- or hy-family dispatch with `nb` buffers.
pub fn ds(name: &str, nb: usize) -> u32 {
    write_mask(name, nb)
}

/// W1-03. The write mask of a q-family dispatch with `nb` buffers.
pub fn q(name: &str, nb: usize) -> u32 {
    write_mask(name, nb)
}

/// Which bound buffers a dispatch writes (by kernel name; unknown = all of them).
/// Moved unchanged; the ds and q copies are identical on this base (plan §3.1 takes q's text
/// where they differ).
fn write_mask(name: &str, nb: usize) -> u32 {
    let last = 1u32 << (nb - 1);
    let last2 = last | (1u32 << (nb.saturating_sub(2)));
    let p = |s: &str| name.starts_with(s);
    if p("router_route") {
        return (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6);
    }
    if p("hc_post_dn") {
        return (1 << 5) | (1 << 7) | (1 << 8) | (1 << 12);
    }
    if p("swiglu_cat") {
        return 1 << 1;
    }
    if p("hc_post_dots") {
        return 1 | (1 << 4);
    }
    if p("hc_post_d") || p("hc_dots_p") {
        return (1 << 5) | (1 << 7);
    }
    if p("attn_fd") || p("attn_mma") {
        return (1 << 6) | (1 << 7);
    }
    if p("hc_dots")
        || p("hc_pre_norm")
        || p("hc_post")
        || p("hc_finish")
        || p("gemv_")
        || p("attn")
        || p("glu_")
        || p("down_")
        || p("argmax")
        || p("embed")
        || p("idx_score")
        || p("to_half")
        || p("gemm_")
        || p("gather_half")
        || p("combine")
        || p("rms_q_a")
    {
        if p("gemm_id") {
            (1 << 3) | (1 << 6)
        } else {
            last
        }
    } else if p("gemv2") || p("route") {
        last2
    } else if p("qa_kv") {
        (1 << 2) | (1 << 5)
    } else if p("glu2") {
        (1 << 4) | (1 << 7)
    } else if p("engram_gate") {
        1
    } else if p("comp_finish") {
        1 << 5
    } else if p("topk") {
        (1 << 1) | (1 << 2)
    } else if p("swiglu") {
        (1 << 2) | (1 << 3)
    } else if p("moe_map") {
        (1 << 1) | (1 << 2) | (1 << 3)
    } else if p("qkv_post") {
        1 | (1 << 3)
    } else {
        u32::MAX
    }
}
