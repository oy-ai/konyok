// SPDX-License-Identifier: Apache-2.0

//! Task M4-L15 (H), template T-L: launcher `attn.norm_rope2_kv` (konyok-m4 §3.2 / §9).
//!
//! Wraps `norm_rope_pair_kv` (`git show 4c1df10:crates/konyok-attn/src/cube.rs` lines 1951–2073).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same fusion config, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S2 (`konyok-attn/src/cube.rs`)); nothing is allocated,
//! outputs are the trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [a.ints[0..9], b.ints[0..9], eps, page, row, page_tokens, threads, units, neox,
//! mode, dev_pos, dev_page, half] (M4-A3: v's dims are `b.ints`' n_tok / heads / d; `half` is the
//! kernel's `<f16>` instance).
//! Bufs: [a.src, a.w, b.src, b.w, cos_t, sin_t, v, q_out, k_out, k_pool, v_pool] (outputs in
//! return order; the pools in place).
//!

use konyok_backend::burn_cubecl::CubeBackend;
use konyok_kernel::launch::prelude::*;

/// `attn.norm_rope2_kv`.
#[derive(Debug)]
pub(crate) struct L;

/// The launcher's `a` length (M4-A3): 9 + 9 ints, eps, page, row, page_tokens, threads, units,
/// neox, mode, dev_pos, dev_page, half.
const N_ARGS: usize = 29;

/// The one dispatch of a launch: the pair kernel with the KV append.
const KERNEL: &str = "norm_rope2_kv_kernel";

/// The kernel's runtime scalars (its `#[comptime]` args are specialisation, not bindings).
const N_SCALARS: usize = 18;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "attn.norm_rope2_kv"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if a.len() != N_ARGS {
            return None;
        }
        let ia = std::array::from_fn(|i| a[i]);
        let ib = std::array::from_fn(|i| a[9 + i]);
        let [_, _, _, row0, n_tok, pos0, n_rot, heads_a, d] = ia;
        let [_, _, _, row0_b, n_tok_b, pos0_b, n_rot_b, heads_b, d_b] = ib;
        let row = a[20];
        let page_tokens = a[21];
        let threads = a[22];
        let units = a[23];
        let dev_pos = a[26] != 0;
        let dev_page = a[27] != 0;
        let half = a[28] != 0;
        if (row0_b, n_tok_b, pos0_b, n_rot_b, d_b) != (row0, n_tok, pos0, n_rot, d) {
            return None;
        }
        if d > 256 {
            return None;
        }
        let fusion = konyok_config::section::<konyok_config::fixed::Fusion>();
        if fusion.disable_rope_pair || fusion.disable_rope_kv {
            return None;
        }
        let (d, n_tok, heads_a, heads_b) = (
            d as usize,
            n_tok as usize,
            heads_a as usize,
            heads_b as usize,
        );
        let t = konyok_ops::cube::rms_norm_threads(d, heads_a * n_tok);
        if t != konyok_ops::cube::rms_norm_threads(d, heads_b * n_tok) || threads != t as u32 {
            return None;
        }
        if n_tok == 0 || units == 0 || (dev_pos && (page_tokens == 0 || pos0 % page_tokens != row))
        {
            return None;
        }
        if dev_page && !dev_pos {
            return None;
        }
        if dev_pos && !konyok_ops::step::enabled() {
            return None;
        }
        if half && !caps.f16 {
            return None;
        }
        Some(vec![Disp {
            name: KERNEL.to_string(),
            grid: [((heads_a + 2 * heads_b) * n_tok) as u32, 1, 1],
            sizes: sizes(a),
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {

        let _ = konyok_core::Error::not_yet("M4-A16");
        if a.len() != N_ARGS || bufs.len() != 11 {
            return Err(Error::Internal(format!(
                "attn.norm_rope2_kv: expected {N_ARGS} args and 11 bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        }
        let ia = std::array::from_fn(|i| a[i] as usize);
        let ib = std::array::from_fn(|i| a[9 + i] as usize);
        let eps = f32::from_bits(a[18]);
        let [page, row, page_tokens, threads, units] = std::array::from_fn(|i| a[19 + i] as usize);
        let neox = a[24] != 0;
        let mode = a[25] as usize;
        let [dev_pos, dev_page, half] = std::array::from_fn(|i| a[26 + i] != 0);
        let [
            a_src,
            a_w,
            b_src,
            b_w,
            cos_t,
            sin_t,
            v,
            q_out,
            k_out,
            k_pool,
            v_pool,
        ] = std::array::from_fn(|i| &bufs[i]);
        let pos_buf = konyok_ops::step::buffer(cx.device)
            .try_into_primitive::<CubeBackend>()
            .map_err(|e| Error::Internal(format!("attn.norm_rope2_kv: step buffer: {e:?}")))?;
        crate::cube::norm_rope2_kv_into(
            [a_src, a_w, b_src, b_w, cos_t, sin_t, v, &pos_buf, &pos_buf],
            [q_out, k_out, k_pool, v_pool],
            [ia, ib],
            eps,
            [page, row, mode, page_tokens, threads, units],
            [neox, dev_pos, dev_page, half],
        )
    }
}

/// The bytes of every binding, in the kernel's binding order: the 13 tensor bindings -- the
/// extents `a` fixes (w, v, q_out, k_out, pos_buf); the rest (src, cos_t, sin_t, the pools, the
/// table) span more than the launch window, which `a` does not carry: 0 -- then the runtime
/// scalars, 4 bytes each.
fn sizes(a: &[u32]) -> Vec<u64> {
    let d = u64::from(a[8]);
    let n_tok = u64::from(a[4]);
    let heads_a = u64::from(a[7]);
    let heads_b = u64::from(a[16]);
    let mut s = vec![
        0,
        4 * d,
        0,
        4 * d,
        0,
        0,
        4 * heads_b * n_tok * d,
        4 * heads_a * n_tok * d,
        4 * heads_b * n_tok * d,
        0,
        0,
        konyok_ops::step::WORDS as u64 * 4,
        0,
    ];
    s.extend(std::iter::repeat_n(4, N_SCALARS));
    s
}

konyok_core::register!(LaunchRegistry, L);
