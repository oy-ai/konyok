// SPDX-License-Identifier: Apache-2.0

//! Task F-q-01 (H, T-M;  §3.6; stub from S-q-0): the q GEMV / GEMM dispatcher,
//! `Engine::mm` and `Engine::mm_act` of `plugins/konyok-model-qwen4exp/src/metal/mod.rs`
//! (`1513–1621` at `4c1df10`, `@m 3077–3271`; take the functions of these names on an earlier branch).
//!
//! Replace the two `not_yet` bodies by the moved lines with the substitution table of `mk/q.rs`;
//! the signatures stay (`self`, `e` → `c`, `e`). Used by every q fragment (`self.mm(e, ..)` →
//! `q_mm::mm(c, e, ..)`). Accept: the fragments that call it (`cargo test -p konyok-exec --test
//! mk_q_hc`, `mk_q_gdn`, `mk_q_attn`, `mk_q_ple`).

#![allow(dead_code)]

use super::eight_bit_rows::{self, Product};
use super::q::{
    self, Cx, GEMV_T, PROMPT_SPLIT_VALUES, Q8_0, QEnc, SPLIT_COLUMNS, buf_key, fb, from_row, tmulti,
};
use super::{gemv_rows, half_matmul, q_src};
use crate::metal::fmt::Fmt;
use crate::plan::cx::{B, Pso, Wt};
use konyok_core::Result;
use konyok_quant::cube::kq::KqFmt;
use konyok_quant::cube::tensor_ops::TopsTile;

/// The smallest weight (bytes) a decode call of several sequences reads once for all its rows.
const ROWS_MIN_BYTES: usize = 16 << 20;

/// `Engine::mm`: `out = w · x` over `nt` rows of stride `xs` floats.
pub(crate) fn mm<W>(
    c: &mut Cx<W>,
    e: &mut QEnc<'_>,
    w: &Wt,
    x: &B,
    xs: usize,
    out: &B,
    nt: usize,
) -> Result<()> {
    mm_act(c, e, w, x, xs, out, nt, (0, 0.0))
}

/// `Engine::mm_act`: [`mm`] with an epilogue on the GEMV path (`act.0` 1: `silu(v * act.1)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mm_act<W>(
    c: &mut Cx<W>,
    e: &mut QEnc<'_>,
    w: &Wt,
    x: &B,
    xs: usize,
    out: &B,
    nt: usize,
    act: (u64, f32),
) -> Result<()> {
    use konyok_quant::cube::tensor_ops::TopsMode;
    let f = w.fmt()?;
    let rows = w.rows * w.n_expert;
    if eight_bit_rows::takes(c.st.reads_once(), &[w], xs, nt) {
        let product = Product { weight: w, out };
        return eight_bit_rows::launch(e, &product, None, x, xs, nt, act);
    }
    if in_groups(c, e, &[w], xs, nt)? {
        for (first, count) in q::row_groups(nt, GEMV_T) {
            let (input, output) = (from_row(x, first, xs * 4), from_row(out, first, rows * 4));
            mm_act(c, e, w, &input, xs, &output, count, act)?;
        }
        return Ok(());
    }
    if tmulti(nt) && w.ty == Q8_0 && w.k.is_multiple_of(32) {
        return multi_row_q8(e, w, x, xs, out, nt, rows, act);
    }
    let gemm =
        c.st.product(nt) > GEMV_T && std::env::var("KONYOK_Q4X_NO_GEMM").map_or(true, |v| v == "0");
    let bf16 = gemm && f == Fmt::Bf16 && w.k.is_multiple_of(32);
    let kq = match f {
        Fmt::Kq(k) if gemm => k,
        Fmt::Bf16 if bf16 => KqFmt::F32,
        _ => return gemv(e, w, f, x, xs, out, nt, rows, act),
    };
    let xa = c.a.xa.clone();
    let p_half = e.pso("q_to_half")?;
    let tops = c.k.tops;
    let tile = product_tile(c, kq, rows, w.k, nt);
    let (mut entry, mut msrc) =
        konyok_quant::cube::kq::gemm_source_with(tile, TopsMode::Half, &[kq], !tops, false);
    if bf16 {
        let e2 = format!("{entry}_bf16");
        let helper = "static inline void dq16_bf16(device const uchar* w, int k0, thread float* v) {\n    device const ushort* p = (device const ushort*)w + k0;\n    for (int i = 0; i < 16; i++) { v[i] = as_type<float>((uint)p[i] << 16); }\n}\n";
        msrc = msrc
            .replacen(&entry, &e2, 1)
            .replace("dq16_f32(wr, k0, v)", "dq16_bf16(wr, k0, v)");
        let at = msrc
            .find("[[max_total_threads_per_threadgroup")
            .unwrap_or(0);
        msrc.insert_str(at, helper);
        entry = e2;
    }
    let key = (buf_key(x), x.0.off as usize, w.k, nt, xs);
    let ext = e.take_xa_ext();
    let xa = match ext {
        Some(k2) if k2 == key => c.a.xnh.clone(),
        _ => xa,
    };
    if buf_key(&xa) != buf_key(&c.a.xa) {
    } else if e.xa_key() != Some(key)
        || std::env::var("KONYOK_Q4X_NO_XACACHE").is_ok_and(|v| v != "0")
    {
        e.dispatch(
            "to_half",
            &p_half,
            &[x, &xa],
            &[w.k as u64, nt as u64, xs as u64],
            (w.k.div_ceil(256), nt, 1),
            256,
        );
        e.set_xa_key(Some(key));
    }
    let tr = rows.div_ceil(tile.ra);
    let splits = (kq == KqFmt::Q8_0)
        .then(|| column_splits(c, rows, w.k, nt))
        .flatten();
    if let Some((chunk, nc)) = splits {
        let (en2, src2) = q_src::splitk_gemm(&entry, &msrc)?;
        let pipeline = product_kernel(c, e, &en2, &src2)?;
        let part = c.a.skpart.clone();
        let cb = (chunk / 32 * 34) as u64;
        e.dispatch(
            &format!("gemm_sk_{}_{}x{}", kq.tag(), rows, w.k),
            &pipeline,
            &[&w.buf, &xa, &xa, &part],
            &[
                chunk as u64,
                nt as u64,
                rows as u64,
                w.rb as u64,
                tr as u64,
                w.k as u64,
                cb,
            ],
            (nt.div_ceil(tile.rt), tr, nc),
            32 * tile.sg,
        );
        let pr = e.pso("q_splitk_reduce")?;
        e.dispatch(
            "splitk_reduce",
            &pr,
            &[&part, out],
            &[rows as u64, nt as u64, nc as u64, act.0, fb(act.1)],
            (rows.div_ceil(256), nt, 1),
            256,
        );
        return Ok(());
    }
    let pipeline = product_kernel(c, e, &entry, &msrc)?;
    e.dispatch(
        &format!("gemm_{}_{}x{}", kq.tag(), rows, w.k),
        &pipeline,
        &[&w.buf, &xa, &xa, out],
        &[w.k as u64, nt as u64, rows as u64, w.rb as u64, tr as u64],
        (nt.div_ceil(tile.rt), tr, 1),
        32 * tile.sg,
    );
    if act.0 != 0 {
        let pa = e.pso("q_act")?;
        e.dispatch(
            "act",
            &pa,
            &[out],
            &[(nt * rows) as u64, fb(act.1)],
            ((nt * rows).div_ceil(256), 1, 1),
            256,
        );
    }
    Ok(())
}

/// The tile of the matrix product of `nt` rows with a weight of `rows` x `columns`.
fn product_tile<W>(c: &Cx<W>, format: KqFmt, rows: usize, columns: usize, nt: usize) -> TopsTile {
    let mut tile = if c.k.tops {
        TopsTile::for_shape(rows, columns)
    } else {
        konyok_quant::cube::kq::sg8_tile(nt)
    };
    if c.k.tops
        && rows <= 1024
        && (format == KqFmt::F32 || columns >= 4096)
        && std::env::var("KONYOK_Q4X_SMALL_RA").map_or(true, |v| v != "0")
    {
        tile.ra = 32;
    }
    if c.st.products && nt <= 32 {
        tile.rt = 32;
    }
    while !columns.is_multiple_of(tile.ks) {
        tile.ks /= 2;
    }
    tile
}

/// The columns of a split and the number of splits, where the product of `nt` rows with an 8-bit
/// weight of `rows` x `columns` goes over the splits at once: weights of few rows and many columns,
/// whose tiles alone leave most of the GPU without work, and every weight of a decode call.
fn column_splits<W>(c: &Cx<W>, rows: usize, columns: usize, nt: usize) -> Option<(usize, usize)> {
    let (split, fewest, most_rows, room) = if c.st.products {
        (SPLIT_COLUMNS, 2, usize::MAX, c.a.skpart.len() / 4)
    } else {
        (1024, 4, 1024, c.k.max_t * PROMPT_SPLIT_VALUES)
    };
    let splits = columns / split;
    (c.k.tops
        && rows <= most_rows
        && columns.is_multiple_of(split)
        && splits >= fewest
        && splits * rows * nt <= room
        && std::env::var("KONYOK_Q4X_NO_SPLITK").map_or(true, |v| v == "0"))
    .then_some((split, splits))
}

/// The pipeline of the matrix product `entry`: the prompt's text, or the kernel that computes it in a
/// decode call ([`half_matmul::twin`]).
fn product_kernel<W>(c: &Cx<W>, e: &mut QEnc<'_>, entry: &str, source: &str) -> Result<Pso> {
    match half_matmul::twin(entry).filter(|_| c.st.products) {
        Some(kernel) => e.pso(kernel),
        None => e.pso_src(entry, source),
    }
}

/// Whether the `nt` rows of a call of several sequences go to `weights` in groups of [`GEMV_T`]
/// ([`q::row_groups`]): there are more, and no kernel reads a weight once for all of them.
pub(crate) fn in_groups<W>(
    c: &Cx<W>,
    e: &QEnc<'_>,
    weights: &[&Wt],
    stride: usize,
    nt: usize,
) -> Result<bool> {
    if !c.st.shared || c.st.products || nt <= GEMV_T {
        return Ok(false);
    }
    let bytes = weights.iter().map(|w| w.rows * w.n_expert * w.rb).sum();
    for w in weights {
        let eight_bit = tmulti(GEMV_T) && w.ty == Q8_0 && w.k.is_multiple_of(32);
        let grouped = rows_entry(e, w, bytes, stride, GEMV_T)?.is_some()
            && rows_entry(e, w, bytes, stride, nt)?.is_none();
        if !eight_bit && !grouped {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The several-row Q8_0 GEMV (`q_gemvt_q8`) of [`mm_act`].
#[allow(clippy::too_many_arguments)]
fn multi_row_q8(
    e: &mut QEnc<'_>,
    w: &Wt,
    x: &B,
    xs: usize,
    out: &B,
    nt: usize,
    rows: usize,
    act: (u64, f32),
) -> Result<()> {
    let p = e.pso(&format!("q_gemvt_q8_{nt}_1"))?;
    e.dispatch(
        &format!("gemvt_q8_{rows}x{}", w.k),
        &p,
        &[&w.buf, &w.buf, x, out, out],
        &[
            w.k as u64,
            rows as u64,
            0,
            w.rb as u64,
            w.rb as u64,
            xs as u64,
            nt as u64,
            act.0,
            fb(act.1),
        ],
        (rows, 1, 1),
        128,
    );
    Ok(())
}

/// The kernel that reads `weight` once for the `nt` rows of a decode call of several sequences
/// ([`gemv_rows`]; `None`: the rows run one by one), when the weights read together hold `bytes`. One
/// sequence keeps the launches of its call.
pub(crate) fn rows_entry(
    e: &QEnc<'_>,
    weight: &Wt,
    bytes: usize,
    stride: usize,
    nt: usize,
) -> Result<Option<&'static str>> {
    if e.e.seqs().len() <= 1 || nt < 2 || bytes < ROWS_MIN_BYTES || !stride.is_multiple_of(4) {
        return Ok(None);
    }
    Ok(gemv_rows::entry(weight.fmt()?, nt))
}

/// Launches kernel `entry` ([`rows_entry`]): `out = w · x` over `nt` rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_once(
    e: &mut QEnc<'_>,
    entry: &str,
    w: &Wt,
    x: &B,
    xs: usize,
    out: &B,
    nt: usize,
    act: (u64, f32),
) -> Result<()> {
    let format = w.fmt()?;
    let rows = w.rows * w.n_expert;
    let pipeline = e.pso(entry)?;
    e.dispatch(
        &format!("gemv_rows_{}_{rows}x{}", format.tag(), w.k),
        &pipeline,
        &[&w.buf, x, out],
        &[
            w.k as u64,
            rows as u64,
            w.rb as u64,
            xs as u64,
            rows as u64,
            act.0,
            fb(act.1),
            nt as u64,
        ],
        (format.tiles(rows), 1, 1),
        format.threads(),
    );
    Ok(())
}

/// The GEMV of [`mm_act`]: one launch that reads the weight once, or one slice per row (`q_gemv_*`).
#[allow(clippy::too_many_arguments)]
fn gemv(
    e: &mut QEnc<'_>,
    w: &Wt,
    f: Fmt,
    x: &B,
    xs: usize,
    out: &B,
    nt: usize,
    rows: usize,
    act: (u64, f32),
) -> Result<()> {
    if let Some(entry) = rows_entry(e, w, rows * w.rb, xs, nt)? {
        return gemv_once(e, entry, w, x, xs, out, nt, act);
    }
    let pipeline = e.pso(&format!("q_gemv_{}", f.tag()))?;
    e.dispatch(
        &format!("gemv_{}_{}x{}", f.tag(), rows, w.k),
        &pipeline,
        &[&w.buf, x, out],
        &[
            w.k as u64,
            rows as u64,
            w.rb as u64,
            xs as u64,
            rows as u64,
            act.0,
            fb(act.1),
        ],
        (f.tiles(rows), 1, nt),
        f.threads(),
    );
    Ok(())
}
