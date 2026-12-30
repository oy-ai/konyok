// SPDX-License-Identifier: Apache-2.0

//! Task F-q-02 (H, T-M;  §3.6; stub from S-q-0): the paired GEMV / GEMM and the
//! prefill up-mix GEMM, `Engine::gemm_upmix` and `Engine::mm2` of
//! `plugins/konyok-model-qwen4exp/src/metal/mod.rs` (`1628–1695` at `4c1df10`, `@m 3278–3424`; the
//! functions of these names on an earlier branch).
//!
//! Replace the two `not_yet` bodies by the moved lines with the substitution table of `mk/q.rs`;
//! `self.mm(e, ..)` inside → `super::q_mm::mm(c, e, ..)`. Accept: `cargo test -p konyok-exec --test
//! mk_q_gdn`, `mk_q_attn`, `mk_q_ple`, `mk_q_hc` (prefill rows).

#![allow(dead_code)]

use super::eight_bit_rows::{self, Product};
use super::q::{self, Cx, F32, GEMV_T, Q8_0, QEnc, from_row, tmulti};
use super::q_mm;
use crate::metal::fmt::Fmt;
use crate::plan::cx::{B, Wt};
use konyok_core::{Error, Result};

/// `Engine::gemm_upmix`: the prefill HC up GEMM with the mix in its epilogue (`w` = `up_il`;
/// `xh`: `xn` holds half rows).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_upmix<W>(
    c: &mut Cx<W>,
    e: &mut QEnc<'_>,
    w: &Wt,
    lo: &B,
    xn: &B,
    cur: &B,
    nt: usize,
    xh: bool,
) -> Result<()> {
    use konyok_quant::cube::tensor_ops::{TopsMode, TopsTile};
    let Fmt::Kq(kq) = w.fmt()? else {
        return Err(Error::Unsupported("upmix format".into()));
    };
    let rows = w.rows;
    let mut tile = TopsTile::for_shape(rows, w.k);
    while !w.k.is_multiple_of(tile.ks) {
        tile.ks /= 2;
    }
    let (entry, msrc) = konyok_quant::cube::kq::gemm_source(tile, TopsMode::Half, &[kq]);
    let tail = "    auto tD = tensor(out, dextents<int32_t, 2>(rows, N), array<int, 2>({1, rows}));\n    cT.store(tD.slice(r0, t0));\n";
    if !msrc.contains(tail) || !tile.ra.is_multiple_of(4) {
        return Err(Error::Internal("upmix: GEMM source shape".into()));
    }
    let (ra, rt, threads) = (tile.ra, tile.rt, 32 * tile.sg);
    let epi = format!(
        "    threadgroup float gtile[{ra} * {rt}];\n    auto tG = tensor((threadgroup float*)gtile, dextents<int32_t, 2>({ra}, {rt}), array<int, 2>({{1, {ra}}}));\n    cT.store(tG);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    const int nn = rows / 4;\n    for (int it = tid; it < ({ra} / 4) * {rt}; it += {threads}) {{\n        const int ii = it % ({ra} / 4), tt = it / ({ra} / 4);\n        const int t = t0 + tt;\n        if (t >= N) {{ continue; }}\n        const int i = r0 / 4 + ii;\n        device const float* xr = inv + (ulong)t * (ulong)rows;\n        float a = 0.f;\n        for (int s = 0; s < 4; s++) {{ a += xr[s * nn + i] * (1.0f / (1.0f + exp(-gtile[tt * {ra} + ii * 4 + s]))); }}\n        out[(ulong)t * nn + i] = a * 0.25f;\n    }}\n"
    );
    let e2 = format!("{entry}_upmix{}", if xh { "_h" } else { "" });
    let mut src = msrc.replacen(&entry, &e2, 1).replace(tail, &epi);
    if xh {
        let r = "        device const float* xr = inv + (ulong)t * (ulong)rows;\n";
        if !src.contains(r) {
            return Err(Error::Internal("upmix: epilogue shape".into()));
        }
        src = src.replace(
            r,
            "        device const half* xr = (device const half*)inv + (ulong)t * (ulong)rows;\n",
        );
    }
    let pso = e.pso_src(&e2, &src)?;
    let xa = c.a.xa.clone();
    let p_half = e.pso("q_to_half")?;
    e.dispatch(
        "to_half",
        &p_half,
        &[lo, &xa],
        &[w.k as u64, nt as u64, w.k as u64],
        (w.k.div_ceil(256), nt, 1),
        256,
    );
    e.set_xa_key(None);
    let tr = rows.div_ceil(ra);
    e.dispatch(
        &format!("gemm_upmix_{}x{}", rows, w.k),
        &pso,
        &[&w.buf, &xa, xn, cur],
        &[w.k as u64, nt as u64, rows as u64, w.rb as u64, tr as u64],
        (nt.div_ceil(rt), tr, 1),
        threads,
    );
    Ok(())
}

/// `Engine::mm2`: `o0 = w0 · x`, `o1 = w1 · x` (one launch when the pair allows it; a launch each when
/// the weights are read once for the rows of several sequences, [`q_mm::rows_entry`]). One sequence
/// keeps the launch of the pair, and the rows of a prompt their matrix products.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mm2<W>(
    c: &mut Cx<W>,
    e: &mut QEnc<'_>,
    w0: &Wt,
    w1: &Wt,
    x: &B,
    xs: usize,
    o0: &B,
    o1: &B,
    nt: usize,
) -> Result<()> {
    let f = w0.fmt()?;
    let (r0, r1) = (w0.rows * w0.n_expert, w1.rows * w1.n_expert);
    if c.st.pick(nt) <= GEMV_T
        && w0.ty == F32
        && w1.ty == F32
        && w0.k == w1.k
        && w0.k.is_multiple_of(4)
        && r0 + r1 <= 4096
    {
        let p = e.pso("q_gemv2_f32ks")?;
        e.dispatch(
            &format!("gemv2_f32ks_{r0}+{r1}x{}", w0.k),
            &p,
            &[&w0.buf, &w1.buf, x, o0, o1],
            &[w0.k as u64, r0 as u64, r1 as u64, xs as u64],
            (r0 + r1, 1, nt),
            256,
        );
        return Ok(());
    }
    if eight_bit_rows::takes(c.st.reads_once(), &[w0, w1], xs, nt) {
        let (first, second) = (
            Product {
                weight: w0,
                out: o0,
            },
            Product {
                weight: w1,
                out: o1,
            },
        );
        return eight_bit_rows::launch(e, &first, Some(&second), x, xs, nt, (0, 0.0));
    }
    if q_mm::in_groups(c, &[w0, w1], xs, nt)? {
        for (first, count) in q::row_groups(nt, GEMV_T) {
            let input = from_row(x, first, xs * 4);
            let (left, right) = (from_row(o0, first, r0 * 4), from_row(o1, first, r1 * 4));
            mm2(c, e, w0, w1, &input, xs, &left, &right, count)?;
        }
        return Ok(());
    }
    if tmulti(nt) && w0.ty == Q8_0 && w1.ty == Q8_0 && w0.k == w1.k && w0.k.is_multiple_of(32) {
        let p = e.pso(&format!("q_gemvt_q8_{nt}_1"))?;
        e.dispatch(
            &format!("gemvt2_q8_{r0}+{r1}x{}", w0.k),
            &p,
            &[&w0.buf, &w1.buf, x, o0, o1],
            &[
                w0.k as u64,
                r0 as u64,
                r1 as u64,
                w0.rb as u64,
                w1.rb as u64,
                xs as u64,
                nt as u64,
                0,
                0,
            ],
            (r0 + r1, 1, 1),
            128,
        );
        return Ok(());
    }
    let bytes = r0 * w0.rb + r1 * w1.rb;
    let once = (
        q_mm::rows_entry(w0, bytes, xs, nt)?,
        q_mm::rows_entry(w1, bytes, xs, nt)?,
    );
    if let (true, (Some(first), Some(second))) = (c.st.reads_once(), once) {
        q_mm::gemv_once(e, first, w0, x, xs, o0, nt, (0, 0.0))?;
        return q_mm::gemv_once(e, second, w1, x, xs, o1, nt, (0, 0.0));
    }
    if c.st.product(nt) > GEMV_T || w1.fmt()? != f || w0.k != w1.k {
        q_mm::mm(c, e, w0, x, xs, o0, nt)?;
        return q_mm::mm(c, e, w1, x, xs, o1, nt);
    }
    let pso = e.pso(&format!("q_gemv2_{}", f.tag()))?;
    let (r0, r1) = (w0.rows * w0.n_expert, w1.rows * w1.n_expert);
    let (t0, t1) = (f.tiles(r0), f.tiles(r1));
    e.dispatch(
        &format!("gemv2_{}_{}+{}x{}", f.tag(), r0, r1, w0.k),
        &pso,
        &[&w0.buf, &w1.buf, x, o0, o1],
        &[
            w0.k as u64,
            r0 as u64,
            r1 as u64,
            w0.rb as u64,
            w1.rb as u64,
            t0 as u64,
            xs as u64,
        ],
        (t0 + t1, 1, nt),
        f.threads(),
    );
    Ok(())
}
