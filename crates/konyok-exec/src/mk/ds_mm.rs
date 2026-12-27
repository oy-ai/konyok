// SPDX-License-Identifier: Apache-2.0

//! The ds matmul helpers: `gemv`, `mm` and `mm_grouped` of the engine (`ds:metal/mod.rs`). Every ds
//! kernel calls them through the substitution table of `mk/ds.rs` (`self.gemv(e,` → `ds_mm::gemv(c, e,`,
//! `self.mm(e,` → `ds_mm::mm(c, e,`, `self.mm_grouped(e,` → `ds_mm::mm_grouped(c, e,`). The launches
//! themselves are in `mk/shared_matmul.rs`. A kernel that calls them declares `c.a.xa` (scratch `xa`)
//! when it may run the GEMM path.
//!

use super::ds::{Cx, DsEnc, GEMV_T, Src, unset};
use super::shared_matmul::{HalfGemm, Operands, fitted_tile, to_half};
use crate::metal::fmt::Fmt;
use crate::plan::cx::{B, Wt};
use konyok_core::{Error, Result};
use konyok_quant::cube::kq::{KqFmt, gemm_source};
use konyok_quant::cube::tensor_ops::TopsMode;

/// `Engine::gemv`: several Q8_0 tokens read the weights once per [`GEMV_T`] tokens at most.
#[allow(clippy::too_many_arguments)]
pub fn gemv<P, W, S>(
    c: &mut Cx<P, W, S>,
    e: &mut DsEnc<'_>,
    w: &Wt,
    x: &B,
    xs: usize,
    out: &B,
    os: usize,
    t: usize,
    grp: (usize, usize),
) -> Result<()> {
    let f = w.fmt()?;
    let operands = Operands {
        weight: w,
        input: x,
        input_stride: xs,
        output: out,
        group: grp,
    };
    if t <= 1 || !c.k.gemvt || f != Fmt::Kq(KqFmt::Q8_0) {
        return operands.gemv_tokens(e, f, os, t);
    }
    for done in (0..t).step_by(GEMV_T) {
        let tokens = (t - done).min(GEMV_T);
        let rest = Operands {
            input: &x.at(done * xs * 4, x.len() - done * xs * 4),
            output: &out.at(done * os * 4, out.len() - done * os * 4),
            ..operands
        };
        if tokens == 1 {
            rest.gemv_tokens(e, f, os, 1)?;
        } else {
            rest.gemv(
                e,
                (
                    &format!("ds_gemvt_q8_{tokens}"),
                    &format!("gemvt{tokens}_q8"),
                ),
                os,
                (f.tiles(w.rows * w.n_expert), 1, 1),
                f.threads(),
            )?;
        }
    }
    Ok(())
}

/// `Engine::mm`: `out = W · x` for `nt` rows: the GEMV up to `GEMV_T` rows
/// (and for BF16), else half activations into konyok-quant's matrix-unit GEMM. A BF16 weight takes the
/// F32 staging path with a BF16 decoder patched in; a grouped weight runs one GEMM per group, output
/// group-major `[group][nt][rows]`.
#[allow(clippy::too_many_arguments)]
pub fn mm<P, W, S>(
    c: &mut Cx<P, W, S>,
    e: &mut DsEnc<'_>,
    w: &Wt,
    x: &B,
    src: Src,
    out: &B,
    os: usize,
    nt: usize,
) -> Result<()> {
    let f = w.fmt()?;
    let bf16 = f == Fmt::Bf16 && nt > GEMV_T && w.k.is_multiple_of(32);
    let kq = match f {
        Fmt::Kq(k) if nt > GEMV_T => k,
        Fmt::Bf16 if bf16 => KqFmt::F32,
        _ => {
            let Src::Rows { xs, grp } = src else {
                return Err(Error::Internal("GEMV on a group-major input".into()));
            };
            return gemv(c, e, w, x, xs, out, os, nt, grp);
        }
    };
    let rows = w.rows * w.n_expert;
    let xa = c.a.xa.clone();
    if xa == unset() {
        return Err(Error::Internal(
            "a GEMM whose kernel declared no xa scratch".into(),
        ));
    }
    let p_half = e.pso("ds_to_half")?;
    let tile = fitted_tile(rows, w.k);
    let (mut entry, mut source) = gemm_source(tile, TopsMode::Half, &[kq]);
    if bf16 {
        let e2 = format!("{entry}_bf16");
        source = source.replacen(&entry, &e2, 1).replace("dq16_f32(wr, k0, v)", "dq16_bf16(wr, k0, v)").replacen(
            "using namespace mpp::tensor_ops;",
            "static inline void dq16_bf16(device const uchar* w, int k0, thread float* v) {\n    device const ushort* p = (device const ushort*)w + k0;\n    for (int i = 0; i < 16; i++) { v[i] = as_type<float>((uint)p[i] << 16); }\n}\nusing namespace mpp::tensor_ops;",
            1,
        );
        entry = e2;
    }
    let gemm = HalfGemm {
        tile,
        format: kq,
        pipeline: e.pso_src(&entry, &source)?,
    };
    let mut run =
        |weight: &B, group_rows: usize, columns: usize, output: &B, layout: [usize; 4]| {
            to_half(e, &p_half, (x, &xa), (columns, nt), layout);
            gemm.launch(e, weight, (group_rows, columns, w.rb), (&xa, output), nt);
        };
    match src {
        Src::Rows { xs, grp: (0, _) } => {
            if os != rows {
                return Err(Error::Internal(format!(
                    "GEMM out stride {os} != rows {rows}"
                )));
            }
            run(&w.buf, rows, w.k, out, [0, xs, 0, 0]);
        }
        Src::Rows { xs, grp: (gr, gk) } => {
            for g in 0..rows / gr {
                let wb = w.buf.at(g * gr * w.rb, gr * w.rb);
                let o = out.at(g * nt * gr * 4, nt * gr * 4);
                run(&wb, gr, gk, &o, [1, xs, gk, g]);
            }
        }
        Src::GroupMajor { gk } => run(&w.buf, rows, w.k, out, [2, 0, gk, 0]),
    }
    Ok(())
}

/// `Engine::mm_grouped`: wo_a in prefill, the head groups (`gr` rows, `gk` values each) as one GEMM.
#[allow(clippy::too_many_arguments)]
pub fn mm_grouped<P, W, S>(
    c: &mut Cx<P, W, S>,
    e: &mut DsEnc<'_>,
    w: &Wt,
    x: &B,
    xs: usize,
    gr: usize,
    gk: usize,
    out: &B,
    nt: usize,
) -> Result<()> {
    let Fmt::Kq(kq) = w.fmt()? else {
        return Err(Error::Unsupported("grouped GEMM format".into()));
    };
    let operands = Operands {
        weight: w,
        input: x,
        input_stride: xs,
        output: out,
        group: (gr, gk),
    };
    let tile = fitted_tile(w.rows * w.n_expert, gk);
    operands.grouped_half_gemm(e, (tile, kq), gk, &c.a.xa, nt)
}
