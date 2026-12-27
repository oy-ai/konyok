// SPDX-License-Identifier: Apache-2.0

//! The rest of `Engine::moe_prefill` of the q family: the expert-sorted tiles (`moe_tiles`), the gate/up
//! GEMM-id pair and the down GEMM-id (sources: `q_src`), SwiGLU, the shared expert (`gu_sh` GEMM +
//! `swiglu_cat`, else two GEMMs + `swiglu_f`), the weighted combine. The tile choice comes from
//! `q_moe_pre` in `c.l.tile`. Substitution table: `mk/q.rs`.
//!

use super::q::{Cx, QEnc, buf_key};
use super::q_ffn::{self, MoeTile, MoeW};
use super::shared_matmul::{ExpertGemm, ExpertGrid, env_choice, expert_prefill};
use super::{half_matmul, q, q_mm, q_src, q_sync};
use konyok_core::{Error, Result};
use konyok_quant::cube::kq::KqFmt;
use konyok_quant::cube::moe::gemm_id_source;
use konyok_quant::cube::tensor_ops::{TopsMode, TopsTile};

/// The (entry, source) of an expert GEMM: the matrix-unit one when `tops`, else konyok-quant's
/// simdgroup-matrix one; `tiled`: over the expert-sorted tiles. In a decode call that
/// takes the `products`, the kernel of [`half_matmul`], which has no source.
fn gemm_source(
    tile: TopsTile,
    format: KqFmt,
    pair: bool,
    tops: bool,
    tiled: bool,
    products: bool,
) -> Result<(String, String)> {
    let kernel = if tops {
        q_src::moe_stage(gemm_id_source(tile, TopsMode::Half, format, pair), format)?
    } else {
        q_src::sg8_id(tile, format, pair)?
    };
    let kernel = if tiled {
        q_src::moe_tiled(kernel, pair, tile.rt)?
    } else {
        kernel
    };
    Ok(match half_matmul::twin(&kernel.0).filter(|_| products) {
        Some(entry) => (entry.to_string(), String::new()),
        None => kernel,
    })
}

/// The experts of a prefill call. With streamed experts each expert of the chunk loads once (the buckets
/// say which) and the GEMM-ids read them through the layer's pointer table; without a memory budget they
/// read the banks. The router kernel left `cur` in `a.xa` as halves, so the shared expert's GEMMs do not
/// convert it again: the cache key is seeded as `q_mm::mm` computes it, since a replay of this kernel
/// alone starts without the earlier kernels' registers.
pub(crate) fn emit(c: &mut Cx<MoeW>, e: &mut QEnc<'_>) -> Result<()> {
    if !q_ffn::prefill(c.st.expert_product(c.st.nt)) {
        return Ok(());
    }
    let nt = c.st.nt;
    let experts = expert_prefill!(c, nt);
    let (n, ffs) = (experts.columns, c.hp.n_ff_shexp);
    let (cur, tl) = (c.a.cur.clone(), c.a.tl.clone());
    let l = c.l.clone();
    let MoeTile {
        mut tile,
        gx,
        fg,
        fd,
        tiled,
        mtl_n,
    } =
        c.l.tile
            .ok_or_else(|| Error::Internal("q_moe_tiles: no tile from F-q-17".into()))?;
    if tiled {
        let p_t = e.pso("q_moe_tiles")?;
        e.dispatch(
            "moe_tiles",
            &p_t,
            &[&experts.table, &tl],
            &[experts.experts as u64, tile.rt as u64],
            (1, 1, 1),
            1024,
        );
    }
    let grid = if tiled {
        ExpertGrid::Sorted(mtl_n, &tl)
    } else {
        ExpertGrid::PerExpert(gx)
    };
    let tops = c.k.tops;
    let simdgroup_tile = |rt| TopsTile::new(64, rt, 4, 32, false);
    if !tops {
        tile = simdgroup_tile(tile.rt);
    }
    let kernel = gemm_source(tile, fg, true, tops, tiled, c.st.products)?;
    let ep = q_sync::sync_prefill(c, e)?;
    let bound = |bank| ep.as_ref().unwrap_or(bank);
    let gate_up = ExpertGemm {
        kernel,
        tile,
        format: fg,
        bank: &l.gate_exps,
        weights: [bound(&l.gate_exps.buf), bound(&l.up_exps.buf)],
        grid,
    };
    experts.gate_up(e, &gate_up)?;
    experts.activate_routed(e, "q_swiglu", &[0])?;
    let mut td = experts.down_tile(tile.rt);
    td.ra = 32;
    env_choice(&mut td.ra, "KONYOK_Q4X_MOED_RA", &[32, 64, 128]);
    env_choice(&mut td.sg, "KONYOK_Q4X_MOED_SG", &[2, 4, 8]);
    if !tops {
        td = simdgroup_tile(td.rt);
    }
    let down = ExpertGemm {
        kernel: gemm_source(td, fd, false, tops, tiled, c.st.products)?,
        tile: td,
        format: fd,
        bank: &l.down_exps,
        weights: [bound(&l.down_exps.buf); 2],
        grid,
    };
    experts.down(e, &down)?;
    let key = (buf_key(&cur), cur.0.off as usize, n, nt, n);
    let routed_half = c.st.pick(nt) > q::GEMV_T;
    e.set_xa_key(routed_half.then_some(key));
    if let Some(gu) = &l.gu_sh {
        let gub = c.a.gate.clone();
        q_mm::mm(c, e, gu, &cur, n, &gub, nt)?;
        let pc = e.pso("q_swiglu_cat")?;
        e.dispatch(
            "swiglu_cat",
            &pc,
            &[&gub, &experts.shared_mid],
            &[ffs as u64, (nt * ffs) as u64],
            ((nt * ffs).div_ceil(256), 1, 1),
            256,
        );
    } else {
        q_mm::mm(c, e, &l.gate_sh, &cur, n, &experts.shared_gate, nt)?;
        q_mm::mm(c, e, &l.up_sh, &cur, n, &experts.shared_up, nt)?;
        experts.activate_shared(e, "q_swiglu", ffs, &[1])?;
    }
    let sh_out = c.a.gate.clone();
    q_mm::mm(c, e, &l.down_sh, &experts.shared_mid, ffs, &sh_out, nt)?;
    let tail = [&c.a.wts, &sh_out, &c.a.sgate, &c.a.bo];
    experts.combine(e, "q_combine", &tail)
}
