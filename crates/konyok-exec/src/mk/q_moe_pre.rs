// SPDX-License-Identifier: Apache-2.0

//! The head of `Engine::moe_prefill` of the q family: the expert bucketing (`moe_map`), the gathered
//! half rows (`gather_half`), the tile choice (`TopsTile`, the `KONYOK_Q4X_MOE_*` env reads), `gx`, the
//! expert formats, `tiled`, `mtl_n`. It ends by storing the locals `q_moe_tiles` reads in `c.l.tile`.
//! Substitution table: `mk/q.rs`. Accept: `cargo test -p konyok-exec --test mk_q_ffn` (prefill calls of
//! `q4-t8`, `q38-t8`).

use super::q::{Cx, QEnc};
use super::q_ffn::{self, MoeTile, MoeW};
use super::shared_matmul::{env_choice, env_count, expert_formats, expert_prefill};
use konyok_core::Result;

/// Buckets the routed rows and picks the GEMM tile: 32-row weight tiles (faster than 64-row ones) unless
/// `KONYOK_Q4X_MOE_RA` says otherwise, walked as expert-sorted tiles unless `KONYOK_Q4X_MOE_TILES=0` asks
/// for the per-expert grid of `gx` token tiles.
pub(crate) fn emit(c: &mut Cx<MoeW>, e: &mut QEnc<'_>) -> Result<()> {
    if !q_ffn::prefill(c.st.expert_product(c.st.nt)) {
        return Ok(());
    }
    let experts = expert_prefill!(c, c.st.nt);
    experts.bucket(e, "q_gather_half", &c.a.cur, &c.a.ids)?;
    let mut tile = experts.pair_tile();
    tile.ra = 32;
    env_choice(&mut tile.rt, "KONYOK_Q4X_MOE_RT", &[16, 32, 64, 128]);
    env_choice(&mut tile.ra, "KONYOK_Q4X_MOE_RA", &[32, 64, 128]);
    env_choice(&mut tile.sg, "KONYOK_Q4X_MOE_SG", &[2, 4, 8]);
    env_choice(&mut tile.ks, "KONYOK_Q4X_MOE_KS", &[32, 64, 128]);
    if std::env::var("KONYOK_Q4X_MOE_DB").is_ok_and(|v| v != "0") {
        tile.db = true;
    }
    let per_expert = env_count("KONYOK_Q4X_MOE_GX").unwrap_or_else(|| experts.token_tiles(tile));
    let (gate_format, down_format) = expert_formats(&c.l.gate_exps, &c.l.down_exps)?;
    let tiled =
        std::env::var("KONYOK_Q4X_MOE_TILES").map_or(true, |v| v != "0") && experts.experts <= 1024;
    c.l.tile = Some(MoeTile {
        tile,
        gx: per_expert,
        fg: gate_format,
        fd: down_format,
        tiled,
        mtl_n: experts.batch().div_ceil(tile.rt) + experts.experts,
    });
    Ok(())
}
