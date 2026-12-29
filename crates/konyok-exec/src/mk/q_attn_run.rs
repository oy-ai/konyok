// SPDX-License-Identifier: Apache-2.0

//! Task F-q-13 (H, T-M;  §3.6; stub from S-q-4): `Engine::attn_x` after the indexer: the attention variants (flash, split-key, plain), `wo`, the tap (`plugins/konyok-model-qwen4exp/src/
//! metal/mod.rs` `1957–1989` (`@m 4111–4197`) at `4c1df10`; the function of this name on an earlier branch).
//!
//! Replace the `not_yet` body by the moved lines with the substitution table of `mk/q.rs` and the
//! fragment header of `mk/q_attn.rs`. Accept: `cargo test -p konyok-exec --test mk_q_attn -- f_q_13`.
//!
//! Locals of the moved lines, bound at the top of `emit`: the fragment header of `mk/q_attn.rs`
//! (`Mixer::Attn`'s `o` / `idx`, `il`, `(nt, pos0)`, `kv_only`, `hp = &c.hp`, `ac = &c.a`), then
//! `(n, nh, nkv, hd)`, the scratch the engine's header bound (`qf`, `qb`, `ao`, `bo`, `qh`) and
//! `kc` / `vc` — the rest of the engine's header the cited lines do not read. `scale`, `kp` and
//! `nmax` are the indexer block's (F-q-12's lines); `selected` is recomputed here, as F-q-12's header
//! notes: `idx.is_some()`, `(pos0 + nt) / kp > hp.idx_topk / kp` and `KONYOK_Q4X_NO_QSA` unset.
//! The FA section is the an earlier branch function's (`@m 4104–4130`): `c.k.tops` picks the Metal 4
//! tensor-op `attn_fa` (its own library) over the Metal 3 `attn_fa_sg`. `msl::attn_fa_src` was
//! not moved: the FA kernels are their own library, assembled here from the `q_base:53` (HELPERS)
//! and `q_attn_fa:2054` parts as the old wrapper formatted them. Where the rows attend to selected
//! pools, [`attn_lists`] reads those pools only.

use super::q::{self, Cx, Hp, Mixer, QEnc};
use super::attn_lists;
use super::q_attn::AttnK;
use super::q_mm;
use crate::plan::{LibFmts, MslRegistry};
use konyok_core::{Error, Result};

/// Keys per split of a decode row's attention.
pub(crate) const SPLIT_KEYS: usize = 256;

/// Whether a sequence of `known` positions attends to the indexer's selection of key pools
/// (`indexed`: the layer has an indexer), not to every key.
pub(crate) fn selects(hp: &Hp, indexed: bool, known: usize) -> bool {
    let pool = hp.kpool.max(1);
    indexed
        && known / pool > hp.idx_topk / pool
        && std::env::var("KONYOK_Q4X_NO_QSA").map_or(true, |v| v == "0")
}

/// The key splits of `rows` decode rows of a sequence of `known` positions (1: the whole-row
/// kernel [`whole_entry`]).
pub(crate) fn splits(c: &Cx<AttnK>, rows: usize, known: usize) -> usize {
    let splits = known.div_ceil(SPLIT_KEYS);
    let partials = c.hp.n_head * rows * splits * (c.hp.head_dim + 2) * 4;
    if splits >= 2
        && partials <= c.a.apart.len()
        && std::env::var("KONYOK_Q4X_NO_ASPLIT").map_or(true, |v| v == "0")
    {
        splits
    } else {
        1
    }
}

/// The kernel of a decode row's attention over all its keys at once.
pub(crate) fn whole_entry() -> &'static str {
    if std::env::var("KONYOK_Q4X_ATTN2").is_ok_and(|v| v != "0") {
        "q_attn2"
    } else {
        "q_attn"
    }
}

pub(crate) fn emit(c: &mut Cx<AttnK>, e: &mut QEnc<'_>) -> Result<()> {
    let Mixer::Attn { o, idx, .. } = c.l.mixer.clone() else {
        return Err(Error::Internal(
            "q_attn: the layer's mixer is not Attn".into(),
        ));
    };
    let il = c.l.il;
    let (nt, pos0) = (c.st.nt, c.st.pos0);
    let kv_only = super::q_mtp::fills(&mut *e.e);
    let hp = &c.hp;
    let ac = &c.a;
    let (n, nh, nkv, hd) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim);
    let (qf, qb, ao, bo, qh) = (
        ac.qf.clone(),
        ac.q.clone(),
        ac.ao.clone(),
        ac.bo.clone(),
        ac.qh.clone(),
    );
    let (kc, vc) = (c.s.kc.clone(), c.s.vc.clone());
    let scale = 1.0f32 / (hd as f32).sqrt();
    let (kp, nmax) = (hp.kpool.max(1), c.k.max_ctx / hp.kpool.max(1) + 1);
    let selected = selects(hp, idx.is_some(), pos0 + nt);
    if kv_only {
        return Ok(());
    }
    let keep = ac.keep.clone();
    let many = c.st.pick(nt) > q::GEMV_T
        && hd == 256
        && std::env::var("KONYOK_Q4X_NO_FA").map_or(true, |v| v == "0");
    let listed = selected
        && if many {
            attn_lists::emit(c, e)?
        } else {
            attn_lists::emit_split(c, e)?
        };
    if listed {
    } else if many {
        let info = [
            nt as u64,
            nh as u64,
            nkv as u64,
            pos0 as u64,
            q::fb(scale),
            u64::from(selected),
            kp as u64,
            nmax as u64,
            u64::from(std::env::var("KONYOK_Q4X_FA_PLO").is_ok_and(|v| v != "0")),
        ];
        if c.k.tops {
            let fa = match std::env::var("KONYOK_Q4X_FA").ok().as_deref() {
                Some("1") => "q_attn_fa",
                Some("32") => "q_attn_fa2_32",
                _ => "q_attn_fa2_64",
            };
            let fa_src = format!(
                "#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\nusing namespace mpp::tensor_ops;\n{}\n{}",
                MslRegistry::require("q_base:53")?.src(&LibFmts::default()),
                MslRegistry::require("q_attn_fa:2054")?.src(&LibFmts::default()),
            );
            let p = e.pso_src(fa, &fa_src)?;
            e.dispatch(
                "attn_fa",
                &p,
                &[&qh, &kc, &vc, &qf, &ao, &keep],
                &info,
                (nt.div_ceil(64), nh, 1),
                256,
            );
        } else {
            let p = e.pso("q_attn_fa_sg")?;
            e.dispatch(
                "attn_fa_sg",
                &p,
                &[&qh, &kc, &vc, &qf, &ao, &keep],
                &info,
                (nt.div_ceil(32), nh, 1),
                256,
            );
        }
    } else {
        let nz = splits(c, nt, pos0 + nt);
        if nz >= 2 {
            let part = ac.apart.clone();
            let p = e.pso("q_attn_split")?;
            e.dispatch(
                "attn_split",
                &p,
                &[&qb, &kc, &vc, &part, &keep],
                &[
                    nh as u64,
                    nkv as u64,
                    pos0 as u64,
                    q::fb(scale),
                    u64::from(selected),
                    kp as u64,
                    nmax as u64,
                    SPLIT_KEYS as u64,
                    nz as u64,
                ],
                (nh, nt, nz),
                256,
            );
            let p = e.pso("q_attn_comb")?;
            e.dispatch(
                "attn_comb",
                &p,
                &[&part, &qf, &ao],
                &[nh as u64, nz as u64],
                (nh, nt, 1),
                256,
            );
            if !c.l.lifted {
                q_mm::mm(c, e, &o, &ao, nh * hd, &bo, nt)?;
                e.tap("attn_output", il as i32, &bo, n, nt.min(c.k.tap_rows))?;
            }
            return Ok(());
        }
        let p = e.pso(whole_entry())?;
        e.dispatch(
            "attn",
            &p,
            &[&qb, &kc, &vc, &qf, &ao, &keep],
            &[
                nh as u64,
                nkv as u64,
                pos0 as u64,
                q::fb(scale),
                u64::from(selected),
                kp as u64,
                nmax as u64,
            ],
            (nh, nt, 1),
            256,
        );
    }
    if c.l.lifted {
        return Ok(());
    }
    q_mm::mm(c, e, &o, &ao, nh * hd, &bo, nt)?;
    e.tap("attn_output", il as i32, &bo, n, nt.min(c.k.tap_rows))?;
    Ok(())
}
