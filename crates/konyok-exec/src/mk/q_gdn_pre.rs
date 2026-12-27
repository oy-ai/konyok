// SPDX-License-Identifier: Apache-2.0

//! Task F-q-09 (H, T-M;  §3.6; stub from S-q-3): `Engine::gdn` up to the end of its prefill branch: the `qkv` / `gate` GEMVs, the prefill conv, recurrence and gated norm, `ssm_out`, the tap (`plugins/konyok-model-qwen4exp/src/
//! metal/mod.rs` `1828–1872` (`@m 3724–3800`) at `4c1df10`; the function of this name on an earlier branch).
//!
//! Replace the `not_yet` body by the moved lines with the substitution table of `mk/q.rs` and the
//! fragment header of `mk/q_gdn.rs`. Accept: `cargo test -p konyok-exec --test mk_q_gdn -- f_q_09`.

use super::q::{Cx, Mixer, QEnc, fb};
use super::q_gdn::GdnK;
use super::{q_mm, q_mm2};
use konyok_core::{Error, Result};

pub(crate) fn emit(c: &mut Cx<GdnK>, e: &mut QEnc<'_>) -> Result<()> {
    let Mixer::Gdn {
        qkv,
        gate,
        beta_alpha,
        conv,
        dt,
        a,
        norm,
        out,
        ..
    } = c.l.mixer.clone()
    else {
        return Err(Error::Internal("q_gdn: not a gdn mixer".into()));
    };
    let il = c.l.il;
    let nt = c.st.nt;
    let hp = &c.hp;
    let (n, ch, hk, hv, s, eps) = (
        hp.n_embd,
        hp.conv_ch(),
        hp.ssm_groups,
        hp.ssm_vheads,
        hp.ssm_state,
        hp.eps,
    );
    let ac = &c.a;
    let (cur, qkvb, z, _, _, gy, bo) = (
        ac.cur.clone(),
        ac.qkv.clone(),
        ac.z.clone(),
        ac.beta.clone(),
        ac.alpha.clone(),
        ac.gy.clone(),
        ac.bo.clone(),
    );
    if !c.l.lifted {
        q_mm2::mm2(c, e, &qkv, &gate, &cur, n, &qkvb, &z, nt)?;
    }
    if c.l.prefill {
        let (abc, co, go) = (c.a.abc.clone(), c.a.conv_out.clone(), c.a.go.clone());
        match &beta_alpha {
            Some(w) => q_mm::mm(c, e, w, &cur, n, &abc, nt)?,
            None => return Err(Error::Unsupported("GDN beta/alpha not F32".into())),
        }
        let (sa, sb) = c.s.conv.clone();
        let (st_in, st_out) = if e.flip() { (sb, sa) } else { (sa, sb) };
        let ssm = c.s.ssm.clone();
        if std::env::var("KONYOK_Q4X_GDN_SEQ1").is_ok_and(|v| v != "0") {
            let p = e.pso("q_gdn_conv_p")?;
            e.dispatch(
                "gdn_conv_p",
                &p,
                &[&qkvb, &st_in, &st_out, &conv, &co],
                &[ch as u64, nt as u64, ch as u64],
                (ch.div_ceil(256), nt, 1),
                256,
            );
            let p = e.pso("q_gdn_seq")?;
            e.dispatch(
                "gdn_seq",
                &p,
                &[&co, &abc, &dt, &a, &ssm, &go],
                &[
                    nt as u64,
                    hk as u64,
                    hv as u64,
                    ch as u64,
                    fb(eps),
                    (2 * hv) as u64,
                ],
                (s / 4, hv, 1),
                128,
            );
        } else {
            let gbb = c.a.gb.clone();
            let p = e.pso("q_gdn_conv_n")?;
            e.dispatch(
                "gdn_conv_n",
                &p,
                &[&qkvb, &st_in, &st_out, &conv, &co, &abc, &dt, &a, &gbb],
                &[
                    ch as u64,
                    nt as u64,
                    ch as u64,
                    hk as u64,
                    hv as u64,
                    fb(eps),
                ],
                (2 * hk + hv, nt, 1),
                128,
            );
            if std::env::var("KONYOK_Q4X_GDN_SEQ2").is_ok_and(|v| v != "0") || s != 128 {
                let p = e.pso("q_gdn_seq2")?;
                e.dispatch(
                    "gdn_seq2",
                    &p,
                    &[&co, &gbb, &ssm, &go],
                    &[nt as u64, hk as u64, hv as u64, ch as u64],
                    (s / 8, hv, 1),
                    128,
                );
            } else {
                let ck = c.a.gck.clone();
                let p = e.pso("q_gdn_chunk_a")?;
                e.dispatch(
                    "gdn_cka",
                    &p,
                    &[&co, &gbb, &ck],
                    &[nt as u64, hk as u64, hv as u64, ch as u64],
                    (nt.div_ceil(64), hv, 1),
                    256,
                );
                let r = std::env::var("KONYOK_Q4X_GDN_R")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|v| [16, 32].contains(v))
                    .unwrap_or(32);
                let p = e.pso(&format!("q_gdn_chunk_b{r}"))?;
                e.dispatch(
                    "gdn_ckb",
                    &p,
                    &[&ck, &ssm, &go, &co],
                    &[nt as u64, hk as u64, hv as u64, ch as u64],
                    (s / r, hv, 1),
                    256,
                );
            }
        }
        let p = e.pso("q_gnorm")?;
        e.dispatch(
            "gnorm",
            &p,
            &[&go, &z, &norm, &gy],
            &[hv as u64, (hv * s) as u64, fb(eps)],
            (hv, nt, 1),
            128,
        );
        q_mm::mm(c, e, &out, &gy, hv * s, &bo, nt)?;
        e.tap("linear_attn_out", il as i32, &bo, n, nt.min(c.k.tap_rows))?;
        return Ok(());
    }
    Ok(())
}

/// The `qkv` / `gate` projections over the call's rows (the lifted decode of [`super::q_gdn`]).
pub(crate) fn proj(c: &mut Cx<GdnK>, e: &mut QEnc<'_>) -> Result<()> {
    let Mixer::Gdn { qkv, gate, .. } = c.l.mixer.clone() else {
        return Err(Error::Internal("q_gdn: not a gdn mixer".into()));
    };
    let (cur, channels, gates) = (c.a.cur.clone(), c.a.qkv.clone(), c.a.z.clone());
    let (embed, rows) = (c.hp.n_embd, c.st.nt);
    q_mm2::mm2(c, e, &qkv, &gate, &cur, embed, &channels, &gates, rows)
}
