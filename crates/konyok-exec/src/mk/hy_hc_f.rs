// SPDX-License-Identifier: Apache-2.0

//! Fragment F-hy-03 (T-M, stub of seam S-hy-1): `post_dots` and `hc_mix` ←
//! `hy:metal.rs` `865–900` (the functions of those names on the base), and the calls of
//! `forward_chunk` ← `1114–1129`: [`dots`] = `post_dots(&mut e, None, &l0.0, l0.3, 2 * hc, nt)`
//! (kernel `hy_hc_dots`, `c.l.hc`), [`mix`] = `hc_mix(&mut e, &x, &part, &l.hc_attn | hc_ffn,
//! &l.attn_norm | ffn_norm, &cur, &ssp, nt, false)` (`c.l.hc`, `c.l.nw`), [`post`] =
//! `post_dots(&mut e, Some(&aout | &ffo), &fnw, rb, nm, nt)` (kernel `hy_hc_post`: `c.l.out`,
//! `c.l.fnw`, `c.l.rb`, `c.l.nm`). Substitutions: `mk/hy.rs`. Accept:
//! `cargo test -p konyok-exec --test mk_hy_hc_f`.

#![allow(dead_code, clippy::too_many_arguments)]

use super::hy::{Cx, HyEnc, fb};
use super::hy_hc::{HcFn, HcW, PostW};
use crate::plan::B;
use konyok_core::Result;

/// `hy:metal.rs` `post_dots`: `x += c · post` (when `c`) and the next mix's partial dots.
pub(crate) fn post_dots<W, S>(
    c: &mut Cx<W, S>,
    e: &mut HyEnc<'_>,
    cb: Option<&B>,
    fnw: &B,
    rb: usize,
    nm: usize,
    nt: usize,
) -> Result<()> {
    let hp = &c.hp;
    let p = e.pso("hy_hc_post_dots")?;
    let (x, post, part) = (c.a.x.clone(), c.a.post.clone(), c.a.part.clone());
    let cbuf = cb.unwrap_or(&x);
    e.dispatch(
        if cb.is_some() {
            "hc_post_dots"
        } else {
            "hc_dots"
        },
        &p,
        &[&x, cbuf, &post, fnw, &part],
        &[
            hp.n_embd as u64,
            hp.hc as u64,
            nm as u64,
            rb as u64,
            u64::from(cb.is_none()),
        ],
        (hp.n_embd.div_ceil(256), nt, 1),
        256,
    );
    Ok(())
}

/// `hy:metal.rs` `hc_mix`: the iHC pre from the partials, then `hc_norm`.
pub(crate) fn hc_mix<W, S>(
    c: &mut Cx<W, S>,
    e: &mut HyEnc<'_>,
    x: &B,
    part: &B,
    w: &HcFn,
    nw: &B,
    cur: &B,
    ssp: &B,
    nt: usize,
    head: bool,
) -> Result<()> {
    let hp = &c.hp;
    let (n, np) = (hp.n_embd, hp.n_embd.div_ceil(256));
    let nm = if head { hp.hc } else { 2 * hp.hc };
    let post = c.a.post.clone();
    let p = e.pso("hy_hc_mix")?;
    e.dispatch(
        if head { "hc_head" } else { "hc_mix" },
        &p,
        &[x, part, &w.1, &w.2, cur, &post, ssp],
        &[
            n as u64,
            hp.hc as u64,
            nm as u64,
            np as u64,
            fb(hp.eps),
            fb(hp.hc_eps),
            fb(hp.hc_mag),
            u64::from(head),
        ],
        (np, nt, 1),
        256,
    );
    let p = e.pso("hy_hc_norm")?;
    e.dispatch(
        "hc_norm",
        &p,
        &[cur, ssp, nw],
        &[n as u64, np as u64, fb(hp.eps)],
        (np, nt, 1),
        256,
    );
    Ok(())
}

/// The first layer's dots after `embed`.
pub(crate) fn dots(c: &mut Cx<HcW, ()>, e: &mut HyEnc<'_>) -> Result<()> {
    let (fnw, rb, nm, nt) = (c.l.hc.0.clone(), c.l.hc.3, 2 * c.hp.hc, c.nt);
    post_dots(c, e, None, &fnw, rb, nm, nt)
}

/// A layer's mix (attention or FFN side).
pub(crate) fn mix(c: &mut Cx<HcW, ()>, e: &mut HyEnc<'_>) -> Result<()> {
    let (x, part, cur, ssp) = (
        c.a.x.clone(),
        c.a.part.clone(),
        c.a.cur.clone(),
        c.a.ssp.clone(),
    );
    let (w, nw, nt) = (c.l.hc.clone(), c.l.nw.clone(), c.nt);
    hc_mix(c, e, &x, &part, &w, &nw, &cur, &ssp, nt, false)
}

/// A block's `hc_post` with the next mix's dots.
pub(crate) fn post(c: &mut Cx<PostW, ()>, e: &mut HyEnc<'_>) -> Result<()> {
    let (out, fnw, rb, nm, nt) = (c.l.out.clone(), c.l.fnw.clone(), c.l.rb, c.l.nm, c.nt);
    post_dots(c, e, Some(&out), &fnw, rb, nm, nt)
}
