// SPDX-License-Identifier: Apache-2.0

//! Task F-q-16 (H, T-M;  §3.6; from S-q-6): the decode experts of `Engine::moe`
//! (`2139–2167` at `4c1df10`, `@m 4606–4669`): the experts' and the shared expert's gate/up pair
//! (`glu2`) and their down projections with the weighted combine (`down`), through the layer's
//! pointer table when it is streamed (`ep`: S-q-10 `q_sync::ep`, after the seam's `sync`
//! fragment; `_ep` kernel variants). Guard: not on the prefill branch ([`q_ffn::prefill`]). The
//! `ffn_out` tap is the seam's epilogue. Accept: `cargo test -p konyok-exec --test mk_q_ffn_seam`.

use super::q::{Cx, QEnc};
use super::q_ffn::{self, MoeW};
use super::{down_rows, experts_by_two, gemv_rows, q, q_sync, swiglu_rows};
use crate::metal::fmt::NSG;
use konyok_core::Result;

/// The shared expert's output products of a call of `nt` rows, its weights read once for all of them.
fn project_shared(c: &Cx<MoeW>, e: &mut QEnc<'_>, nt: usize) -> Result<()> {
    let (n, ffs) = (c.hp.n_embd, c.hp.n_ff_shexp);
    let weight = &c.l.down_sh;
    let format = weight.fmt()?;
    let p = e.pso(gemv_rows::EIGHT_BIT_TILES)?;
    e.dispatch(
        &format!("gemv_rows_{}_{n}x{ffs}", format.tag()),
        &p,
        &[&weight.buf, &c.a.smid, &c.a.bo],
        &[
            ffs as u64,
            n as u64,
            weight.rb as u64,
            ffs as u64,
            n as u64,
            0,
            0,
            nt as u64,
        ],
        (n.div_ceil(format.nr() * NSG), 1, 1),
        32 * NSG,
    );
    Ok(())
}

/// The kernels of [`by_expert`] for the formats of a layer's experts: the gate and up products, then
/// the output products and their tiles.
type ByExpert = (&'static str, &'static str, down_rows::Pick);

/// The decode experts with two rows of an expert at once ([`experts_by_two`]): the bits of the
/// launches by row. `info`: the words of [`swiglu_rows`].
fn by_expert(
    c: &Cx<MoeW>,
    e: &mut QEnc<'_>,
    (gate, project, pick): ByExpert,
    info: &[u64],
) -> Result<()> {
    let (nt, l, a) = (c.st.nt, &c.l, &c.a);
    let (n, k, ff) = (c.hp.n_embd, c.hp.n_used, c.hp.n_ff_exp);
    let height = l.gate_exps.fmt()?.nr().min(l.gate_sh.fmt()?.nr());
    let pairs = nt * k;
    let p = e.pso(experts_by_two::COUPLE)?;
    e.dispatch(
        "couple_pairs",
        &p,
        &[&a.ids, &a.xrows],
        &[pairs as u64],
        (pairs.div_ceil(256), 1, 1),
        256,
    );
    let p = e.pso(gate)?;
    e.dispatch(
        &format!("glu2_two_{}", l.gate_exps.fmt()?.tag()),
        &p,
        &[
            &l.gate_exps.buf,
            &l.up_exps.buf,
            &a.cur,
            &a.ids,
            &a.xrows,
            &a.mid,
            &l.gate_sh.buf,
            &l.up_sh.buf,
            &a.smid,
        ],
        info,
        (ff.div_ceil(height * NSG), 1, 1 + pairs),
        32 * NSG,
    );
    project_shared(c, e, nt)?;
    let p = e.pso(project)?;
    e.dispatch(
        &format!("down_two_{}", l.down_exps.fmt()?.tag()),
        &p,
        &[&l.down_exps.buf, &a.mid, &a.ids, &a.xrows, &a.yg],
        &[
            ff as u64,
            n as u64,
            l.down_exps.rb as u64,
            l.down_exps.stride(),
        ],
        (n.div_ceil(pick.lines * NSG), 1, pairs),
        32 * NSG,
    );
    let p = e.pso(experts_by_two::ADD)?;
    e.dispatch(
        "add_experts",
        &p,
        &[&a.yg, &a.wts, &a.sgate, &a.bo],
        &[n as u64, k as u64],
        (n.div_ceil(256), nt, 1),
        256,
    );
    Ok(())
}

pub(crate) fn emit(c: &mut Cx<MoeW>, e: &mut QEnc<'_>) -> Result<()> {
    let nt = c.st.nt;
    if q_ffn::prefill(c.st.expert_product(nt)) {
        return Ok(());
    }
    let hp = &c.hp;
    let (n, k, ff, ffs) = (hp.n_embd, hp.n_used, hp.n_ff_exp, hp.n_ff_shexp);
    let a = &c.a;
    let (cur, sgate, ids, wts, mid, smid, bo) = (
        a.cur.clone(),
        a.sgate.clone(),
        a.ids.clone(),
        a.wts.clone(),
        a.mid.clone(),
        a.smid.clone(),
        a.bo.clone(),
    );
    let l = c.l.clone();
    let ep = q_sync::ep(c);
    let sfx = if ep.is_some() { "_ep" } else { "" };
    let (wg, wu, wd) = match &ep {
        Some(t) => (t.clone(), t.clone(), t.clone()),
        None => (
            l.gate_exps.buf.clone(),
            l.up_exps.buf.clone(),
            l.down_exps.buf.clone(),
        ),
    };
    let (fg, fs) = (l.gate_exps.fmt()?, l.gate_sh.fmt()?);
    let nr = fg.nr().min(fs.nr());
    let several = ep.is_none() && nt > 1 && e.e.seqs().len() > 1;
    let once = if several && n.is_multiple_of(4) {
        swiglu_rows::entry(fg, fs)
    } else {
        None
    };
    let info = [
        n as u64,
        ff as u64,
        l.gate_exps.rb as u64,
        l.up_exps.rb as u64,
        l.gate_exps.stride(),
        l.up_exps.stride(),
        k as u64,
        l.gate_sh.rb as u64,
        l.up_sh.rb as u64,
        (nt * k) as u64,
        nt as u64,
    ];
    let (fd, fsd) = (l.down_exps.fmt()?, l.down_sh.fmt()?);
    let picked = if several && ff.is_multiple_of(4) && ffs.is_multiple_of(4) {
        down_rows::pick(fd, fsd, ff)
    } else {
        None
    };
    if nt >= q::PAIRED_ROWS && once.is_some() {
        let project = picked.and_then(|pick| Some((experts_by_two::project_entry(pick)?, pick)));
        if let (Some(gate), Some((project, pick))) = (experts_by_two::gate_entry(fg, fs), project) {
            return by_expert(c, e, (gate, project, pick), &info);
        }
    }
    let (name, p, words, shared_slices) = match once {
        Some(entry) => ("glu2_rows", e.pso(entry)?, &info[..], 1),
        None => (
            "glu2",
            e.pso(&format!("q_glu2_{}_{}{sfx}", fg.tag(), fs.tag()))?,
            &info[..10],
            nt,
        ),
    };
    e.dispatch(
        &format!("{name}_{}", fg.tag()),
        &p,
        &[
            &wg,
            &wu,
            &cur,
            &ids,
            &mid,
            &l.gate_sh.buf,
            &l.up_sh.buf,
            &smid,
        ],
        words,
        (ff.div_ceil(nr * NSG), 1, nt * k + shared_slices),
        32 * NSG,
    );
    if let Some(pick) = picked {
        project_shared(c, e, nt)?;
        let p = e.pso(pick.entry)?;
        e.dispatch(
            &format!("down_{}", fd.tag()),
            &p,
            &[&wd, &mid, &ids, &wts, &sgate, &bo],
            &[
                ff as u64,
                n as u64,
                l.down_exps.rb as u64,
                l.down_exps.stride(),
                k as u64,
            ],
            (n.div_ceil(pick.lines * NSG), 1, nt),
            32 * NSG,
        );
        return Ok(());
    }
    let nr = fd.nr().min(fsd.nr());
    let p = e.pso(&format!("q_down_{}_{}{sfx}", fd.tag(), fsd.tag()))?;
    e.dispatch(
        &format!("down_{}", fd.tag()),
        &p,
        &[&wd, &mid, &ids, &wts, &l.down_sh.buf, &smid, &sgate, &bo],
        &[
            ff as u64,
            n as u64,
            l.down_exps.rb as u64,
            l.down_exps.stride(),
            k as u64,
            ffs as u64,
            l.down_sh.rb as u64,
        ],
        (n.div_ceil(nr * NSG), 1, nt),
        32 * NSG,
    );
    Ok(())
}
