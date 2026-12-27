// SPDX-License-Identifier: Apache-2.0

//! Task V12-05 (H, 3v): `k_inject` (konyok-m3v.md §5.1; contract NV4).
//!
//! Runs of `token` per sequence on the host; no run in the call: output 0 is the input tensor itself
//! (no device op) and pos = `(p, p, p, p)` from `p = pos0 − shift`; else `Tensor::cat` of slices of `x` and
//! `e` (grid_newline: the three marker rows from `Loader::vec1`), pos as the brick. Replace the `not_yet`
//! bodies so that `cargo test -p konyok-exec --test k_inject` passes; the reference is `Brick::eval` of `inject`.

use crate::eager::prelude::*;
use konyok_ir::ty::SeqRows;

eager_kernels! {
    K_INJECT = "k_inject", single("inject", 4), 0, false, None;
}

/// The grid_newline marker rows (start, end, newline), when the node has all three.
struct Pre {
    marks: Option<[Tensor<1>; 3]>,
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

/// `(token, grid_newline, mrope, span)` as the brick's `cfg` / `span` (bricks/inject.rs).
fn cfg(a: &Attrs) -> Result<(u32, bool, bool, Option<bool>)> {
    let token = match a.get("token") {
        Some(AttrVal::Val(Val::Int(v))) => {
            u32::try_from(*v).map_err(|_| Error::Format("inject: token".into()))?
        }
        _ => return Err(Error::Format("inject: attr token".into())),
    };
    let w = |k: &str| -> Result<Option<&str>> {
        if a.get(k).is_some() {
            text(a, k).map(Some)
        } else {
            Ok(None)
        }
    };
    let grid = w("layout")? == Some("grid_newline");
    let mrope = w("pos")? == Some("mrope");
    let span = w("span")?.map(|s| s == "bidir");
    Ok((token, grid, mrope, span))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let (_, grid, _, _) = cfg(&n.attrs)?;
    let marks = if grid {
        let ws = [
            weight(n, "start")?,
            weight(n, "end")?,
            weight(n, "newline")?,
        ];
        let width = n
            .sig
            .weights
            .first()
            .and_then(|w| w.shape.first())
            .copied()
            .unwrap_or(0) as usize;
        match ws {
            [Some(a), Some(b), Some(c)] => {
                let l = loader(ld)?;
                Some([l.vec1(a, width)?, l.vec1(b, width)?, l.vec1(c, width)?])
            }
            _ => None,
        }
    } else {
        None
    };
    Ok(Prep(Box::new(Pre { marks })))
}

/// The maximal runs of `token` inside each sequence, as (first row, length), in row order.
fn token_runs(ids: &[u32], token: u32, seqs: &[SeqRows]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for sq in seqs {
        let mut r = sq.rows.start;
        while r < sq.rows.end {
            let s = r;
            while r < sq.rows.end && ids[r] == token {
                r += 1;
            }
            if r > s {
                out.push((s, r - s));
            } else {
                r += 1;
            }
        }
    }
    out
}

/// The images of `epos` (rows `(t, h, w, _)`, a new image at each (0, 0)) as (first row, gh, gw).
fn images(epos: &[u32]) -> Result<Vec<(usize, usize, usize)>> {
    let m_all = epos.len() / 4;
    let hw = |m: usize| (epos[4 * m + 1] as usize, epos[4 * m + 2] as usize);
    let starts: Vec<usize> = (0..m_all).filter(|&m| hw(m) == (0, 0)).collect();
    if m_all > 0 && starts.first() != Some(&0) {
        return Err(Error::Format(
            "inject: the first encoder row must be at grid (0, 0)".into(),
        ));
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &off) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(m_all);
        let gh = 1 + (off..end).map(|m| hw(m).0).max().unwrap_or(0);
        let gw = 1 + (off..end).map(|m| hw(m).1).max().unwrap_or(0);
        if end - off != gh * gw {
            return Err(Error::Format(
                "inject: an image's rows are not its gh·gw grid".into(),
            ));
        }
        out.push((off, gh, gw));
    }
    Ok(out)
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_inject: foreign prep".into()))?;
    let mut pa = parts(cx)?;
    let g = pa.g;
    let n = node(g, m.root)?;
    let (token, grid, mrope, span) = cfg(&n.attrs)?;
    let ids = pa.input(n, 0)?.ids()?.to_vec();
    let x = pa.input(n, 1)?.clone();
    let epos = pa.input(n, 3)?.ids()?.to_vec();
    let seqs = pa.pass.seqs;
    if epos.len() % 4 != 0 || seqs.iter().any(|s| s.rows.end > ids.len()) {
        return Err(Error::Format("inject: shapes ids[T], epos[M,4]".into()));
    }
    let imgs = images(&epos)?;
    let runs = token_runs(&ids, token, seqs);
    let block =
        |&(_, gh, gw): &(usize, usize, usize)| if grid { gh * (gw + 1) + 2 } else { gh * gw };
    if runs.len() != imgs.len() || runs.iter().zip(&imgs).any(|(r, im)| r.1 != block(im)) {
        return Err(Error::Format(
            "inject: runs of the token do not match the images' blocks".into(),
        ));
    }
    let out = if runs.is_empty() {
        x
    } else {
        let e = pa.input(n, 2)?.a2()?;
        let [m_all, width] = e.dims();
        if m_all != epos.len() / 4 {
            return Err(Error::Format("inject: e and epos rows differ".into()));
        }
        let marks = match (grid, &pre.marks) {
            (false, _) => None,
            (true, Some(mk)) => Some(mk),
            (true, None) => {
                return Err(Error::Format(
                    "inject: grid_newline wants weights start, end, newline".into(),
                ));
            }
        };
        let mark = |t: &Tensor<1>| t.clone().reshape([1, width]);
        let (x3, lanes) = match &x {
            Dyn::A3(t) => (t.clone(), t.dims()[1]),
            other => {
                let t = other.a2()?;
                let [tt, w] = t.dims();
                (t.reshape([tt, 1, w]), 1)
            }
        };
        let t = x3.dims()[0];
        let lane = |r: Tensor<2>| -> Tensor<3> {
            let [nr, w] = r.dims();
            r.reshape([nr, 1, w]).repeat_dim(1, lanes)
        };
        let mut pieces: Vec<Tensor<3>> = Vec::new();
        let mut at = 0;
        for (&(start, nrun), &(off, gh, gw)) in runs.iter().zip(&imgs) {
            if start > at {
                pieces.push(x3.clone().narrow(0, at, start - at));
            }
            match marks {
                Some([st, en, nl]) => {
                    let mut rows = vec![mark(st)];
                    for y in 0..gh {
                        rows.push(e.clone().narrow(0, off + y * gw, gw));
                        rows.push(mark(nl));
                    }
                    rows.push(mark(en));
                    pieces.push(lane(Tensor::cat(rows, 0)));
                }
                None => pieces.push(lane(e.clone().narrow(0, off, nrun))),
            }
            at = start + nrun;
        }
        if at < t {
            pieces.push(x3.narrow(0, at, t - at));
        }
        let y = Tensor::cat(pieces, 0);
        let w = y.dims()[2];
        match x {
            Dyn::A3(_) => Dyn::A3(y),
            _ => Dyn::A2(y.reshape([t, w])),
        }
    };
    let mut pos = vec![0u32; ids.len() * 4];
    let mut k = 0;
    for sq in seqs {
        let p0 = sq
            .pos0
            .checked_sub(sq.shift)
            .ok_or_else(|| Error::Format("inject: shift beyond pos0".into()))?;
        let (mut r, mut p) = (sq.rows.start, p0 as u32);
        while r < sq.rows.end {
            if mrope && k < runs.len() && runs[k].0 == r {
                let ((off, gh, gw), nr, s) = (imgs[k], runs[k].1, p);
                for j in 0..nr {
                    let mm = off + j;
                    pos[(r + j) * 4..(r + j) * 4 + 4].copy_from_slice(&[
                        s,
                        s + epos[4 * mm + 1],
                        s + epos[4 * mm + 2],
                        0,
                    ]);
                }
                p = s + gh.max(gw) as u32;
                r += nr;
                k += 1;
            } else {
                pos[r * 4..r * 4 + 4].fill(p);
                p += 1;
                r += 1;
            }
        }
    }
    pa.output(n, 0, out)?;
    pa.output(n, 1, Dyn::Ids(pos))?;
    if let Some(bidir) = span {
        let mut lim = vec![0u32; ids.len()];
        for sq in seqs {
            for r in sq.rows.clone() {
                lim[r] = (sq.pos0 + (r - sq.rows.start) + 1) as u32;
            }
        }
        if bidir {
            for &(start, nr) in &runs {
                let sq = seqs
                    .iter()
                    .find(|s| s.rows.contains(&start))
                    .ok_or_else(|| Error::Format("inject: run in no sequence".into()))?;
                let end = (sq.pos0 + (start - sq.rows.start) + nr) as u32;
                lim[start..start + nr].fill(end);
            }
        }
        pa.output(n, 2, Dyn::Ids(lim))?;
    }
    Ok(Ran::Done)
}
