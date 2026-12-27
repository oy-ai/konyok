// SPDX-License-Identifier: Apache-2.0

//! Task V09-inject (T-B, H): brick `inject`; accept `cargo test -p konyok-bricks --test b_inject`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (ids[T], x a[T,E], e a[T,E], epos ids[T,4]) → (a[T,E], pos ids[T,4]). Attrs: `token`
//! 0..=u32::MAX (required: the placeholder id); `layout` rows | grid_newline (default rows); `pos`
//! sequential | mrope (default sequential; grid_newline with mrope is refused). Weights:
//! grid_newline only: `start?[E]`, `end?[E]`, `newline?[E]` (optional: a model without its encoder
//! attached has none; an image then is an error).
//! Lanes (CFIX2): x may be a[T,L,E] (the hyper-connection lanes of an `embed` with `lanes`); a
//! block row replaces the row in every lane, as `embed` copies a token's row to each lane. `epos`
//! may be `pos[T,4]` (the reserved input `media_pos`) as well as `ids[T,4]`.
//! Eval: `e` holds images back to back, a new image where epos (h, w) = (0, 0); grid gh×gw = 1 + the largest h, w. Each maximal run of `token`
//! inside one sequence takes the next image, whose block replaces the run's rows: rows: its gh·gw
//! rows; grid_newline: start, per grid row its gw rows then newline, end. A run whose length is not
//! the block's, or a count of runs other than of images, is an error. Positions per sequence from
//! p = pos0 − shift (3v NV1): sequential: every row (p, p, p, p), p += 1; mrope: text rows the same; an image block
//! at s = p: row (y, x) → (s, s+y, s+x, 0), then p = s + max(gh, gw).
//! Span (V14-05): attr `span` causal | bidir; when given, a third output `lim ids[T]` = the
//! exclusive key bound (a cache row) per row, for `attend`'s last input. Row r of a sequence sits
//! at cache row c = pos0 + (r − rows.start) (not pos0 − shift); lim = c + 1, except, with bidir,
//! every row of a token run (an image block) has lim = the run's first cache row + its length: the
//! image rows see the whole image (llama.cpp decodes a gemma3 / gemma4v image chunk non-causally:
//! hh fork 1f6ad5da `tools/mtmd/mtmd.cpp:2107–2119`, `mtmd-helper.cpp:166–167`,
//! `src/llama-kv-cache.cpp:1846–1850`).
//! Reference: deepseek41 `vision/mod.rs:426–439`, `Engine::forward_embd`; mtmd
//! `set_position_mrope_2d`.

use crate::attr::prelude::*;

use crate::attr::{bad, f32s, int, kinds, need, only, row, ty, u32s, weight, word};

#[derive(Debug)]
pub struct Inject;

impl Plugin for Inject {
    fn id(&self) -> &'static str {
        "inject"
    }
}

/// The `span` attr (V14-05): `None` absent (two outputs), `Some(bidir)`.
fn span(a: &Attrs) -> Result<Option<bool>> {
    Ok(word(a, "span", &["causal", "bidir"])?.map(|w| w == "bidir"))
}

/// The attrs as (token, grid_newline, mrope).
fn cfg(a: &Attrs) -> Result<(u32, bool, bool)> {
    only(a, &["token", "layout", "pos", "span"])?;
    span(a)?;
    let token = need(int(a, "token", 0, i64::from(u32::MAX))?, "token")? as u32;
    let grid = word(a, "layout", &["rows", "grid_newline"])? == Some("grid_newline");
    let mrope = word(a, "pos", &["sequential", "mrope"])? == Some("mrope");
    if grid && mrope {
        return Err(bad("layout grid_newline takes pos sequential"));
    }
    Ok((token, grid, mrope))
}

/// One encoder image: its first row in `e` and its grid (rows row-major, `gh·gw` of them).
struct Img {
    off: usize,
    gh: usize,
    gw: usize,
}

impl Img {
    /// Rows of the block that replaces its run.
    fn block(&self, grid: bool) -> usize {
        if grid {
            self.gh * (self.gw + 1) + 2
        } else {
            self.gh * self.gw
        }
    }
}

/// The images of `epos` (rows `(t, h, w, _)`): a new image starts at each (0, 0).
fn images(epos: &[u32]) -> Result<Vec<Img>> {
    let m_all = epos.len() / 4;
    let hw = |m: usize| (epos[4 * m + 1] as usize, epos[4 * m + 2] as usize);
    let starts: Vec<usize> = (0..m_all).filter(|&m| hw(m) == (0, 0)).collect();
    if m_all > 0 && starts.first() != Some(&0) {
        return Err(bad("inject: the first encoder row must be at grid (0, 0)"));
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &off) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(m_all);
        let gh = 1 + (off..end).map(|m| hw(m).0).max().unwrap_or(0);
        let gw = 1 + (off..end).map(|m| hw(m).1).max().unwrap_or(0);
        if end - off != gh * gw {
            return Err(bad("inject: an image's rows are not its gh·gw grid"));
        }
        out.push(Img { off, gh, gw });
    }
    Ok(out)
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

impl Brick for Inject {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let (_, grid, _) = cfg(a)?;
        let pk = match ins.get(3) {
            Some(t) if t.kind == VKind::Pos => VKind::Pos,
            _ => VKind::Ids,
        };
        kinds("inject", ins, &[VKind::Ids, VKind::Act, VKind::Act, pk])?;
        let (xr, er, pr) = (row(&ins[1])?, row(&ins[2])?, row(&ins[3])?);
        if ins[0].dims[..] != [Dim::T]
            || xr.len() > 2
            || er.len() != 1
            || xr.last() != er.first()
            || pr != [4]
        {
            return Err(bad("inject: ids[T], x [T,(L,)E], e [T,E], epos [T,4]"));
        }
        let weights = if grid {
            ["start", "end", "newline"]
                .map(|slot| WTy {
                    slot,
                    shape: vec![u64::from(er[0])],
                    optional: true,
                })
                .to_vec()
        } else {
            vec![]
        };
        let mut outs = vec![ty(VKind::Act, &xr), ty(VKind::Ids, &[4])];
        if span(a)?.is_some() {
            outs.push(VTy::new(VKind::Ids, &[Dim::T]));
        }
        Ok(Sig {
            outs,
            weights,
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        _st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let (token, grid, mrope) = cfg(a)?;
        let (_, ids) = u32s(&ins[0])?;
        let (xs, x) = f32s(&ins[1])?;
        let (_, e) = f32s(&ins[2])?;
        let (_, epos) = u32s(&ins[3])?;
        let width = xs.last().copied().unwrap_or(0);
        if !(2..=3).contains(&xs.len())
            || xs[0] != ids.len()
            || epos.len() % 4 != 0
            || e.len() != epos.len() / 4 * width
            || seqs.iter().any(|s| s.rows.end > ids.len())
        {
            return Err(bad("inject: shapes x[T,(L,)E], ids[T], e[M,E], epos[M,4]"));
        }
        let lanes = if xs.len() == 3 { xs[1] } else { 1 };
        let imgs = images(epos)?;
        let runs = token_runs(ids, token, seqs);
        if runs.len() != imgs.len() || runs.iter().zip(&imgs).any(|(r, im)| r.1 != im.block(grid)) {
            return Err(bad(
                "inject: runs of the token do not match the images' blocks",
            ));
        }
        let marks = match (grid, w) {
            (false, _) => None,
            (true, _) if runs.is_empty() => None,
            (true, [Some(s), Some(en), Some(nl)]) => Some([weight(s)?, weight(en)?, weight(nl)?]),
            _ => {
                return Err(bad(
                    "inject: grid_newline wants weights start, end, newline",
                ));
            }
        };

        let mut out = x.to_vec();
        for (&(start, n), im) in runs.iter().zip(&imgs) {
            let er = |m: usize| &e[m * width..(m + 1) * width];
            let mut blk: Vec<f32> = Vec::with_capacity(n * width);
            match &marks {
                Some([st, en, nl]) => {
                    blk.extend_from_slice(st);
                    for y in 0..im.gh {
                        for xw in 0..im.gw {
                            blk.extend_from_slice(er(im.off + y * im.gw + xw));
                        }
                        blk.extend_from_slice(nl);
                    }
                    blk.extend_from_slice(en);
                }
                None => blk.extend_from_slice(&e[im.off * width..(im.off + n) * width]),
            }
            for (j, r) in blk.chunks_exact(width).enumerate() {
                for l in 0..lanes {
                    let at = ((start + j) * lanes + l) * width;
                    out[at..at + width].copy_from_slice(r);
                }
            }
        }

        let mut pos = vec![0u32; ids.len() * 4];
        let mut k = 0;
        for sq in seqs {
            let p0 = sq
                .pos0
                .checked_sub(sq.shift)
                .ok_or_else(|| bad("inject: shift beyond pos0"))?;
            let (mut r, mut p) = (sq.rows.start, p0 as u32);
            while r < sq.rows.end {
                if mrope && k < runs.len() && runs[k].0 == r {
                    let (im, n, s) = (&imgs[k], runs[k].1, p);
                    for j in 0..n {
                        let m = im.off + j;
                        pos[(r + j) * 4..(r + j) * 4 + 4].copy_from_slice(&[
                            s,
                            s + epos[4 * m + 1],
                            s + epos[4 * m + 2],
                            0,
                        ]);
                    }
                    p = s + im.gh.max(im.gw) as u32;
                    r += n;
                    k += 1;
                } else {
                    pos[r * 4..r * 4 + 4].fill(p);
                    p += 1;
                    r += 1;
                }
            }
        }
        let mut outs = vec![
            HostVal::F32 {
                shape: xs.to_vec(),
                data: out,
            },
            HostVal::U32 {
                shape: vec![ids.len(), 4],
                data: pos,
            },
        ];
        if let Some(bidir) = span(a)? {
            let mut lim = vec![0u32; ids.len()];
            for sq in seqs {
                for r in sq.rows.clone() {
                    lim[r] = (sq.pos0 + (r - sq.rows.start) + 1) as u32;
                }
            }
            if bidir {
                for &(start, n) in &runs {
                    let sq = seqs
                        .iter()
                        .find(|s| s.rows.contains(&start))
                        .ok_or_else(|| bad("inject: run in no sequence"))?;
                    let end = (sq.pos0 + (start - sq.rows.start) + n) as u32;
                    lim[start..start + n].fill(end);
                }
            }
            outs.push(HostVal::U32 {
                shape: vec![ids.len()],
                data: lim,
            });
        }
        Ok(outs)
    }
}

konyok_core::register!(BrickRegistry, Inject);
