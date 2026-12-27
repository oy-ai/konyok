// SPDX-License-Identifier: Apache-2.0

//! Task B19b-index_topk (T-B): the eval of brick `index` for this variant, called by `index.rs`
//! (`infer` stays there); accept `cargo test -p konyok-bricks --test b_index_topk`. Reference: ds:model.rs:633-647, 718-826.
//!
//! keys=rows (the deepseek41 lightning indexer): per row `q = q.qr` (heads × dim, the last `n_rot` dims of each
//! head roped at the row's position, ggml NORMAL mode: adjacent pairs, `theta`), `w = proj.x / sqrt(dim·heads)`,
//! score_j = Σ_h relu(q_h · k_j) · w_h over the `(pos+1)/ratio` visible rows of the `Rows` state (key at `off` of
//! each `row_w` row). Fewer visible rows than `top_k`: all of them. Else the `top_k` highest scores (ties: lower row
//! first), minus masked rows, ascending. Candidate blocks (`cand_bs` / `cand_blocks`, across layers as in ds): a
//! source node (no `cand` input) is not restricted and returns its picks as a second value (per row the
//! `cand_blocks` blocks of `cand_bs` rows with the highest block maximum, the newest block always kept; none when
//! there are no more blocks than that); a user node masks the rows outside the blocks of its `cand` input.
//! `yarn`: the q rope goes through the `rope` brick (kind normal, YaRN). A `rows` input carries no data here.
//! `sel`: a last value f32 [T, top_k, off]: the first `off` values of each picked state row, in idx order, zero past the count.

use crate::attr;
use crate::bricks::index::Params;
use crate::bricks::index_keys::{head_score, heads, input, matvec, no_picks, put_picks, row, top};
use konyok_core::Result;
use konyok_ir::ty::{Attrs, HostState, HostVal, HostW, SeqRows};

/// Rotate `x[off..]` (adjacent pairs, `n` dims) at position `p` with base `theta`.
fn rope(x: &mut [f32], off: usize, n: usize, p: usize, theta: f32) {
    let scale = theta.powf(-2.0 / n as f32);
    let mut th = p as f32;
    for i in 0..n / 2 {
        let (c, s) = (th.cos(), th.sin());
        let (x0, x1) = (x[off + 2 * i], x[off + 2 * i + 1]);
        x[off + 2 * i] = x0 * c - x1 * s;
        x[off + 2 * i + 1] = x0 * s + x1 * c;
        th *= scale;
    }
}

/// The candidate blocks a source node picks for one token (ds `pick_blk`): the `nb` blocks of `bs` rows with the
/// highest block maximum, the newest block always kept (+1e30); empty (= no restriction) when there are <= `nb` blocks.
fn blocks(score: &[f32], bs: usize, nb: usize) -> Vec<usize> {
    let nv = score.len();
    let n_blk = nv.div_ceil(bs);
    if n_blk <= nb {
        return Vec::new();
    }
    let mut bmax: Vec<(f32, usize)> = (0..n_blk)
        .map(|b| {
            let m = score[b * bs..((b + 1) * bs).min(nv)]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            (m, b)
        })
        .collect();
    bmax[(nv - 1) / bs].0 += 1e30;
    bmax.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut picked: Vec<usize> = bmax.iter().take(nb).map(|x| x.1).collect();
    picked.sort_unstable();
    picked
}

/// The picked rows of one token: scores of the `nv` visible rows, top `k`, ascending. `keep` (ds `use_blk`):
/// the source layer's candidate blocks of `bs` rows; rows of other blocks are masked (empty = no restriction).
fn pick(mut score: Vec<f32>, k: usize, keep: Option<(usize, &[u32])>) -> Vec<usize> {
    let nv = score.len();
    if nv <= k {
        return (0..nv).collect();
    }
    if let Some((bs, cs)) = keep.filter(|(_, cs)| !cs.is_empty()) {
        let mut kb = vec![false; nv.div_ceil(bs)];
        for &b in cs {
            if let Some(x) = kb.get_mut(b as usize) {
                *x = true;
            }
        }
        for (j, v) in score.iter_mut().enumerate() {
            if !kb[j / bs] {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    let mut idx = top(&score, k);
    idx.retain(|&j| score[j] > f32::NEG_INFINITY);
    idx
}

/// `index::eval` for this variant: same arguments, same results.
pub fn eval(
    a: &Attrs,
    ins: &[HostVal],
    w: &[Option<HostW<'_>>],
    st: Option<&mut HostState>,
    seqs: &[SeqRows],
) -> Result<Vec<HostVal>> {
    let p = Params::of(a)?;
    let nb = p.cand.map_or(0, |c| c.1);
    let st = st.ok_or_else(|| attr::bad("index: needs its `Rows` state"))?;
    let ((query_width, qr), (e, x)) = (input(ins, 0)?, input(ins, 1)?);
    let tokens = qr.len() / query_width.max(1);
    let k = p.top_k;
    let (query, proj, s) = heads(&p, w, query_width, e)?;
    let mut cand_in = None;
    for v in &ins[2..] {
        let (shape, data) = attr::u32s(v)?;
        if shape.len() == 2 {
            cand_in = Some((shape, data));
        }
    }
    if let Some((shape, _)) = cand_in.filter(|(sh, _)| p.cand.is_none() || *sh != [tokens, 1 + nb])
    {
        return Err(attr::bad(format!(
            "index: cand of shape {shape:?}, want [{tokens}, {}]",
            1 + nb
        )));
    }
    let source = p.cand.is_some() && cand_in.is_none();
    let mut picks = no_picks(tokens, nb);
    let sw = if p.sel { p.off } else { 0 };
    let mut selected = vec![0f32; tokens * k * sw];
    let mut out = no_picks(tokens, k);
    for sq in seqs {
        let rows = st
            .per_seq
            .get(sq.slot)
            .ok_or_else(|| attr::bad(format!("index: no state for slot {}", sq.slot)))?;
        for (i, r) in sq.rows.clone().enumerate() {
            let pos = sq.pos0 + i;
            let nv = (pos + 1) / p.ratio;
            if nv * p.row_w > rows.len() {
                return Err(attr::bad(format!(
                    "index: position {pos} sees {nv} rows, the state holds fewer"
                )));
            }
            let (query_row, xv) = (row(qr, r, query_width)?, row(x, r, e)?);
            let mut q = matvec(&query, query_row);
            match a.get("yarn") {
                Some(y) => {
                    crate::bricks::index::ds_rope(&mut q, p.dim, p.n_rot, p.theta, Some(y), pos)?
                }
                None if p.n_rot > 0 => q
                    .chunks_mut(p.dim)
                    .for_each(|h| rope(h, p.dim - p.n_rot, p.n_rot, pos, p.theta)),
                None => {}
            }
            let wt: Vec<f32> = matvec(&proj, xv).iter().map(|v| v * s).collect();
            let score: Vec<f32> = (0..nv)
                .map(|j| {
                    let key = &rows[j * p.row_w + p.off..j * p.row_w + p.off + p.dim];
                    head_score(&q, &wt, key)
                })
                .collect();
            let bs = p.cand.map_or(1, |c| c.0);
            if source {
                put_picks(&mut picks, r, nb, &blocks(&score, bs, nb));
            }
            let keep = cand_in.map(|(_, c)| {
                let cr = &c[r * (1 + nb)..(r + 1) * (1 + nb)];
                (bs, &cr[1..1 + (cr[0] as usize).min(nb)])
            });
            let picked = pick(score, k, keep);
            put_picks(&mut out, r, k, &picked);
            for (slot, &j) in picked.iter().enumerate() {
                let at = (r * k + slot) * sw;
                selected[at..at + sw].copy_from_slice(&rows[j * p.row_w..j * p.row_w + sw]);
            }
        }
    }
    let mut vals = vec![HostVal::U32 {
        shape: vec![tokens, 1 + k],
        data: out,
    }];
    if source {
        vals.push(HostVal::U32 {
            shape: vec![tokens, 1 + nb],
            data: picks,
        });
    }
    if p.sel {
        vals.push(HostVal::F32 {
            shape: vec![tokens, k, sw],
            data: selected,
        });
    }
    Ok(vals)
}
