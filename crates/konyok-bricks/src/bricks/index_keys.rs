// SPDX-License-Identifier: Apache-2.0

//! Task B19c-index_keys (T-B): the eval of brick `index` for this variant, called by `index.rs`
//! (`infer` stays there); accept `cargo test -p konyok-bricks --test b_index_keys`. Reference: hy:msl.rs:399-537.
//!
//! keys=own (the hy4 lightning indexer): the third input k a[T,dim] holds the normed index keys (the LayerNorm of
//! `hy_idx_k` is its own node). Per row the key is roped at its position (NeoX halves over the last `n_rot` dims,
//! base `theta`), rounded to f16 and stored in the `Rows` state (one `dim` row per position; `pos0` rewinds, a gap is
//! refused). Scores (`hy_idx_score`): q = q.qr per head, roped the same way at the row's position;
//! score_j = Σ_h relu(q_h · k_j) · w_h, w = proj.x / sqrt(dim·heads), over the `pos+1` causal keys. Selection
//! (`hy_topk`): all keys when they are <= `top_k`, else the `top_k` highest (ties: lower index), ascending.

use crate::attr;
use crate::bricks::index::Params;
use konyok_core::Result;
use konyok_ir::ty::{Attrs, HostState, HostVal, HostW, SeqRows};

/// `a . b`.
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `m[n, k] . x[k]`.
pub(super) fn matvec(m: &[f32], x: &[f32]) -> Vec<f32> {
    m.chunks(x.len()).map(|r| dot(r, x)).collect()
}

/// Width and values of input `i`, an f32 `[T, W]`.
pub(super) fn input(ins: &[HostVal], i: usize) -> Result<(usize, &[f32])> {
    let v = ins
        .get(i)
        .ok_or_else(|| attr::bad("index: missing input"))?;
    match attr::f32s(v)? {
        ([_, w], data) => Ok((*w, data)),
        (shape, _) => Err(attr::bad(format!(
            "index: input {i} shape {shape:?}: want [T, W]"
        ))),
    }
}

/// The `n` values of weight slot `i` (`name` in the error texts).
pub(super) fn weight(w: &[Option<HostW<'_>>], i: usize, name: &str, n: usize) -> Result<Vec<f32>> {
    let Some(Some(h)) = w.get(i) else {
        return Err(attr::bad(format!("index: weight `{name}` missing")));
    };
    let v = attr::weight(h)?;
    if v.len() == n {
        Ok(v)
    } else {
        Err(attr::bad(format!(
            "index: weight `{name}` has {} values, want {n}",
            v.len()
        )))
    }
}

/// The weights `q[heads·dim, query_width]` and `proj[heads, width]`, and the scale `1 / sqrt(dim·heads)`
/// of the head weights.
pub(super) fn heads(
    p: &Params,
    w: &[Option<HostW<'_>>],
    query_width: usize,
    width: usize,
) -> Result<(Vec<f32>, Vec<f32>, f32)> {
    let rows = p.heads * p.dim;
    let query = weight(w, 0, "q", rows * query_width)?;
    let proj = weight(w, 1, "proj", p.heads * width)?;
    Ok((query, proj, 1.0 / (rows as f32).sqrt()))
}

/// `Σ_h relu(q_h · key) · w_h` over the heads of `q`, each as wide as `key`.
pub(super) fn head_score(q: &[f32], wt: &[f32], key: &[f32]) -> f32 {
    q.chunks(key.len())
        .zip(wt)
        .map(|(head, scale)| dot(head, key).max(0.0) * scale)
        .sum()
}

/// Row `r` of the input values `v[T, n]`.
pub(super) fn row(v: &[f32], r: usize, n: usize) -> Result<&[f32]> {
    v.get(r * n..(r + 1) * n)
        .ok_or_else(|| attr::bad("index: row out of the input"))
}

/// The state rows of sequence `sq` (`d` values per position), cut back to `pos0`; a gap is refused.
pub(super) fn rewind<'s>(
    st: &'s mut HostState,
    sq: &SeqRows,
    d: usize,
) -> Result<&'s mut Vec<f32>> {
    let keys = st
        .per_seq
        .get_mut(sq.slot)
        .ok_or_else(|| attr::bad(format!("index: no state for slot {}", sq.slot)))?;
    if keys.len() < sq.pos0 * d {
        return Err(attr::bad(format!(
            "index: state does not reach position {}",
            sq.pos0
        )));
    }
    keys.truncate(sq.pos0 * d);
    Ok(keys)
}

/// The indices of the `k` highest scores (ties: lower index), ascending.
pub(super) fn top(score: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

/// `rows` empty index rows `[0, MAX; k]`: a count, then `k` unused places.
pub(super) fn no_picks(rows: usize, k: usize) -> Vec<u32> {
    (0..rows)
        .flat_map(|_| std::iter::once(0).chain(std::iter::repeat_n(u32::MAX, k)))
        .collect()
}

/// Writes `picked` (its count, then the indices) to row `r` of index rows of `k` places.
pub(super) fn put_picks(out: &mut [u32], r: usize, k: usize, picked: &[usize]) {
    let o = &mut out[r * (1 + k)..(r + 1) * (1 + k)];
    o[0] = picked.len() as u32;
    for (dst, j) in o[1..].iter_mut().zip(picked) {
        *dst = u32::try_from(*j).unwrap_or(u32::MAX);
    }
}

/// NeoX RoPE of the last `n` dims of `x` at position `p` (`hy_rope_cs`: θ = p · base^(−2i/n)).
fn rope_neox(x: &mut [f32], n: usize, p: usize, base: f32) {
    let (off, h) = (x.len() - n, n / 2);
    for i in 0..h {
        let th = p as f32 * base.powf(-2.0 * i as f32 / n as f32);
        let (c, s) = (th.cos(), th.sin());
        let (x0, x1) = (x[off + i], x[off + i + h]);
        x[off + i] = x0 * c - x1 * s;
        x[off + i + h] = x0 * s + x1 * c;
    }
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
    let st = st.ok_or_else(|| attr::bad("index: needs its `Rows` state"))?;
    let ((query_width, qr), (e, x), (key_width, keys)) =
        (input(ins, 0)?, input(ins, 1)?, input(ins, 2)?);
    if key_width != p.dim {
        return Err(attr::bad(format!(
            "index: keys of width {key_width}, want {}",
            p.dim
        )));
    }
    let tokens = qr.len() / query_width.max(1);
    let (d, k) = (p.dim, p.top_k);
    let (query, proj, s) = heads(&p, w, query_width, e)?;
    let mut out = no_picks(tokens, k);
    for sq in seqs {
        let kc = rewind(st, sq, d)?;
        for (i, r) in sq.rows.clone().enumerate() {
            let mut kr = row(keys, r, d)?.to_vec();
            if p.n_rot > 0 {
                rope_neox(&mut kr, p.n_rot, sq.pos0 + i, p.theta);
            }
            kc.extend(konyok_quant::act::round_f16(&kr).iter().map(|h| h.to_f32()));
        }
        for (i, r) in sq.rows.clone().enumerate() {
            let pos = sq.pos0 + i;
            let mut q = matvec(&query, row(qr, r, query_width)?);
            if p.n_rot > 0 {
                q.chunks_mut(d)
                    .for_each(|h| rope_neox(h, p.n_rot, pos, p.theta));
            }
            let wt: Vec<f32> = matvec(&proj, row(x, r, e)?).iter().map(|v| v * s).collect();
            let nk = pos + 1;
            let picked = if nk > k {
                let score: Vec<f32> = kc
                    .chunks(d)
                    .take(nk)
                    .map(|key| head_score(&q, &wt, key))
                    .collect();
                top(&score, k)
            } else {
                (0..nk).collect()
            };
            put_picks(&mut out, r, k, &picked);
        }
    }
    Ok(vec![HostVal::U32 {
        shape: vec![tokens, 1 + k],
        data: out,
    }])
}
