// SPDX-License-Identifier: Apache-2.0

//! Task B19d-index_pool (T-B): the eval of brick `index` for this variant, called by `index.rs`
//! (`infer` stays there); accept `cargo test -p konyok-bricks --test b_index_pool`. Reference: q:metal/msl.rs:1518-1698.
//!
//! keys=own + pool (qwen4exp QSA): inputs (x a[T,E], raw index keys k a[T,dim]); weights q, qn, kn. Per position the
//! raw key goes to the `Rows` state (`q_idx_store`; `pos0` rewinds, a gap is refused). Pool j (`q_idx_pool`) = mean
//! of the `pool` raw keys of block j, RMSNorm (`eps`) · kn, NeoX RoPE of the FIRST `n_rot` dims at position j·pool.
//! Query (`q_idx_q`): per head RMSNorm(q.x) · qn, roped the same way at the row's position. Scores (`q_idx_score`):
//! Σ_h relu(q_h · pk_j) / sqrt(dim) over the (pos+1)/pool visible pools. Kept (`q_topk_keep`): all visible pools
//! when they are <= top_k/pool, else the top_k/pool highest (ties: lower pool first), ascending.

use crate::attr;
use crate::bricks::index::Params;
use crate::bricks::index_keys::{dot, input, no_picks, put_picks, rewind, row, top, weight};
use konyok_core::Result;
use konyok_ir::ty::{Attrs, HostState, HostVal, HostW, SeqRows};

/// RMSNorm · g, then NeoX RoPE of the first `nrot` dims at `pos` (`q_rope128`).
fn norm_rope(v: &[f32], g: &[f32], eps: f32, nrot: usize, pos: usize, base: f32) -> Vec<f32> {
    let sc = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32 + eps).sqrt();
    let xs: Vec<f32> = v.iter().zip(g).map(|(x, g)| x * sc * g).collect();
    let mut out = xs.clone();
    let hr = nrot / 2;
    for (tid, o) in out.iter_mut().enumerate().take(nrot) {
        let i = if tid < hr { tid } else { tid - hr };
        let th = pos as f32 * base.powf(-2.0 * i as f32 / nrot as f32);
        let (c, s) = (th.cos(), th.sin());
        let (x0, x1) = (xs[i], xs[i + hr]);
        *o = if tid < hr {
            x0 * c - x1 * s
        } else {
            x0 * s + x1 * c
        };
    }
    out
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
    let kp = p
        .pool
        .ok_or_else(|| attr::bad("index: the pool variant needs `pool`"))?;
    let st = st.ok_or_else(|| attr::bad("index: needs its `Rows` state"))?;
    let ((e, x), (key_width, keys)) = (input(ins, 0)?, input(ins, 1)?);
    let d = p.dim;
    if key_width != d {
        return Err(attr::bad(format!(
            "index: keys of width {key_width}, want {d}"
        )));
    }
    let t_all = x.len() / e.max(1);
    let (wq, qn, kn) = (
        weight(w, 0, "q", p.heads * d * e)?,
        weight(w, 1, "qn", d)?,
        weight(w, 2, "kn", d)?,
    );
    let (kt, scale) = (p.top_k / kp, 1.0 / (d as f32).sqrt());
    let mut out = no_picks(t_all, kt);
    for sq in seqs {
        let raw = rewind(st, sq, d)?;
        for r in sq.rows.clone() {
            raw.extend_from_slice(row(keys, r, d)?);
        }
        let pk: Vec<Vec<f32>> = (0..(sq.pos0 + sq.rows.len()) / kp)
            .map(|j| {
                let mut v = vec![0f32; d];
                for k in 0..kp {
                    v.iter_mut()
                        .zip(&raw[(j * kp + k) * d..(j * kp + k + 1) * d])
                        .for_each(|(a, b)| *a += b);
                }
                v.iter_mut().for_each(|a| *a *= 1.0 / kp as f32);
                norm_rope(&v, &kn, p.eps, p.n_rot, j * kp, p.theta)
            })
            .collect();
        for (i, r) in sq.rows.clone().enumerate() {
            let pos = sq.pos0 + i;
            let nv = (pos + 1) / kp;
            let kept = if nv > kt {
                let xv = row(x, r, e)?;
                let q: Vec<Vec<f32>> = wq
                    .chunks(d * e)
                    .map(|wh| {
                        let iq: Vec<f32> = wh.chunks(e).map(|weights| dot(weights, xv)).collect();
                        norm_rope(&iq, &qn, p.eps, p.n_rot, pos, p.theta)
                    })
                    .collect();
                let score: Vec<f32> = pk[..nv]
                    .iter()
                    .map(|k| q.iter().map(|qh| dot(qh, k).max(0.0)).sum::<f32>() * scale)
                    .collect();
                top(&score, kt)
            } else {
                (0..nv).collect()
            };
            put_picks(&mut out, r, kt, &kept);
        }
    }
    Ok(vec![HostVal::U32 {
        shape: vec![t_all, 1 + kt],
        data: out,
    }])
}
