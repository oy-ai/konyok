// SPDX-License-Identifier: Apache-2.0

//! `k_markov_head` (O opset-1 amendment): the host kernel of `markov_head` (bricks/markov_head.rs),
//! accept `cargo test -p konyok-exec --test k_markov_head` (kernel = `Brick::eval`). The chain is serial
//! per draft block (row i reads the argmax of row i − 1), so it runs on the host over `w1`, `w2`
//! decoded once in `prepare`; a device kernel (ds `ds_dsp_w1`, `ds_dsp_add_argmax`) replaces it later.

use crate::eager::prelude::*;
use konyok_ops::tensor::to_host;

eager_kernels! {
    K_MARKOV_HEAD = "k_markov_head", single("markov_head", 2), 0, false, None;
}

/// `w1`, `w2` (row-major `[V, R]`), `R`, `bonus`.
struct Pre {
    w1: Vec<f32>,
    w2: Vec<f32>,
    r: usize,
    bonus: bool,
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let r = usize::try_from(int(&n.attrs, "rank")?)
        .map_err(|_| Error::Format("markov_head: rank".into()))?;
    let bonus = matches!(n.attrs.get("bonus"), Some(AttrVal::Val(Val::Bool(true))));
    let numel = n
        .sig
        .weights
        .first()
        .map_or(0, |w| w.shape.iter().product::<u64>()) as usize;
    let (Some(a), Some(b)) = (weight(n, "w1")?, weight(n, "w2")?) else {
        return Err(Error::Format("markov_head: weights w1, w2".into()));
    };
    let l = loader(ld)?;
    let (w1, w2) = (l.dense(a, numel)?, l.dense(b, numel)?);
    Ok(Prep(Box::new(Pre { w1, w2, r, bonus })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_markov_head: foreign prep".into()))?;
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let x = pa.input(n, 0)?.a2()?;
    let ids = pa.input(n, 1)?.ids()?.to_vec();
    let ([t, v], device) = (x.dims(), x.device());
    let r = pre.r;
    if ids.len() != t || pre.w1.len() != v * r {
        return Err(Error::Format(
            "markov_head: rows of logits, ids or the weights disagree".into(),
        ));
    }
    let mut out = to_host(x)?;
    let (mut drafts, mut feat) = (vec![0u32; t], vec![0f32; t * r]);
    for sq in pa
        .pass
        .seqs
        .iter()
        .filter(|s| !s.rows.is_empty() && s.rows.end <= t)
    {
        let mut prev = ids[sq.rows.start] as usize;
        for i in sq.rows.clone() {
            if prev >= v {
                return Err(Error::Format(format!(
                    "markov_head: id {prev} outside the vocabulary {v}"
                )));
            }
            let e = &pre.w1[prev * r..(prev + 1) * r];
            feat[i * r..(i + 1) * r].copy_from_slice(e);
            let row = &mut out[i * v..(i + 1) * v];
            let skip = pre.bonus && i == sq.rows.start;
            if !skip {
                for (o, wr) in row.iter_mut().zip(pre.w2.chunks(r)) {
                    *o += wr.iter().zip(e).map(|(a, b)| a * b).sum::<f32>();
                }
            }
            let best = (0..v).fold(0, |b, j| if row[j] > row[b] { j } else { b });
            drafts[i] = best as u32;
            if !skip {
                prev = best;
            }
        }
    }
    pa.output(
        n,
        0,
        Dyn::A2(Tensor::from_data(TensorData::new(out, [t, v]), &device)),
    )?;
    pa.output(n, 1, Dyn::Ids(drafts))?;
    pa.output(
        n,
        2,
        Dyn::A2(Tensor::from_data(TensorData::new(feat, [t, r]), &device)),
    )?;
    Ok(Ran::Done)
}
