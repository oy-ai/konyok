// SPDX-License-Identifier: Apache-2.0

//! B19b `index` keys=rows against the lightning indexer (deepseek41 model.rs `index_topk`, without the
//! candidate blocks): score_j = sum_h relu(q_h . k_j) * w_h, w = proj.x / sqrt(dim*heads), top K of the
//! `(pos+1)/ratio` visible rows (all when fewer), rows read at offset `off` of the `Rows` state.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

const MAX: u32 = u32::MAX;

#[test]
fn index_topk_matches_reference() {
    let (h, d, k, ratio, rw, off) = (2usize, 4usize, 2usize, 2usize, 6usize, 2usize);
    let (rq, e, t, pos0, n_rows) = (6usize, 10usize, 3usize, 4usize, 3usize);
    let (qr, x) = (rnd(t * rq, 70), rnd(t * e, 71));
    let (wq, wp) = (rnd(h * d * rq, 72), rnd(h * e, 73));
    let rows = rnd(n_rows * rw, 74);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let mut want = Vec::new();
    for r in 0..t {
        let nv = (pos0 + r + 1) / ratio;
        let q: Vec<f32> = (0..h * d)
            .map(|i| dot(&wq[i * rq..(i + 1) * rq], &qr[r * rq..(r + 1) * rq]))
            .collect();
        let w: Vec<f32> = (0..h)
            .map(|i| dot(&wp[i * e..(i + 1) * e], &x[r * e..(r + 1) * e]) / ((d * h) as f32).sqrt())
            .collect();
        let score: Vec<f32> = (0..nv)
            .map(|j| {
                (0..h)
                    .map(|i| {
                        dot(
                            &q[i * d..(i + 1) * d],
                            &rows[j * rw + off..j * rw + off + d],
                        )
                        .max(0.0)
                            * w[i]
                    })
                    .sum()
            })
            .collect();
        let mut pick: Vec<usize> = (0..nv).collect();
        pick.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
        pick.truncate(k);
        pick.sort_unstable();
        want.push(pick.len() as u32);
        want.extend(pick.iter().map(|&p| p as u32));
        want.extend((pick.len()..k).map(|_| MAX));
    }
    let ws = [Wt::f32(&[8, 6], &wq), Wt::f32(&[2, 10], &wp)];
    let mut st = HostState {
        per_seq: vec![rows.clone()],
    };
    let attrs = "heads=2 dim=4 top_k=2 ratio=2 row_w=6 off=2";
    let out = eval(
        "index",
        attrs,
        &[fv(&[t, rq], qr.clone()), fv(&[t, e], x.clone())],
        &[Some(&ws[0]), Some(&ws[1])],
        Some(&mut st),
        &seqs(&[(t, pos0)]),
    )
    .unwrap();
    assert_eq!(u32_of(&out[0]), (&[t, 1 + k][..], &want[..]));
    let (qr2, x2) = (qr, x);
    assert_eq!(
        st.per_seq[0], rows,
        "index reads the state, never writes it"
    );
    let again = eval(
        "index",
        attrs,
        &[fv(&[t, rq], qr2), fv(&[t, e], x2), uv(&[1], vec![7])],
        &[Some(&ws[0]), Some(&ws[1])],
        Some(&mut st),
        &seqs(&[(t, pos0)]),
    )
    .unwrap();
    assert_eq!(again, out);
}

/// Cross-layer candidate blocks (ds `cand_src`, decision Q6: a synthetic twin): node A (the source) is not
/// restricted and exports its block picks; node B reads them and keeps only rows of those blocks.
#[test]
fn index_topk_candidate_blocks_restrict_later_nodes_only() {
    let (h, d, k, bs, nb) = (2usize, 4usize, 2usize, 2usize, 2usize);
    let (rq, e, t, pos0, n_rows) = (6usize, 10usize, 2usize, 7usize, 9usize);
    let rows = rnd(n_rows * d, 90);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let scores = |wq: &[f32], wp: &[f32], qr: &[f32], x: &[f32], r: usize| -> Vec<f32> {
        let q: Vec<f32> = (0..h * d)
            .map(|i| dot(&wq[i * rq..(i + 1) * rq], &qr[r * rq..(r + 1) * rq]))
            .collect();
        let w: Vec<f32> = (0..h)
            .map(|i| dot(&wp[i * e..(i + 1) * e], &x[r * e..(r + 1) * e]) / ((d * h) as f32).sqrt())
            .collect();
        (0..pos0 + r + 1)
            .map(|j| {
                (0..h)
                    .map(|i| dot(&q[i * d..(i + 1) * d], &rows[j * d..(j + 1) * d]).max(0.0) * w[i])
                    .sum()
            })
            .collect()
    };
    let top = |s: &[f32], keep: &dyn Fn(usize) -> bool| -> Vec<u32> {
        let mut p: Vec<usize> = (0..s.len()).filter(|&j| keep(j)).collect();
        p.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
        p.truncate(k);
        p.sort_unstable();
        [
            vec![p.len() as u32],
            p.iter().map(|&j| j as u32).collect(),
            vec![u32::MAX; k - p.len()],
        ]
        .concat()
    };
    let blocks = |s: &[f32]| -> Vec<u32> {
        let n = s.len().div_ceil(bs);
        let mut m: Vec<(f32, usize)> = (0..n)
            .map(|b| {
                (
                    s[b * bs..((b + 1) * bs).min(s.len())]
                        .iter()
                        .copied()
                        .fold(f32::MIN, f32::max),
                    b,
                )
            })
            .collect();
        m[n - 1].0 += 1e30;
        m.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut p: Vec<u32> = m[..nb].iter().map(|x| x.1 as u32).collect();
        p.sort_unstable();
        [vec![nb as u32], p].concat()
    };
    let (qa, xa, wqa, wpa) = (
        rnd(t * rq, 91),
        rnd(t * e, 92),
        rnd(h * d * rq, 93),
        rnd(h * e, 94),
    );
    let (qb, xb, wqb, wpb) = (
        rnd(t * rq, 95),
        rnd(t * e, 96),
        rnd(h * d * rq, 97),
        rnd(h * e, 98),
    );
    let (mut want_a, mut want_p, mut want_b, mut free_b) = (vec![], vec![], vec![], vec![]);
    for r in 0..t {
        let (sa, sb) = (
            scores(&wqa, &wpa, &qa, &xa, r),
            scores(&wqb, &wpb, &qb, &xb, r),
        );
        let p = blocks(&sa);
        want_a.extend(top(&sa, &|_| true));
        want_b.extend(top(&sb, &|j| p[1..].contains(&((j / bs) as u32))));
        free_b.extend(top(&sb, &|_| true));
        want_p.extend(p);
    }
    assert_ne!(want_b, free_b, "the seeds must make the restriction matter");
    let attrs = "heads=2 dim=4 top_k=2 cand_bs=2 cand_blocks=2";
    let mut st = HostState {
        per_seq: vec![rows.clone()],
    };
    let (wa, wb) = (
        [Wt::f32(&[8, 6], &wqa), Wt::f32(&[2, 10], &wpa)],
        [Wt::f32(&[8, 6], &wqb), Wt::f32(&[2, 10], &wpb)],
    );
    let a = eval(
        "index",
        attrs,
        &[fv(&[t, rq], qa), fv(&[t, e], xa)],
        &[Some(&wa[0]), Some(&wa[1])],
        Some(&mut st),
        &seqs(&[(t, pos0)]),
    )
    .unwrap();
    assert_eq!(
        u32_of(&a[0]),
        (&[t, 1 + k][..], &want_a[..]),
        "the source is not restricted"
    );
    assert_eq!(
        u32_of(&a[1]),
        (&[t, 1 + nb][..], &want_p[..]),
        "the source's block picks"
    );
    let b = eval(
        "index",
        attrs,
        &[fv(&[t, rq], qb), fv(&[t, e], xb), a[1].clone()],
        &[Some(&wb[0]), Some(&wb[1])],
        Some(&mut st),
        &seqs(&[(t, pos0)]),
    )
    .unwrap();
    assert_eq!(b.len(), 1);
    assert_eq!(
        u32_of(&b[0]),
        (&[t, 1 + k][..], &want_b[..]),
        "the user keeps the source's blocks only"
    );
}

/// `sel` (N07 re-spec, docs/m3-seams.md "compressed rows (ds)"): the first `off` values of each picked row of the bound
/// `Rows` state, in idx order, zero past the count; here over the f16 rows of a `kv_compress` with the indexer key.
#[test]
fn index_sel_is_the_picked_rows() {
    let (e, dim, idim, k, t) = (5usize, 4usize, 2usize, 2usize, 7usize);
    let ws = [
        Wt::f32(&[4, 5], &rnd(dim * e, 100)),
        Wt::f32(&[4, 5], &rnd(dim * e, 101)),
        Wt::f32(&[4], &rnd(dim, 102)),
        Wt::f32(&[2, 4], &rnd(idim * dim, 103)),
        Wt::f32(&[2], &rnd(idim, 104)),
    ];
    let x = rnd(t * e, 105);
    let mut st = HostState {
        per_seq: vec![vec![]],
    };
    let s = seqs(&[(t, 0)]);
    let ck = eval(
        "kv_compress",
        "ratio=2 dim=4 idx_dim=2 n_rot=2 round=f16",
        &[fv(&[t, e], x.clone())],
        &ws.iter().map(Some).collect::<Vec<_>>(),
        Some(&mut st),
        &s,
    )
    .unwrap();
    let wi = [
        Wt::f32(&[4, 3], &rnd(12, 106)),
        Wt::f32(&[2, 5], &rnd(10, 107)),
    ];
    let base = "heads=2 dim=2 top_k=2 ratio=2 row_w=6 off=4";
    let ins = [fv(&[t, 3], rnd(t * 3, 108)), fv(&[t, e], x), ck[0].clone()];
    let run = |attrs: &str, st: &mut HostState| {
        eval(
            "index",
            attrs,
            &ins,
            &[Some(&wi[0]), Some(&wi[1])],
            Some(st),
            &s,
        )
        .unwrap()
    };
    let plain = run(base, &mut st);
    let out = run(&format!("{base} sel=true"), &mut st);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0], plain[0], "sel does not change the picks");
    let (idx, (shape, sel)) = (u32_of(&out[0]).1, f32_of(&out[1]));
    assert_eq!(shape, [t, k, dim]);
    let rows = &st.per_seq[0];
    for r in 0..t {
        let n = idx[r * (1 + k)] as usize;
        for slot in 0..k {
            let got = &sel[(r * k + slot) * dim..(r * k + slot + 1) * dim];
            if slot < n {
                let j = idx[r * (1 + k) + 1 + slot] as usize;
                assert_eq!(got, &rows[j * 6..j * 6 + dim], "row {r} slot {slot}");
                assert!(got.iter().all(|v| half::f16::from_f32(*v).to_f32() == *v));
            } else {
                assert!(
                    got.iter().all(|v| *v == 0.0),
                    "row {r} slot {slot} past the count"
                );
            }
        }
    }
    assert_eq!(idx[0], 0, "position 0 sees no row: count 0, sel all zero");
    assert!(
        idx[(t - 1) * (1 + k)] as usize == k,
        "the last row picks top_k of 3 rows"
    );
}
