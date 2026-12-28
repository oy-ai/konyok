// SPDX-License-Identifier: Apache-2.0

//! `gdp`: infer accepts and refuses, eval against plain f64 loops written here (decay once per
//! token, R delta-rule steps, read-out) over a prior state and a window, and the key-head
//! sharing rule (value head h reads key head h / (Hv/Hk)).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn infer_accepts() {
    ok(
        "gdp",
        "k_heads=2 v_heads=4 k_dim=8 v_dim=4 steps=3 | a T,112; a T,4; a T,12 | a T,16 | dt 4; a 4 | rec",
    );
    ok(
        "gdp",
        "k_heads=1 v_heads=1 k_dim=8 v_dim=4 steps=1 eps=1e-6 | a T,20; a T,1; a T,1 | a T,4 | dt 1; a 1 | rec",
    );
}

#[test]
fn infer_rejects() {
    for (a, i) in [
        (
            "k_heads=2 v_heads=3 k_dim=8 v_dim=4 steps=3",
            "a T,112; a T,4; a T,12",
        ),
        (
            "k_heads=2 v_heads=4 k_dim=8 v_dim=4 steps=0",
            "a T,112; a T,4; a T,12",
        ),
        (
            "k_heads=2 v_heads=4 k_dim=8 v_dim=4 steps=3",
            "a T,111; a T,4; a T,12",
        ),
        (
            "k_heads=2 v_heads=4 k_dim=8 v_dim=4 steps=3",
            "a T,112; a T,4; a T,4",
        ),
        (
            "k_heads=2 v_heads=4 k_dim=8 v_dim=4",
            "a T,112; a T,4; a T,12",
        ),
    ] {
        no("gdp", a, i);
    }
}

fn soft_plus(value: f64) -> f64 {
    (1.0 + value.exp()).ln()
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn l2_row(row: &[f32], eps: f64) -> Vec<f64> {
    let values: Vec<f64> = row.iter().map(|value| *value as f64).collect();
    let total: f64 = values.iter().map(|value| value * value).sum();
    let scale = 1.0 / (total + eps).sqrt();
    values.iter().map(|value| value * scale).collect()
}

#[allow(clippy::too_many_arguments)]
fn plain(
    rows: std::ops::Range<usize>,
    c: &[f32],
    al: &[f32],
    be: &[f32],
    dt: &[f32],
    a: &[f32],
    state: &[f32],
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    steps: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f32>) {
    let width = steps * value_heads * value_dim + (steps + 1) * key_heads * key_dim;
    let rep = value_heads / key_heads;
    let scale = 1.0 / (key_dim as f64).sqrt();
    let value_span = steps * value_heads * value_dim;
    let mut m: Vec<f64> = state.iter().map(|value| *value as f64).collect();
    let mut out = vec![];
    for (offset, token_row) in c[rows.start * width..rows.end * width]
        .chunks(width)
        .enumerate()
    {
        let token = rows.start + offset;
        for head in 0..value_heads {
            let log_decay =
                a[head] as f64 * soft_plus(al[token * value_heads + head] as f64 + dt[head] as f64);
            let decay = log_decay.exp();
            let base = (head * value_dim * key_dim)..((head + 1) * value_dim * key_dim);
            m[base].iter_mut().for_each(|value| *value *= decay);
        }
        for step in 0..steps {
            for head in 0..value_heads {
                let key = l2_row(
                    &token_row[value_span + step * key_heads * key_dim + (head / rep) * key_dim..]
                        [..key_dim],
                    eps,
                );
                let beta = sigmoid(be[(token * steps + step) * value_heads + head] as f64);
                for j in 0..value_dim {
                    let state_row = &mut m
                        [(head * value_dim + j) * key_dim..(head * value_dim + j + 1) * key_dim];
                    let dot: f64 = state_row.iter().zip(&key).map(|(x, k)| x * k).sum();
                    let delta = beta
                        * (token_row[step * value_heads * value_dim + head * value_dim + j] as f64
                            - dot);
                    state_row
                        .iter_mut()
                        .zip(&key)
                        .for_each(|(x, k)| *x += delta * k);
                }
            }
        }
        for head in 0..value_heads {
            let query = l2_row(
                &token_row[width - key_heads * key_dim + (head / rep) * key_dim..][..key_dim],
                eps,
            );
            for j in 0..value_dim {
                let state_row =
                    &m[(head * value_dim + j) * key_dim..(head * value_dim + j + 1) * key_dim];
                let dot: f64 = state_row.iter().zip(&query).map(|(x, k)| x * k).sum();
                out.push(dot * scale);
            }
        }
    }
    (out, m.iter().map(|value| *value as f32).collect())
}

#[test]
fn gdp_matches_a_plain_loop() {
    let (key_heads, value_heads, key_dim, value_dim, steps) = (2, 4, 8, 4, 3);
    let eps = 1e-6f64;
    let width = steps * value_heads * value_dim + (steps + 1) * key_heads * key_dim;
    let cells = value_heads * value_dim * key_dim;
    let c = rnd(5 * width, 71);
    let al = rnd(5 * value_heads, 72);
    let be = rnd(5 * steps * value_heads, 73);
    let dt = Wt::f32(&[value_heads as u64], &rnd(value_heads, 74));
    let a = Wt::f32(&[value_heads as u64], &rnd(value_heads, 75));
    let win = rnd(6, 76);
    let prior = rnd(cells, 77);
    let mut st = HostState {
        per_seq: vec![
            [win.clone(), vec![0.0; cells]].concat(),
            [win.clone(), prior.clone()].concat(),
        ],
    };
    let s = seqs(&[(3, 0), (2, 3)]);
    let ins = [
        fv(&[5, width], c.clone()),
        fv(&[5, value_heads], al.clone()),
        fv(&[5, steps * value_heads], be.clone()),
    ];
    let out = eval(
        "gdp",
        "k_heads=2 v_heads=4 k_dim=8 v_dim=4 steps=3 eps=1e-6",
        &ins,
        &[Some(&dt), Some(&a)],
        Some(&mut st),
        &s,
    )
    .unwrap();
    let (dt_values, a_values) = (dt.vals(), a.vals());
    let (mut y, mut states) = (vec![], vec![]);
    for (rows, state) in [(0..3, vec![0.0; cells]), (3..5, prior)] {
        let (o, next) = plain(
            rows,
            &c,
            &al,
            &be,
            &dt_values,
            &a_values,
            &state,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            steps,
            eps,
        );
        y.extend(o);
        states.push([win.clone(), next].concat());
    }
    let expected: Vec<f32> = y.iter().map(|value| *value as f32).collect();
    let (shape, got) = f32_of(&out[0]);
    assert_eq!(shape, &[5, value_heads * value_dim][..]);
    close(got, &expected, 1e-5);
    for (slot, want) in states.iter().enumerate() {
        close(&st.per_seq[slot][win.len()..], &want[win.len()..], 1e-5);
        assert_eq!(&st.per_seq[slot][..win.len()], &want[..win.len()]);
    }
}

#[test]
fn neighboring_value_heads_share_a_key_head() {
    let (key_heads, value_heads, key_dim, value_dim, steps) = (2, 4, 8, 4, 3);
    let width = steps * value_heads * value_dim + (steps + 1) * key_heads * key_dim;
    let cells = value_heads * value_dim * key_dim;
    let mut c = rnd(width, 91);
    let al = rnd(value_heads, 92);
    let be = rnd(steps * value_heads, 93);
    let dt = Wt::f32(&[value_heads as u64], &rnd(value_heads, 94));
    let a = Wt::f32(&[value_heads as u64], &rnd(value_heads, 95));
    let query_start = width - key_heads * key_dim;
    for head in 1..key_heads {
        for dim in 0..key_dim {
            c[query_start + head * key_dim + dim] = 0.0;
        }
    }
    let mut st = HostState {
        per_seq: vec![vec![0.0; cells]],
    };
    let ins = [
        fv(&[1, width], c),
        fv(&[1, value_heads], al),
        fv(&[1, steps * value_heads], be),
    ];
    let out = eval(
        "gdp",
        "k_heads=2 v_heads=4 k_dim=8 v_dim=4 steps=3 eps=1e-6",
        &ins,
        &[Some(&dt), Some(&a)],
        Some(&mut st),
        &seqs(&[(1, 0)]),
    )
    .unwrap();
    let (_, got) = f32_of(&out[0]);
    for head in 0..value_heads {
        let head_out = &got[head * value_dim..(head + 1) * value_dim];
        if head / (value_heads / key_heads) == 1 {
            assert!(head_out.iter().all(|value| *value == 0.0));
        } else {
            assert!(head_out.iter().any(|value| *value != 0.0));
        }
    }
}
