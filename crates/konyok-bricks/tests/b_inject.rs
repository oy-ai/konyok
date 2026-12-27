// SPDX-License-Identifier: Apache-2.0

//! V09 `inject`: encoder rows replace the rows of each run of placeholder ids (deepseek41
//! `vision/mod.rs:426–439` block layout, `Engine::forward_embd`); positions `sequential` or
//! `mrope` (mtmd `set_position_mrope_2d`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

const INS: &str = "ids T; a T,4; a T,4; ids T,4";

#[test]
fn inject_infer_accepts() {
    ok("inject", &format!("token=9 | {INS} | a T,4; ids T,4 | "));
    ok(
        "inject",
        &format!("token=9 layout=rows pos=mrope | {INS} | a T,4; ids T,4 | "),
    );
    ok(
        "inject",
        &format!(
            "token=9 layout=grid_newline pos=sequential | {INS} | a T,4; ids T,4 | start? 4; end? 4; newline? 4"
        ),
    );
    ok(
        "inject",
        "token=9 layout=grid_newline | ids T; a T,3,4; a T,4; pos T,4 | a T,3,4; ids T,4 | start? 4; end? 4; newline? 4",
    );
    ok(
        "inject",
        "token=9 | ids T; a T,2,4; a T,4; ids T,4 | a T,2,4; ids T,4 | ",
    );
}

#[test]
fn inject_infer_rejects() {
    for (a, i) in [
        ("", INS),
        ("token=-1", INS),
        ("token=4294967296", INS),
        ("token=9 layout=tiles", INS),
        ("token=9 pos=rope", INS),
        ("token=9 layout=grid_newline pos=mrope", INS),
        ("token=9 merge=2", INS),
        ("token=9", "ids T; a T,4; a T,6; ids T,4"),
        ("token=9", "ids T; a T,4; a T,4; ids T,3"),
        ("token=9", "a T,4; a T,4; ids T,4"),
        ("token=9", "a T,4; ids T; a T,4; ids T,4"),
        ("token=9", "ids T; a T,2,4; a T,2,4; ids T,4"),
        ("token=9", "ids T; a T,2,4; a T,5; ids T,4"),
        ("token=9", "ids T; a T,2,2,4; a T,4; ids T,4"),
        ("token=9", "ids T; a T,4; a T,4; pos T,3"),
    ] {
        no("inject", a, i);
    }
}

/// Encoder rows of one gh×gw image and its grid positions.
fn image(gh: usize, gw: usize, seed: u64) -> (Vec<f32>, Vec<u32>) {
    (
        rnd(gh * gw * 4, seed),
        (0..gh * gw)
            .flat_map(|n| [0, (n / gw) as u32, (n % gw) as u32, 0])
            .collect(),
    )
}

fn rows(x: &[f32], r: usize) -> &[f32] {
    &x[r * 4..(r + 1) * 4]
}

#[test]
fn inject_eval_matches_reference() {
    let ids = vec![1u32, 2, 9, 9, 9, 9, 9, 9, 3];
    let x = rnd(9 * 4, 71);
    let (e, epos) = image(2, 3, 72);
    let s = seqs(&[(9, 10)]);
    let ins = |ids: &[u32], e: &[f32], epos: &[u32]| {
        [
            uv(&[ids.len()], ids.to_vec()),
            fv(&[ids.len(), 4], x[..ids.len() * 4].to_vec()),
            fv(&[e.len() / 4, 4], e.to_vec()),
            uv(&[epos.len() / 4, 4], epos.to_vec()),
        ]
    };
    let want_x = [&x[..8], &e[..], &x[32..]].concat();
    let out = eval("inject", "token=9", &ins(&ids, &e, &epos), &[], None, &s).unwrap();
    assert_eq!(
        out,
        vec![
            fv(&[9, 4], want_x.clone()),
            uv(&[9, 4], (10..19).flat_map(|p| [p; 4]).collect())
        ]
    );
    let out = eval(
        "inject",
        "token=9 pos=mrope",
        &ins(&ids, &e, &epos),
        &[],
        None,
        &s,
    )
    .unwrap();
    let img = (0..6u32).flat_map(|n| [12, 12 + n / 3, 12 + n % 3, 0]);
    let pos: Vec<u32> = [10; 4]
        .into_iter()
        .chain([11; 4])
        .chain(img)
        .chain([15; 4])
        .collect();
    assert_eq!(out, vec![fv(&[9, 4], want_x), uv(&[9, 4], pos)]);
    let ids = vec![1u32, 9, 9, 9, 9, 9, 9, 9, 9];
    let (e, epos) = image(2, 2, 73);
    let (st, en, nl) = (
        Wt::f32(&[4], &rnd(4, 74)),
        Wt::f32(&[4], &rnd(4, 75)),
        Wt::f32(&[4], &rnd(4, 76)),
    );
    let out = eval(
        "inject",
        "token=9 layout=grid_newline",
        &ins(&ids, &e, &epos),
        &[Some(&st), Some(&en), Some(&nl)],
        None,
        &s,
    )
    .unwrap();
    let (stv, env, nlv) = (st.vals(), en.vals(), nl.vals());
    let want = [
        &x[..4],
        &stv,
        rows(&e, 0),
        rows(&e, 1),
        &nlv,
        rows(&e, 2),
        rows(&e, 3),
        &nlv,
        &env,
    ]
    .concat();
    assert_eq!(out[0], fv(&[9, 4], want));
    let ids = vec![9u32, 9, 5, 9, 9, 9, 9];
    let (e1, p1) = image(1, 2, 77);
    let (e2, p2) = image(2, 2, 78);
    let e = [e1.clone(), e2.clone()].concat();
    let s2 = seqs(&[(3, 0), (4, 0)]);
    let out = eval(
        "inject",
        "token=9",
        &ins(&ids, &e, &[p1.clone(), p2.clone()].concat()),
        &[],
        None,
        &s2,
    )
    .unwrap();
    assert_eq!(out[0], fv(&[7, 4], [&e1[..], &x[8..12], &e2[..]].concat()));
    assert!(
        eval(
            "inject",
            "token=9",
            &ins(&[1, 9, 9, 9, 9, 9, 3], &e1, &p1),
            &[],
            None,
            &seqs(&[(7, 0)])
        )
        .is_err()
    );
    assert!(
        eval(
            "inject",
            "token=9",
            &ins(&[9, 9, 1, 9, 9], &e1, &p1),
            &[],
            None,
            &seqs(&[(5, 0)])
        )
        .is_err()
    );
}

/// 3v NV1: positions start at `pos0 − shift` (rows minus positions consumed before the call).
#[test]
fn shift_moves_the_start() {
    let s = [SeqRows {
        rows: 0..1,
        pos0: 19,
        slot: 0,
        shift: 3,
    }];
    let ins = [
        uv(&[1], vec![1]),
        fv(&[1, 4], rnd(4, 90)),
        fv(&[0, 4], vec![]),
        uv(&[0, 4], vec![]),
    ];
    for a in ["token=9", "token=9 pos=mrope"] {
        let out = eval("inject", a, &ins, &[], None, &s).unwrap();
        assert_eq!(out[1], uv(&[1, 4], vec![16; 4]), "{a}");
    }
}

/// CFIX2: lanes (each lane of a block row takes the row) and the optional marker rows.
#[test]
fn inject_lanes_and_absent_markers() {
    let ids = vec![1u32, 9, 9, 3];
    let x = rnd(4 * 2 * 4, 81);
    let (e, epos) = image(1, 2, 82);
    let s = seqs(&[(4, 0)]);
    let ins = [
        uv(&[4], ids.clone()),
        fv(&[4, 2, 4], x.clone()),
        fv(&[2, 4], e.clone()),
        uv(&[2, 4], epos.clone()),
    ];
    let out = eval("inject", "token=9", &ins, &[], None, &s).unwrap();
    let want = [&x[..8], &e[..4], &e[..4], &e[4..], &e[4..], &x[24..]].concat();
    assert_eq!(out[0], fv(&[4, 2, 4], want));
    let text = [
        uv(&[2], vec![1, 3]),
        fv(&[2, 2, 4], x[..16].to_vec()),
        fv(&[0, 4], vec![]),
        uv(&[0, 4], vec![]),
    ];
    let out = eval(
        "inject",
        "token=9 layout=grid_newline",
        &text,
        &[None, None, None],
        None,
        &seqs(&[(2, 5)]),
    )
    .unwrap();
    assert_eq!(out[0], fv(&[2, 2, 4], x[..16].to_vec()));
    let ids = vec![9u32; 5];
    let img = [
        uv(&[5], ids),
        fv(&[5, 4], x[..20].to_vec()),
        fv(&[2, 4], e),
        uv(&[2, 4], epos),
    ];
    assert!(
        eval(
            "inject",
            "token=9 layout=grid_newline",
            &img,
            &[None, None, None],
            None,
            &seqs(&[(5, 0)])
        )
        .is_err()
    );
}

/// V14-05: `span` adds a third output `lim ids[T]`.
#[test]
fn inject_span_infer() {
    ok(
        "inject",
        "token=9 span=bidir | ids T; a T,4; a T,4; pos T,4 | a T,4; ids T,4; ids T | ",
    );
    ok(
        "inject",
        "token=9 span=causal | ids T; a T,4; a T,4; ids T,4 | a T,4; ids T,4; ids T | ",
    );
    no(
        "inject",
        "token=9 span=full",
        "ids T; a T,4; a T,4; ids T,4",
    );
    no("inject", "token=9 span=1", "ids T; a T,4; a T,4; ids T,4");
}

/// V14-06: lim = cache row + 1, and with bidir every row of an image run = the run's end (the
/// rows of a gemma4v image see the whole image: hh fork 1f6ad5da `tools/mtmd/mtmd.cpp:2107–2119`,
/// `mtmd-helper.cpp:166–167`); cache rows count from pos0, not pos0 − shift.
#[test]
fn inject_span_lim() {
    let ids = vec![1u32, 9, 9, 9, 9, 2, 3, 9, 9];
    let x = rnd(9 * 4, 85);
    let (e1, p1) = image(2, 2, 86);
    let (e2, p2) = image(1, 2, 87);
    let ins = [
        uv(&[9], ids),
        fv(&[9, 4], x),
        fv(&[6, 4], [e1, e2].concat()),
        uv(&[6, 4], [p1, p2].concat()),
    ];
    let mut s = seqs(&[(6, 10), (3, 0)]);
    s[0].shift = 2;
    let base = eval("inject", "token=9", &ins, &[], None, &s).unwrap();
    for (a, lim) in [
        (
            "token=9 span=bidir",
            vec![11u32, 15, 15, 15, 15, 16, 1, 3, 3],
        ),
        ("token=9 span=causal", vec![11, 12, 13, 14, 15, 16, 1, 2, 3]),
    ] {
        let out = eval("inject", a, &ins, &[], None, &s).unwrap();
        assert_eq!(out[..2], base[..], "{a}: x and pos unchanged");
        assert_eq!(out[2], uv(&[9], lim), "{a}");
    }
}
