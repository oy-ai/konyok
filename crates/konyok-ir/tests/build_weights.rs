// SPDX-License-Identifier: Apache-2.0

//! I02: `build::weights`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::Graph;
use konyok_ir::build::weights;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::{BoundWeight, Val};
use konyok_mdf::schema::{Adapter, ExprText};

/// n0: w[4,8] required, b[4] optional; n1: g[8] required.
fn g() -> Graph {
    graph(
        1,
        vec![
            snode("lin", &[("w", &[4, 8], false), ("b", &[4], true)], None),
            snode("norm", &[("g", &[8], false)], None),
        ],
    )
}

fn r(ws: Vec<BoundWeight>) -> Resolved {
    resolved(vec![], ws, vec![])
}

#[test]
fn binds_in_slot_order() {
    let mut g = g();
    let r = r(vec![
        bw(1, "g", "norm", &[8]),
        bw(0, "b", "lin.b", &[4]),
        bw(0, "w", "lin.w", &[4, 8]),
    ]);
    weights(&mut g, &r).unwrap();
    assert_eq!(g.nodes[0].w, [Some(2), Some(1)]);
    assert_eq!(g.nodes[1].w, [Some(0)]);
}

#[test]
fn optional_absent_stays_none() {
    let mut g = g();
    let r = r(vec![
        bw(0, "w", "lin.w", &[4, 8]),
        absent(0, "b", "lin.b"),
        bw(1, "g", "norm", &[8]),
    ]);
    weights(&mut g, &r).unwrap();
    assert_eq!(g.nodes[0].w, [Some(0), None]);
}

#[test]
fn optional_slot_without_weight_is_fine() {
    let mut g = g();
    let r = r(vec![bw(0, "w", "lin.w", &[4, 8]), bw(1, "g", "norm", &[8])]);
    weights(&mut g, &r).unwrap();
    assert_eq!(g.nodes[0].w, [Some(0), None]);
}

#[test]
fn required_slot_without_file() {
    let mut g = g();
    let r = r(vec![absent(0, "w", "lin.w"), bw(1, "g", "norm", &[8])]);
    assert!(err_text(weights(&mut g, &r)).contains("lin.w"));
}

#[test]
fn required_slot_never_bound() {
    let mut g = g();
    let r = r(vec![bw(0, "w", "lin.w", &[4, 8])]);
    let s = err_text(weights(&mut g, &r));
    assert!(s.contains("norm") && s.contains('g'), "{s}");
}

#[test]
fn shape_mismatch() {
    let mut g = g();
    let r = r(vec![bw(0, "w", "lin.w", &[8, 4]), bw(1, "g", "norm", &[8])]);
    assert!(err_text(weights(&mut g, &r)).contains("lin.w"));
}

#[test]
fn unknown_slot() {
    let mut g = g();
    let r = r(vec![
        bw(0, "w", "lin.w", &[4, 8]),
        bw(1, "g", "norm", &[8]),
        bw(1, "beta", "norm.beta", &[8]),
    ]);
    assert!(err_text(weights(&mut g, &r)).contains("norm.beta"));
}

#[test]
fn every_mismatch_is_listed() {
    let mut g = g();
    let r = r(vec![
        bw(0, "w", "lin.w", &[4, 9]),
        bw(1, "g", "norm.g", &[7]),
    ]);
    let s = err_text(weights(&mut g, &r));
    assert!(s.contains("lin.w") && s.contains("norm.g"), "{s}");
}

#[test]
fn shape_after_via() {
    let mut g = g();
    let mut r = r(vec![
        via(
            bw(0, "w", "lin.w", &[32]),
            vec![Adapter::Reshape(vec![
                ExprText("4".into()),
                ExprText("e".into()),
            ])],
        ),
        bw(1, "g", "norm", &[8]),
    ]);
    r.hparams.0.insert("e".into(), Val::Int(8));
    weights(&mut g, &r).unwrap();
    assert_eq!(g.nodes[0].w, [Some(0), None]);
}

/// I02 re-spec (N01): a `concat` part no slot binds is typed from the source's tensor index
/// (`weights_in`); without it, the part is not found.
#[test]
fn concat_parts_from_the_index() {
    use konyok_ir::build::weights_in;
    use konyok_mdf::resolved::{TensorIndex, TensorInfo};
    use konyok_mdf::schema::TensorSpec;
    let mk = || {
        r(vec![
            via(
                bw(0, "w", "lin.w", &[3, 8]),
                vec![Adapter::Concat(vec![TensorSpec::Name(
                    "part.weight".into(),
                )])],
            ),
            bw(1, "g", "norm", &[8]),
        ])
    };
    let mut ti = TensorIndex::default();
    let ty = konyok_mdf::resolved::TensorTy {
        shape: vec![1, 8],
        ggml: konyok_core::GgmlType::F32,
    };
    ti.0.insert("part.weight".into(), TensorInfo { ty, bytes: 32 });
    let mut g1 = g();
    weights_in(&mut g1, &mk(), &ti).unwrap();
    assert_eq!(g1.nodes[0].w, [Some(0), None]);
    let mut g2 = g();
    assert!(err_text(weights(&mut g2, &mk())).contains("part.weight"));
}

/// N07 re-spec: LEADING 1 dims are equal (row-major `[n]` ≡ `[1, n]` ≡ `[1, 1, n]`, the same
/// bytes; GGUF `ne [n]` ≡ `[n, 1]`): a 1-D file binds a `linear out=1` slot `w[1, n]`
/// (qwen35moe `ffn_gate_inp_shexp`), and a `[1, n]` file binds a `[n]` slot. Trailing 1s are NOT
/// equal (`[n, 1]` = n rows of one value: another quantized layout), nor any other reshape.
#[test]
fn leading_one_dims_are_equal() {
    let gate = || graph(1, vec![snode("gate", &[("w", &[1, 8], false)], None)]);
    let vec8 = || graph(1, vec![snode("norm", &[("g", &[8], false)], None)]);
    for (mut g, file) in [
        (gate(), &[8][..]),
        (gate(), &[1, 8][..]),
        (gate(), &[1, 1, 8][..]),
        (vec8(), &[1, 8][..]),
        (vec8(), &[1, 1, 8][..]),
    ] {
        let r = r(vec![bw(0, g.nodes[0].sig.weights[0].slot, "x", file)]);
        weights(&mut g, &r).unwrap_or_else(|e| panic!("{file:?}: {e}"));
        assert_eq!(g.nodes[0].w, [Some(0)], "{file:?}");
    }
    for (mut g, file) in [
        (gate(), &[8, 1][..]),
        (gate(), &[2, 4][..]),
        (gate(), &[4][..]),
        (vec8(), &[8, 1][..]),
        (vec8(), &[2, 4][..]),
        (vec8(), &[1, 4, 2][..]),
    ] {
        let r = r(vec![bw(0, g.nodes[0].sig.weights[0].slot, "x", file)]);
        assert!(err_text(weights(&mut g, &r)).contains("x"), "{file:?}");
    }
}
