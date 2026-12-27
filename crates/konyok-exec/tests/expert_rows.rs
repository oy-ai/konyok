// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b GM1: `f/expert_rows.rs` (gemma4's host experts): `ExpertMatrix::matmul` equals a
//! dense decode of its rows, `Experts::route` is softmax → top-k (lowest id on ties) → renorm,
//! `dot` equals the serial sum.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_exec::f::expert_rows::{ExpertMatrix, Experts, GateUp, dot};
use konyok_quant::{QuantFormat, QuantRegistry};

/// `w` (row-major, rows of `cols`) in `fmt`'s blocks.
pub fn blocks(fmt: &dyn QuantFormat, w: &[f32]) -> Vec<u8> {
    if fmt.id() == "f32" {
        return w.iter().flat_map(|x| x.to_le_bytes()).collect();
    }
    let (be, bb) = (fmt.block_elems(), fmt.block_bytes());
    let mut out = vec![0u8; w.len() / be * bb];
    for (x, o) in w.chunks(be).zip(out.chunks_mut(bb)) {
        fmt.encode_block(x, o).unwrap();
    }
    out
}

fn matrix(fmt: &'static dyn QuantFormat, shape: [usize; 3], seed: u64) -> (ExpertMatrix, Vec<u8>) {
    let w = seeded(shape.iter().product(), seed, 0.5);
    let b = blocks(fmt, &w);
    let m = ExpertMatrix::new(
        "m".into(),
        fmt,
        shape,
        konyok_core::SharedBytes::from_vec(b.clone()),
    )
    .unwrap();
    (m, b)
}

#[test]
fn matmul_equals_dense_decode() {
    link();
    for id in ["f32", "q8_0"] {
        let fmt = QuantRegistry::require(id).unwrap();
        let (n_exp, rows, cols, n) = (3, 8, 64, 3);
        let (m, b) = matrix(fmt, [n_exp, rows, cols], 5);
        let rb = konyok_quant::row_bytes(fmt, cols).unwrap();
        let x = seeded(n * cols, 6, 1.0);
        for e in 0..n_exp {
            let y = m.matmul(e, &x, n).unwrap();
            assert_eq!(y.len(), n * rows, "{id}");
            for r in 0..rows {
                let at = (e * rows + r) * rb;
                let wr = konyok_quant::decode_row(fmt, &b[at..at + rb], cols).unwrap();
                for t in 0..n {
                    let want: f32 = wr.iter().zip(&x[t * cols..]).map(|(a, b)| a * b).sum();
                    let got = y[t * rows + r];
                    assert!(
                        (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "{id} e{e} r{r} t{t}"
                    );
                }
            }
        }
    }
}

#[test]
fn route_is_top_k_of_softmax_renormed() {
    link();
    let fmt = QuantRegistry::require("f32").unwrap();
    let ex = Experts {
        gate_up: GateUp::Merged(matrix(fmt, [4, 4, 8], 1).0),
        down: matrix(fmt, [4, 8, 2], 2).0,
        down_scale: vec![1.0; 4],
        n_used: 2,
        n_ff: 2,
        n_embd: 8,
    };
    assert_eq!(ex.n_expert(), 4);
    let r = ex.route(&[0.1, 2.0, -1.0, 2.0]);
    assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3]);
    for (_, w) in &r {
        assert!((w - 0.5).abs() < 1e-6, "{r:?}");
    }
    let r = ex.route(&[3.0, 1.0, 0.0, 2.0]);
    let p: Vec<f32> = [3.0f32, 2.0].iter().map(|l| l.exp()).collect();
    assert_eq!(r[0].0, 0);
    assert_eq!(r[1].0, 3);
    assert!((r[0].1 - p[0] / (p[0] + p[1])).abs() < 1e-6, "{r:?}");
}

#[test]
fn dot_matches_serial_sum() {
    let a: Vec<f32> = (0..37).map(|i| (i as f32) * 0.25 - 3.0).collect();
    let b: Vec<f32> = (0..37).map(|i| 1.0 - (i as f32) * 0.125).collect();
    let s: f64 = a
        .iter()
        .zip(&b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    assert!((f64::from(dot(&a, &b)) - s).abs() < 1e-3);
}
