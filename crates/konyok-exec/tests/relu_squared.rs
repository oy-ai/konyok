// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The `act` brick with `fn: relu_squared` (`y = max(x, 0)²`): the kernel against written
//! numbers, against the host reference function, and inside a gateless MLP
//! `linear → act → linear`.
//! Run: `KONYOK_EXEC_DEVICE=cpu cargo test --features konyok-backend/cube-cpu -p konyok-exec
//! --test relu_squared`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::ty::HostVal;

fn lin(i: usize, o: usize, input: u32, seed: u64) -> N {
    let mut x = n("linear", a(&[("out", i_(o))]), &[input]);
    x.w = vec![("w", vec![o as u64, i as u64], seeded(o * i, seed, 0.1))];
    x
}

fn i_(v: usize) -> konyok_mdf::resolved::AttrVal {
    i(v as i64)
}

fn act_node(input: u32) -> N {
    n("act", a(&[("fn", w("relu_squared"))]), &[input])
}

#[test]
fn known_values() {
    let c = Case::new(
        vec![HostVal::F32 {
            shape: vec![1, 8],
            data: vec![-3.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.0, 100.0],
        }],
        vec![act_node(1)],
    );
    let mut b = build(&c);
    let k = accepting(&b.g, 0);
    let m = single_match(&b.g, 0);
    run_kernel(&mut b, &c, k, &m);
    let got = b.e.vals[b.g.nodes[0].outs[0] as usize]
        .as_ref()
        .unwrap()
        .to_host()
        .unwrap();
    let want = HostVal::F32 {
        shape: vec![1, 8],
        data: vec![0.0, 0.0, 0.0, 0.0, 0.25, 1.0, 4.0, 10000.0],
    };
    same("known_values", &got, &want, 1e-6);
}

#[test]
fn kernel_equals_the_host_function() {
    check(&Case::new(vec![act(&[5, 64], 1)], vec![act_node(1)]), 1e-6);
}

#[test]
fn an_mlp_without_a_gate() {
    check(
        &Case::new(
            vec![act(&[4, 32], 2)],
            vec![lin(32, 128, 1, 11), act_node(2), lin(128, 32, 3, 12)],
        ),
        1e-4,
    );
}
