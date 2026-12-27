// SPDX-License-Identifier: Apache-2.0

//! B17a `hc_mix`: attrs and types per kind; the values are in b_hc_mix_{sinkhorn,indep,lowrank}.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn hc_mix_infer_accepts() {
    ok(
        "hc_mix",
        "kind=sinkhorn iters=3 | a T,4,8 | a T,24 | fn 24,32; base 24; scale 3",
    );
    ok(
        "hc_mix",
        "iters=20 eps=1e-6 norm_eps=1e-6 | a T,4,8 | a T,24 | fn 24,32; base 24; scale 3",
    );
    ok(
        "hc_mix",
        "kind=indep mag=2 | a T,4,8 | a T,8 | fn 8,32; base 8; scale 2",
    );
    ok(
        "hc_mix",
        "kind=lowrank rank=2 | a T,4,8 | a T,36 | norm 32; down 2,32; up 32,2; inject 4,32",
    );
    ok(
        "hc_mix",
        "kind=lowrank rank=2 post=false | a T,4,8 | a T,32 | norm 32; down 2,32; up 32,2",
    );
    ok(
        "hc_mix",
        "kind=lowrank rank=2 post=true | a T,4,8 | a T,36 | norm 32; down 2,32; up 32,2; inject 4,32",
    );
}

#[test]
fn hc_mix_infer_rejects() {
    for (a, i) in [
        ("kind=sinkhorn", "a T,4,8"),
        ("kind=sinkhorn iters=0", "a T,4,8"),
        ("kind=sinkhorn iters=3 rank=2", "a T,4,8"),
        ("kind=sinkhorn iters=3 mag=2", "a T,4,8"),
        ("kind=indep iters=3", "a T,4,8"),
        ("kind=lowrank", "a T,4,8"),
        ("kind=lowrank rank=0", "a T,4,8"),
        ("kind=lowrank rank=2 post=1", "a T,4,8"),
        ("iters=3 post=false", "a T,4,8"),
        ("kind=indep post=true", "a T,4,8"),
        ("kind=other iters=3", "a T,4,8"),
        ("iters=3 eps=0", "a T,4,8"),
        ("iters=3 bogus=1", "a T,4,8"),
        ("iters=3", "a T,32"),
        ("iters=3", "ids T"),
        ("iters=3", "a T,4,8; a T,4,8"),
        ("iters=3", ""),
    ] {
        no("hc_mix", a, i);
    }
}

#[test]
fn hc_mix_eval_refuses_bad_weights() {
    let x = fv(&[2, 4, 8], rnd(64, 1));
    let (f, b, s) = (
        Wt::f32(&[24, 32], &rnd(768, 2)),
        Wt::f32(&[24], &rnd(24, 3)),
        Wt::f32(&[3], &rnd(3, 4)),
    );
    assert!(!fails(
        "hc_mix",
        "iters=3",
        std::slice::from_ref(&x),
        &[Some(&f), Some(&b), Some(&s)]
    ));
    let short = Wt::f32(&[23], &rnd(23, 5));
    assert!(fails(
        "hc_mix",
        "iters=3",
        std::slice::from_ref(&x),
        &[Some(&f), Some(&short), Some(&s)]
    ));
    assert!(fails("hc_mix", "iters=3", &[x], &[Some(&f), Some(&b)]));
}
