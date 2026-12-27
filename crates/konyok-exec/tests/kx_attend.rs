// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-attend): `attend` with `window`, `mask: window:N` and `scale` = `Brick::eval`, on the
//! cache `kv_append` filled.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_mdf::resolved::{AttrVal, StateTy, Val};

/// `kv_append(k, v)` then `attend(q)` with `attrs`, 2 kv heads of 16, 4 query heads, 7 rows.
fn case(attrs: &[(&str, AttrVal)]) -> Case {
    let mut ap = n("kv_append", a(&[]), &[2, 3]);
    ap.state = Some(0);
    let mut at = n("attend", a(attrs), &[1]);
    at.state = Some(0);
    let t = 7;
    let mut c = Case::new(
        vec![
            act(&[t, 4, 16], 1),
            act(&[t, 2, 16], 2),
            act(&[t, 2, 16], 3),
        ],
        vec![ap, at],
    );
    c.states = vec![StateTy::Kv {
        heads: 2,
        dim: 16,
        round: None,
    }];
    c
}

#[test]
fn window_attr() {
    check(&case(&[("window", i(3))]), 1e-5);
    check(&case(&[("mask", w("causal")), ("window", i(1))]), 1e-5);
}

#[test]
fn window_mask() {
    check(&case(&[("mask", w("window:3"))]), 1e-5);
}

#[test]
fn explicit_scale() {
    check(&case(&[("scale", f(0.3)), ("window", i(4))]), 1e-5);
    check(&case(&[("mask", w("none")), ("scale", f(0.3))]), 1e-5);
}

/// V12-07: `mask: none` (bidirectional) with the default scale.
#[test]
fn mask_none() {
    check(&case(&[("mask", w("none"))]), 1e-5);
}

/// V14-07 / V12-07: `attend(q, lim)` with `span: true` = `Brick::eval` (rows 1..4 one image span,
/// seen whole; with and without a window); lim = p + 1 is the causal attention.
#[test]
fn span_lim() {
    for (attrs, lim) in [
        (
            vec![("span", AttrVal::Val(Val::Bool(true)))],
            vec![1, 4, 4, 4, 5, 6, 7],
        ),
        (
            vec![("span", AttrVal::Val(Val::Bool(true))), ("window", i(2))],
            vec![1, 2, 5, 5, 5, 6, 7],
        ),
        (
            vec![("span", AttrVal::Val(Val::Bool(true)))],
            vec![1, 2, 3, 4, 5, 6, 7],
        ),
    ] {
        let mut c = case(&attrs);
        c.ins.push(ids(&lim));
        c.nodes[1].ins = vec![1, 4];
        check(&c, 1e-5);
    }
}
