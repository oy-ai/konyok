// SPDX-License-Identifier: Apache-2.0

//! I06: `pat::find` on the graph `common::ffn()`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::pat::find;
use konyok_ir::{MNode, Match, NodeId, Pat};

const X: Pat = Pat::Any("x");
const GATE: Pat = Pat::Op {
    brick: "t_linear",
    args: &[X],
    bind: "gate",
    export: false,
};
const UP: Pat = Pat::Op {
    brick: "t_linear",
    args: &[X],
    bind: "up",
    export: false,
};
const GLU: Pat = Pat::Op {
    brick: "t_glu",
    args: &[GATE, UP],
    bind: "glu",
    export: false,
};
const FFN: Pat = Pat::Op {
    brick: "t_linear",
    args: &[GLU],
    bind: "down",
    export: false,
};
const ADD: Pat = Pat::Op {
    brick: "t_add",
    args: &[Pat::Any("a"), Pat::Any("b")],
    bind: "add",
    export: true,
};
const NORM_LEAD: Pat = Pat::Op {
    brick: "t_norm",
    args: &[Pat::Opt(&ADD)],
    bind: "norm",
    export: false,
};
const FAN: Pat = Pat::Fan("t_linear");

fn none() -> Vec<bool> {
    vec![false; 8]
}

fn used(ids: &[NodeId]) -> Vec<bool> {
    let mut u = none();
    for &i in ids {
        u[i as usize] = true;
    }
    u
}

fn mn(bind: &'static str, id: NodeId, export: bool) -> MNode {
    MNode { bind, id, export }
}

#[test]
fn ffn_matches_at_down() {
    let m = find(&ffn(), &FFN, 5, &none()).unwrap();
    assert_eq!(
        m,
        Match {
            root: 5,
            nodes: vec![
                mn("down", 5, false),
                mn("glu", 4, false),
                mn("gate", 2, false),
                mn("up", 3, false)
            ],
            vals: vec![("x", 2)],
        }
    );
}

#[test]
fn wrong_op_at_root() {
    assert_eq!(find(&ffn(), &FFN, 6, &none()), None);
    assert_eq!(find(&ffn(), &FFN, 2, &none()), None);
}

#[test]
fn used_nodes_do_not_match() {
    assert_eq!(find(&ffn(), &FFN, 5, &used(&[3])), None);
    assert_eq!(find(&ffn(), &FFN, 5, &used(&[5])), None);
}

#[test]
fn a_name_bound_twice_must_be_one_value() {
    const SAME: Pat = Pat::Op {
        brick: "t_glu",
        args: &[X, X],
        bind: "glu",
        export: false,
    };
    assert_eq!(find(&ffn(), &SAME, 4, &none()), None);
    let mut g = ffn();
    g.nodes[4].ins = vec![3, 3];
    assert_eq!(find(&g, &SAME, 4, &none()).unwrap().vals, vec![("x", 3)]);
}

#[test]
fn opt_taken_when_it_matches() {
    let m = find(&ffn(), &NORM_LEAD, 7, &none()).unwrap();
    assert_eq!(m.nodes, vec![mn("norm", 7, false), mn("add", 6, true)]);
    assert_eq!(m.vals, vec![("a", 1), ("b", 6)]);
}

#[test]
fn opt_skipped_otherwise() {
    let m = find(&ffn(), &NORM_LEAD, 1, &none()).unwrap();
    assert_eq!(m.nodes, vec![mn("norm", 1, false)]);
    assert!(m.vals.is_empty());
    let m = find(&ffn(), &NORM_LEAD, 7, &used(&[6])).unwrap();
    assert_eq!(m.nodes, vec![mn("norm", 7, false)]);
}

#[test]
fn arg_count_must_equal_input_count() {
    const ADD1: Pat = Pat::Op {
        brick: "t_add",
        args: &[X],
        bind: "add",
        export: false,
    };
    assert_eq!(find(&ffn(), &ADD1, 6, &none()), None);
}

#[test]
fn op_on_a_graph_input_fails() {
    const EMB: Pat = Pat::Op {
        brick: "t_embed",
        args: &[GATE],
        bind: "e",
        export: false,
    };
    assert_eq!(find(&ffn(), &EMB, 0, &none()), None);
}

#[test]
fn fan_collects_siblings() {
    let m = find(&ffn(), &FAN, 3, &none()).unwrap();
    assert_eq!(m.root, 3);
    assert_eq!(
        m.nodes,
        vec![mn("t_linear", 3, true), mn("t_linear", 2, true)]
    );
    assert_eq!(m.vals, vec![("in", 2)]);
    let m = find(&ffn(), &FAN, 5, &none()).unwrap();
    assert_eq!(m.nodes, vec![mn("t_linear", 5, true)]);
    let m = find(&ffn(), &FAN, 3, &used(&[2])).unwrap();
    assert_eq!(m.nodes.len(), 1);
    assert_eq!(find(&ffn(), &FAN, 4, &none()), None);
}

#[test]
fn fan_below_the_top_never_matches() {
    const IN: Pat = Pat::Op {
        brick: "t_glu",
        args: &[FAN, X],
        bind: "glu",
        export: false,
    };
    assert_eq!(find(&ffn(), &IN, 4, &none()), None);
}

/// 3v NV1 `Pat::Rest`: as the last arg of an `Op` it takes zero or more further inputs, unbound.
#[test]
fn rest_matches_zero_and_one_extra() {
    const LIN: Pat = Pat::Op {
        brick: "t_linear",
        args: &[X, Pat::Rest],
        bind: "lin",
        export: false,
    };
    let m = find(&ffn(), &LIN, 2, &none()).unwrap();
    assert_eq!(m.nodes, vec![mn("lin", 2, false)]);
    assert_eq!(m.vals, vec![("x", 2)]);
    const ADD_REST: Pat = Pat::Op {
        brick: "t_add",
        args: &[Pat::Any("a"), Pat::Rest],
        bind: "add",
        export: false,
    };
    let m = find(&ffn(), &ADD_REST, 6, &none()).unwrap();
    assert_eq!(m.nodes, vec![mn("add", 6, false)]);
    assert_eq!(m.vals, vec![("a", 1)]);
    const ONLY: Pat = Pat::Op {
        brick: "t_add",
        args: &[Pat::Rest],
        bind: "add",
        export: false,
    };
    assert_eq!(find(&ffn(), &ONLY, 6, &none()).unwrap().vals, vec![]);
    const TOO_MANY: Pat = Pat::Op {
        brick: "t_linear",
        args: &[X, X, Pat::Rest],
        bind: "lin",
        export: false,
    };
    assert_eq!(find(&ffn(), &TOO_MANY, 2, &none()), None);
    const WRONG: Pat = Pat::Op {
        brick: "t_add",
        args: &[GATE, Pat::Rest],
        bind: "add",
        export: false,
    };
    assert_eq!(find(&ffn(), &WRONG, 6, &none()), None);
}

/// `Pat::Rest` anywhere but the last arg of an `Op` never matches.
#[test]
fn rest_only_last() {
    const MID: Pat = Pat::Op {
        brick: "t_add",
        args: &[Pat::Rest, Pat::Any("b")],
        bind: "add",
        export: false,
    };
    assert_eq!(find(&ffn(), &MID, 6, &none()), None);
    assert_eq!(find(&ffn(), &Pat::Rest, 6, &none()), None);
    const IN_OPT: Pat = Pat::Op {
        brick: "t_norm",
        args: &[Pat::Opt(&Pat::Rest)],
        bind: "norm",
        export: false,
    };
    assert_eq!(
        find(&ffn(), &IN_OPT, 7, &none()).unwrap().nodes,
        vec![mn("norm", 7, false)]
    );
}
