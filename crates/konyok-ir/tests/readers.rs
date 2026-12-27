// SPDX-License-Identifier: Apache-2.0

//! I05: `graph::readers`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::NodeId;
use konyok_ir::graph::readers;

fn plain(g: &konyok_ir::Graph) -> Vec<Vec<NodeId>> {
    readers(g).into_iter().map(|r| r.to_vec()).collect()
}

#[test]
fn ffn_readers() {
    assert_eq!(
        plain(&ffn()),
        vec![
            vec![0],
            vec![1, 6],
            vec![2, 3],
            vec![4],
            vec![4],
            vec![5],
            vec![6],
            vec![7],
            vec![],
        ]
    );
}

#[test]
fn a_double_read_is_listed_once() {
    let g = graph(3, vec![gnode("t_add", "sq", &[1, 1], &[2])]);
    assert_eq!(plain(&g), vec![vec![], vec![0], vec![]]);
}

#[test]
fn ascending_regardless_of_input_order() {
    let g = graph(
        4,
        vec![
            gnode("t_add", "a", &[2, 1], &[3]),
            gnode("t_norm", "b", &[1], &[2]),
        ],
    );
    assert_eq!(plain(&g), vec![vec![], vec![0, 1], vec![0], vec![]]);
}

#[test]
fn one_entry_per_value() {
    assert!(plain(&graph(5, vec![])).iter().all(Vec::is_empty));
    assert_eq!(readers(&graph(5, vec![])).len(), 5);
}
