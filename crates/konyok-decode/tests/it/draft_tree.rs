// SPDX-License-Identifier: Apache-2.0

//! `konyok_decode::draft_tree::best_tree`: the `rows` most likely draft guesses as a tree, chosen
//! by the product of the chances along each path.

use konyok_decode::draft_tree::{Guess, best_tree};
use konyok_tokenizer::TokenId;

type Shape = Vec<(TokenId, Option<usize>, usize)>;

fn shape(tree: &[konyok_decode::draft_tree::Node]) -> Shape {
    tree.iter()
        .map(|node| (node.token, node.parent, node.depth))
        .collect()
}

#[test]
fn one_guess_per_level_is_a_chain() {
    let levels = vec![
        vec![Guess {
            token: 10,
            chance: 0.9,
        }],
        vec![Guess {
            token: 11,
            chance: 0.8,
        }],
        vec![Guess {
            token: 12,
            chance: 0.7,
        }],
    ];
    let tree = best_tree(&levels, 3);
    assert_eq!(
        shape(&tree),
        vec![(10, None, 0), (11, Some(0), 1), (12, Some(1), 2)]
    );
}

#[test]
fn a_close_second_is_taken_before_a_deep_first() {
    let levels = vec![
        vec![Guess {
            token: 10,
            chance: 0.9,
        }],
        vec![
            Guess {
                token: 20,
                chance: 0.5,
            },
            Guess {
                token: 21,
                chance: 0.4,
            },
        ],
        vec![Guess {
            token: 30,
            chance: 0.5,
        }],
    ];
    let tree = best_tree(&levels, 4);
    assert_eq!(
        shape(&tree),
        vec![
            (10, None, 0),
            (20, Some(0), 1),
            (21, Some(0), 1),
            (30, Some(1), 2),
        ]
    );
    let chances: Vec<f64> = tree.iter().map(|node| node.chance).collect();
    assert!(
        chances[0] > chances[1] && chances[1] > chances[2] && chances[2] > chances[3],
        "each row stands under the most likely path so far"
    );
}

#[test]
fn equal_chances_have_a_fixed_order() {
    let levels = vec![
        vec![
            Guess {
                token: 1,
                chance: 0.5,
            },
            Guess {
                token: 2,
                chance: 0.5,
            },
        ],
        vec![Guess {
            token: 3,
            chance: 1.0,
        }],
    ];
    let tree = best_tree(&levels, 4);
    assert_eq!(
        shape(&tree),
        vec![(1, None, 0), (2, None, 0), (3, Some(0), 1), (3, Some(1), 1),]
    );
}

#[test]
fn bad_chances_are_left_out() {
    let levels = vec![vec![
        Guess {
            token: 100,
            chance: f32::NAN,
        },
        Guess {
            token: 101,
            chance: f32::INFINITY,
        },
        Guess {
            token: 102,
            chance: 0.0,
        },
        Guess {
            token: 103,
            chance: -1.0,
        },
        Guess {
            token: 104,
            chance: 1.5,
        },
    ]];
    let tree = best_tree(&levels, 3);
    assert_eq!(shape(&tree), vec![(104, None, 0)]);
    assert_eq!(tree[0].chance, 1.0, "a chance above 1 counts as 1");
}

#[test]
fn a_token_stands_once_under_a_parent() {
    let levels = vec![vec![
        Guess {
            token: 7,
            chance: 0.6,
        },
        Guess {
            token: 7,
            chance: 0.3,
        },
        Guess {
            token: 8,
            chance: 0.1,
        },
    ]];
    let tree = best_tree(&levels, 3);
    assert_eq!(shape(&tree), vec![(7, None, 0), (8, None, 0)]);
}

#[test]
fn nothing_to_do_gives_nothing() {
    assert!(best_tree(&[], 3).is_empty(), "no levels, no rows");
    let levels = vec![vec![Guess {
        token: 9,
        chance: 0.5,
    }]];
    assert!(best_tree(&levels, 0).is_empty(), "no rows asked for");
    let empty_first = vec![
        vec![],
        vec![Guess {
            token: 9,
            chance: 0.5,
        }],
    ];
    assert!(
        best_tree(&empty_first, 3).is_empty(),
        "nothing to stand a depth-1 guess under"
    );
}
