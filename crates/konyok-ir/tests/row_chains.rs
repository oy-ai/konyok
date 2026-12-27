// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `RowChains`: the sampling chains of a call's rows and the runs a pick launches.

use konyok_graph::{BAN_MAX, DeviceSampling, NO_BAN};
use konyok_ir::kernel::{PickRun, RowChains};

fn chain(temperature: f32) -> DeviceSampling {
    DeviceSampling {
        temperature,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        ban: [NO_BAN; BAN_MAX],
    }
}

fn runs(chains: &RowChains, want: &[u32]) -> Vec<(usize, usize, Option<DeviceSampling>)> {
    let runs = chains.runs(want).into_iter();
    runs.map(
        |PickRun {
             first,
             count,
             chain,
         }| (first, count, chain),
    )
    .collect()
}

#[test]
fn rows_with_one_chain_are_one_run() {
    let warm = Some(chain(0.8));
    assert_eq!(runs(&RowChains::default(), &[0, 1]), [(0, 2, None)]);
    assert_eq!(runs(&RowChains::from(warm), &[4]), [(0, 1, warm)]);
    assert_eq!(RowChains::per_row([warm; 5]), RowChains::from(warm));
    assert_eq!(runs(&RowChains::from(warm), &[]), []);
}

#[test]
fn a_greedy_chain_counts_only_with_banned_tokens() {
    let mut greedy = chain(0.0);
    assert_eq!(RowChains::from(Some(greedy)), RowChains::from(None));
    greedy.ban[0] = 3;
    assert_eq!(RowChains::from(Some(greedy)).of(2), Some(greedy));
}

#[test]
fn runs_follow_the_wanted_rows() {
    let (warm, hot) = (Some(chain(0.8)), Some(chain(1.4)));
    let chains = RowChains::per_row([None, warm, warm, hot, hot, None]);
    assert_eq!(
        runs(&chains, &[0, 1, 2, 3, 4, 5]),
        [(0, 1, None), (1, 2, warm), (3, 2, hot), (5, 1, None)]
    );
    assert_eq!(
        runs(&chains, &[2, 4, 5]),
        [(0, 1, warm), (1, 1, hot), (2, 1, None)]
    );
    assert_eq!(
        runs(&chains.narrowed(2..4), &[0, 1]),
        [(0, 1, warm), (1, 1, hot)]
    );
    assert_eq!(chains.narrowed(3..5), RowChains::from(hot));
}
