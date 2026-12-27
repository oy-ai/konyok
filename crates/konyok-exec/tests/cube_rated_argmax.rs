// SPDX-License-Identifier: Apache-2.0

//! `rated_argmax` (`#[cube]`) on the Metal device: the picks of `q_argmax`, and with each an upper
//! bound of its softmax probability, against the host's arithmetic.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::metal::{Ctx, Enc};

const THREADS: usize = 1024;

/// `rows` rows of pseudo-random logits in `-spread..spread`.
fn noise(count: usize, spread: f32, mut seed: u64) -> Vec<f32> {
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            ((seed >> 40) as f32 / (1 << 23) as f32 - 1.0) * spread
        })
        .collect()
}

/// Lowest index of the largest value, the probability over all columns, and the bound: over the
/// largest value of the columns each thread searches.
fn reference(row: &[f32]) -> (i32, f64, f64) {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if top == f32::NEG_INFINITY {
        return (0, 0.0, 0.0);
    }
    let place = row.iter().position(|&value| value == top).unwrap();
    let share = |value: f32| f64::from(value - top).exp();
    let all: f64 = row.iter().map(|&value| share(value)).sum();
    let peaks: f64 = (0..THREADS.min(row.len()))
        .map(|thread| {
            let columns = row.iter().skip(thread).step_by(THREADS);
            share(columns.copied().fold(f32::NEG_INFINITY, f32::max))
        })
        .sum();
    (place as i32, 1.0 / all, 1.0 / peaks)
}

#[test]
fn picks_are_the_plain_ones_and_rated() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let plain = ctx.pso("q_argmax").unwrap();
    let rated = ctx.pso("rated_argmax").unwrap();
    for (columns, spread) in [(1, 3.0), (700, 2.0), (4096, 30.0), (98_304, 12.0)] {
        let rows = 4;
        let mut data = noise(rows * columns, spread, columns as u64);
        data[columns..2 * columns].fill(f32::NEG_INFINITY);
        data[2 * columns..3 * columns].fill(1.5);
        let logits = ctx.shared(data.len() * 4).unwrap();
        logits.write(&data);
        let [expected, chosen, sure] = [0; 3].map(|_| ctx.shared(rows * 4).unwrap());
        let mut enc = Enc::new(&ctx, 0);
        let (info, grid) = ([columns as u64], (rows, 1, 1));
        enc.dispatch(
            "argmax",
            &plain,
            &[&logits, &expected],
            &info,
            grid,
            THREADS,
        );
        let bound = [&logits, &chosen, &sure];
        enc.dispatch("mtp_argmax", &rated, &bound, &info, grid, THREADS);
        enc.finish().unwrap();
        let (chosen, sure) = (chosen.read_i32(rows), sure.read_f32(rows));
        assert_eq!(chosen, expected.read_i32(rows));
        for (row, values) in data.chunks(columns).enumerate() {
            let (place, exact, bound) = reference(values);
            let got = f64::from(sure[row]);
            assert_eq!(chosen[row], place, "{columns} columns, row {row}");
            assert!(
                (got - bound).abs() <= 1e-4 * bound,
                "{columns} columns, row {row}: {got}, reference {bound}"
            );
            assert!(got >= exact * (1.0 - 1e-4));
        }
    }
}
