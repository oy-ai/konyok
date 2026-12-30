// SPDX-License-Identifier: Apache-2.0

//! Block verification of speculative drafts: `block_accept` emits tokens distributed exactly as
//! the target model samples them, keeps on average at least as many draft tokens as
//! `rejection_accept`, and handles identical draft and target, empty drafts and zero target
//! probabilities.

use konyok_decode::rng::Mt19937;
use konyok_decode::speculative::{block_accept, rejection_accept};

const VOCAB: usize = 4;
const DRAFT: usize = 3;

/// The number of prefixes of length `len` over `VOCAB` tokens.
fn prefix_count(len: usize) -> usize {
    let mut count = 1;
    for _ in 0..len {
        count *= VOCAB;
    }
    count
}

/// Index of a prefix in the model tables: its base-`VOCAB` value plus the offset of its length.
fn prefix_code(prefix: &[u32]) -> usize {
    let mut code = 0;
    for &token in prefix {
        code = code * VOCAB + token as usize;
    }
    code + (prefix_count(prefix.len()) - 1) / (VOCAB - 1)
}

/// One distribution: four random numbers, squared and divided by their sum.
fn squared_distribution(rng: &mut Mt19937) -> Vec<f32> {
    let square: Vec<f64> = (0..VOCAB)
        .map(|_| {
            let value = rng.next_canonical();
            value * value
        })
        .collect();
    let total: f64 = square.iter().sum();
    square.iter().map(|&x| (x / total) as f32).collect()
}

struct Model {
    target: Vec<Vec<f32>>,
    drafter: Vec<Vec<f32>>,
}

/// A small model: `target` holds one distribution per prefix of length 0..=3, `drafter` one per
/// prefix of length 0..=2, all drawn from `seed`.
fn model(seed: u32) -> Model {
    let mut rng = Mt19937::new(seed);
    let mut target = Vec::new();
    for len in 0..=DRAFT {
        for _ in 0..prefix_count(len) {
            target.push(squared_distribution(&mut rng));
        }
    }
    let mut drafter = Vec::new();
    for len in 0..DRAFT {
        for _ in 0..prefix_count(len) {
            drafter.push(squared_distribution(&mut rng));
        }
    }
    Model { target, drafter }
}

/// Inverse-CDF draw over non-negative weights.
fn sample(row: &[f32], uniform: &mut dyn FnMut() -> f64) -> u32 {
    let weight: Vec<f64> = row.iter().map(|&x| f64::from(x)).collect();
    let total: f64 = weight.iter().sum();
    let mut r = uniform() * total;
    let mut last = 0usize;
    for (index, &x) in weight.iter().enumerate() {
        if x > 0.0 {
            last = index;
            if r < x {
                return index as u32;
            }
            r -= x;
        }
    }
    last as u32
}

/// The index of the largest weight.
fn most(row: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut value = row[0];
    for (index, &x) in row.iter().enumerate() {
        if x > value {
            best = index;
            value = x;
        }
    }
    best as u32
}

/// Draws the draft along the drafter's own prefixes.
fn draft(model: &Model, uniform: &mut dyn FnMut() -> f64) -> Vec<u32> {
    let mut drafts = Vec::with_capacity(DRAFT);
    for _ in 0..DRAFT {
        let code = prefix_code(&drafts);
        drafts.push(sample(&model.drafter[code], uniform));
    }
    drafts
}

/// The target and drafter distributions of the prefixes along `drafts`.
fn slices<'a>(model: &'a Model, drafts: &[u32]) -> (Vec<&'a [f32]>, Vec<&'a [f32]>) {
    let mut target = Vec::with_capacity(DRAFT + 1);
    let mut drafter = Vec::with_capacity(DRAFT);
    for len in 0..=DRAFT {
        target.push(model.target[prefix_code(&drafts[..len])].as_slice());
        if len < DRAFT {
            drafter.push(model.drafter[prefix_code(&drafts[..len])].as_slice());
        }
    }
    (target, drafter)
}

/// Counts the first two emitted tokens of `kept` and `next` against the target's two-step product.
fn check_pairs(pairs: &[[usize; VOCAB]; VOCAB], model: &Model, trials: usize) {
    for (first, row) in pairs.iter().enumerate() {
        let second_row = &model.target[prefix_code(&[first as u32])];
        for (second, &count) in row.iter().enumerate() {
            let share = count as f64 / trials as f64;
            let exact = f64::from(model.target[0][first]) * f64::from(second_row[second]);
            assert!(
                (share - exact).abs() < 0.006,
                "pair ({first}, {second}) share {share} vs {exact}"
            );
        }
    }
}

#[test]
fn tokens_follow_the_target() {
    for seed in 0..5 {
        let model = model(seed);
        let mut stream = Mt19937::new(seed + 1000);
        let mut pairs = [[0usize; VOCAB]; VOCAB];
        for _ in 0..200_000 {
            let drafts = draft(&model, &mut || stream.next_canonical());
            let (target, drafter) = slices(&model, &drafts);
            let (kept, next) = block_accept(&target, &drafts, Some(&drafter), &mut || {
                stream.next_canonical()
            });
            let (first, second) = if kept >= 2 {
                (drafts[0], drafts[1])
            } else if kept == 1 {
                (drafts[0], next)
            } else {
                let code = prefix_code(&[next]);
                (
                    next,
                    sample(&model.target[code], &mut || stream.next_canonical()),
                )
            };
            pairs[first as usize][second as usize] += 1;
        }
        check_pairs(&pairs, &model, 200_000);
    }
}

#[test]
fn a_fixed_draft_follows_the_target() {
    for seed in 0..5 {
        let model = model(seed);
        let mut drafts = Vec::with_capacity(DRAFT);
        for _ in 0..DRAFT {
            let code = prefix_code(&drafts);
            drafts.push(most(&model.drafter[code]));
        }
        let (target, _) = slices(&model, &drafts);
        let mut stream = Mt19937::new(seed + 1000);
        let mut pairs = [[0usize; VOCAB]; VOCAB];
        for _ in 0..200_000 {
            let (kept, next) =
                block_accept(&target, &drafts, None, &mut || stream.next_canonical());
            let (first, second) = if kept >= 2 {
                (drafts[0], drafts[1])
            } else if kept == 1 {
                (drafts[0], next)
            } else {
                let code = prefix_code(&[next]);
                (
                    next,
                    sample(&model.target[code], &mut || stream.next_canonical()),
                )
            };
            pairs[first as usize][second as usize] += 1;
        }
        check_pairs(&pairs, &model, 200_000);
    }
}

#[test]
fn keeps_at_least_as_many() {
    let mut block_total = 0f64;
    let mut reject_total = 0f64;
    for seed in 0..20 {
        let model = model(seed);
        let mut draft_uniform = Mt19937::new(seed * 100 + 1);
        let mut block_uniform = Mt19937::new(seed * 100 + 2);
        let mut reject_uniform = Mt19937::new(seed * 100 + 3);
        let mut block_sum = 0usize;
        let mut reject_sum = 0usize;
        for _ in 0..50_000 {
            let drafts = draft(&model, &mut || draft_uniform.next_canonical());
            let (target, drafter) = slices(&model, &drafts);
            let (kept, _) = block_accept(&target, &drafts, Some(&drafter), &mut || {
                block_uniform.next_canonical()
            });
            let (accepted, _) = rejection_accept(&target, &drafts, Some(&drafter), &mut || {
                reject_uniform.next_canonical()
            });
            block_sum += kept;
            reject_sum += accepted;
        }
        let block_mean = block_sum as f64 / 50_000.0;
        let reject_mean = reject_sum as f64 / 50_000.0;
        assert!(
            block_mean >= reject_mean - 0.03,
            "seed {seed}: block {block_mean} vs reject {reject_mean}"
        );
        block_total += block_mean;
        reject_total += reject_mean;
    }
    let block_mean = block_total / 20.0;
    let reject_mean = reject_total / 20.0;
    assert!(
        block_mean > reject_mean + 0.02,
        "mean block {block_mean} vs reject {reject_mean}"
    );
}

#[test]
fn edge_cases() {
    let model = model(11);
    let mut stream = Mt19937::new(12);

    let mut kept_all = 0;
    for _ in 0..1000 {
        let drafts = draft(&model, &mut || stream.next_canonical());
        let mut target: Vec<&[f32]> = Vec::with_capacity(DRAFT + 1);
        let mut drafter: Vec<&[f32]> = Vec::with_capacity(DRAFT);
        for len in 0..DRAFT {
            let code = prefix_code(&drafts[..len]);
            drafter.push(model.drafter[code].as_slice());
            target.push(model.drafter[code].as_slice());
        }
        target.push(model.target[prefix_code(&drafts)].as_slice());
        let (kept, _) = block_accept(&target, &drafts, Some(&drafter), &mut || {
            stream.next_canonical()
        });
        if kept == DRAFT {
            kept_all += 1;
        }
    }
    assert_eq!(kept_all, 1000);

    let first_row = model.target[0].as_slice();
    let (kept, token) = block_accept(&[first_row], &[], None, &mut || stream.next_canonical());
    assert_eq!(kept, 0);
    assert!((token as usize) < VOCAB);

    let zero: Vec<f32> = vec![0.0, 0.25, 0.25, 0.5];
    let mut kept_zero = 0;
    for _ in 0..1000 {
        let mut drafts = vec![0u32];
        for _ in 1..DRAFT {
            let code = prefix_code(&drafts);
            drafts.push(sample(&model.drafter[code], &mut || {
                stream.next_canonical()
            }));
        }
        let mut target: Vec<&[f32]> = Vec::with_capacity(DRAFT + 1);
        target.push(zero.as_slice());
        target.push(model.target[prefix_code(&drafts[0..1])].as_slice());
        target.push(model.target[prefix_code(&drafts[0..2])].as_slice());
        target.push(model.target[prefix_code(&drafts[0..3])].as_slice());
        let mut drafter: Vec<&[f32]> = Vec::with_capacity(DRAFT);
        drafter.push(model.drafter[0].as_slice());
        drafter.push(model.drafter[prefix_code(&drafts[0..1])].as_slice());
        drafter.push(model.drafter[prefix_code(&drafts[0..2])].as_slice());
        let (kept, _) = block_accept(&target, &drafts, Some(&drafter), &mut || {
            stream.next_canonical()
        });
        if kept == 0 {
            kept_zero += 1;
        }
    }
    assert_eq!(kept_zero, 1000);
}
