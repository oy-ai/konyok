// SPDX-License-Identifier: Apache-2.0

//! The picks of a call over several rows, `q_sample` and `mask_tokens` (`#[cube]`): every row of a
//! launch over several gives the integers of a launch of its own, also where the launch binds a part
//! of the call's buffers.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::metal::buf::{Buf, Pso};
use konyok_exec::metal::{Ctx, Enc};

const THREADS: usize = 1024;
/// What the outputs hold before a launch: a word no kernel writes.
const UNTOUCHED: i32 = -7;

fn sampler(ctx: &mut Ctx) -> Pso {
    m3::link();
    ctx.pso("q_sample").unwrap()
}

/// A sampling chain: top-k, top-p, min-p, temperature.
#[derive(Debug, Clone, Copy)]
struct Chain(u64, f32, f32, f32);

impl Chain {
    fn info(self, columns: usize, checks: bool) -> [u64; 6] {
        let bits = |value: f32| u64::from(value.to_bits());
        [
            columns as u64,
            self.0,
            bits(self.1),
            bits(self.2),
            bits(self.3),
            u64::from(checks),
        ]
    }
}

const CHAINS: [Chain; 6] = [
    Chain(40, 0.95, 0.05, 0.7),
    Chain(1024, 1.0, 0.0, 1.0),
    Chain(1024, 0.9, 0.0, 1.5),
    Chain(7, 1.0, 0.2, 0.3),
    Chain(1, 0.5, 0.1, 1.0),
    Chain(0, 0.8, 0.01, 0.9),
];

/// Pseudo-random words.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        self.0 >> 33
    }
    fn uniform(&mut self) -> f32 {
        (self.next() % (1 << 24)) as f32 / (1 << 24) as f32
    }
    /// A row of logits, `levels` distinct values (few: many ties).
    fn row(&mut self, columns: usize, levels: u64) -> Vec<f32> {
        (0..columns)
            .map(|_| (self.next() % levels) as f32 * (12.0 / levels as f32) - 6.0)
            .collect()
    }
}

/// The rows of one call and what they draw and check.
struct Call {
    logits: Vec<f32>,
    uniforms: Vec<f32>,
    drafts: Vec<i32>,
}

fn write<T: Copy>(ctx: &Ctx, data: &[T]) -> Buf {
    let buffer = ctx.shared(std::mem::size_of_val(data)).unwrap();
    buffer.write(data);
    buffer
}

/// `(chosen, kept)` of all rows from one launch.
fn together(ctx: &Ctx, pipeline: &Pso, call: &Call, info: &[u64]) -> (Vec<i32>, Vec<i32>) {
    let rows = call.drafts.len();
    let outputs = [0; 2].map(|_| write(ctx, &vec![UNTOUCHED; rows]));
    let logits = write(ctx, &call.logits);
    let uniforms = write(ctx, &call.uniforms);
    let drafts = write(ctx, &call.drafts);
    let mut enc = Enc::new(ctx, 0);
    enc.dispatch(
        "sample",
        pipeline,
        &[&logits, &outputs[0], &uniforms, &drafts, &outputs[1]],
        info,
        (rows, 1, 1),
        THREADS,
    );
    enc.finish().unwrap();
    (outputs[0].read_i32(rows), outputs[1].read_i32(rows))
}

/// [`together`], one launch per row over its part of the call's buffers.
fn apart(ctx: &Ctx, pipeline: &Pso, call: &Call, info: &[u64]) -> (Vec<i32>, Vec<i32>) {
    let (rows, width) = (call.drafts.len(), info[0] as usize * 4);
    let outputs = [0; 2].map(|_| write(ctx, &vec![UNTOUCHED; rows]));
    let logits = write(ctx, &call.logits);
    let uniforms = write(ctx, &call.uniforms);
    let drafts = write(ctx, &call.drafts);
    let mut enc = Enc::new(ctx, 0);
    for row in 0..rows {
        let part = |buffer: &Buf, width: usize| buffer.at(row * width, width);
        let bound = [
            &part(&logits, width),
            &part(&outputs[0], 4),
            &part(&uniforms, 8),
            &part(&drafts, 4),
            &part(&outputs[1], 4),
        ];
        enc.dispatch("sample", pipeline, &bound, info, (1, 1, 1), THREADS);
    }
    enc.finish().unwrap();
    (outputs[0].read_i32(rows), outputs[1].read_i32(rows))
}

/// Every chain, with and without drafts, over `rows` (each a row of logits); the picks are valid
/// columns.
fn check(ctx: &Ctx, pipeline: &Pso, rows: &[Vec<f32>], noise: &mut Noise) {
    let columns = rows[0].len();
    let logits: Vec<f32> = rows.concat();
    for chain in CHAINS {
        for checks in [false, true] {
            let mut uniforms = Vec::new();
            let mut drafts = Vec::new();
            for row in rows {
                uniforms.extend([noise.uniform(), noise.uniform()]);
                let peak = (0..columns).fold(
                    0,
                    |at, column| {
                        if row[column] > row[at] { column } else { at }
                    },
                );
                let any = (noise.next() as usize % columns) as i32;
                drafts.push([-1, peak as i32, any][noise.next() as usize % 3]);
            }
            let call = Call {
                logits: logits.clone(),
                uniforms,
                drafts,
            };
            let info = chain.info(columns, checks);
            let got = together(ctx, pipeline, &call, &info);
            let want = apart(ctx, pipeline, &call, &info);
            let what = format!("{columns} columns, {chain:?}, drafts {checks}");
            assert_eq!(got, want, "{what}: {:?} {:?}", call.uniforms, call.drafts);
            assert!(
                got.0.iter().all(|&at| (0..columns as i32).contains(&at)),
                "{what}: {got:?}"
            );
        }
    }
}

#[test]
fn a_row_picks_as_it_would_alone() {
    let mut ctx = Ctx::new().unwrap();
    let pipeline = sampler(&mut ctx);
    let mut noise = Noise(5);
    for columns in [33usize, 1025, 5000] {
        let rows: Vec<Vec<f32>> = [1 << 30, 3, 1 << 30, 40]
            .iter()
            .map(|&levels| noise.row(columns, levels))
            .collect();
        check(&ctx, &pipeline, &rows, &mut noise);
    }
}

/// Signed zeros, infinities and NaN in some columns, at the row's ends, and in all of them.
#[test]
fn hostile_rows_pick_as_they_would_alone() {
    let mut ctx = Ctx::new().unwrap();
    let pipeline = sampler(&mut ctx);
    let mut noise = Noise(11);
    for columns in [33usize, 1025, 5000] {
        for value in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -0.0] {
            let mut sparse = noise.row(columns, 1 << 30);
            for column in (0..columns).step_by(3) {
                sparse[column] = value;
            }
            let mut ends = noise.row(columns, 5);
            ends[0] = value;
            ends[columns - 1] = value;
            let mut last = vec![-1.0f32; columns];
            last[columns - 1] = 2.0;
            let rows = [sparse, ends, vec![value; columns], last];
            check(&ctx, &pipeline, &rows, &mut noise);
        }
    }
}

/// Any row count, with every row at its own place.
#[test]
fn row_counts() {
    let mut ctx = Ctx::new().unwrap();
    let pipeline = sampler(&mut ctx);
    let mut noise = Noise(23);
    for count in [1usize, 2, 3, 5, 7, 8] {
        let rows: Vec<Vec<f32>> = (0..count).map(|_| noise.row(1500, 1 << 30)).collect();
        check(&ctx, &pipeline, &rows, &mut noise);
    }
}

#[test]
fn masked_tokens_are_minus_infinity_and_nothing_else_changes() {
    let mut ctx = Ctx::new().unwrap();
    m3::link();
    let mask = ctx.pso("mask_tokens").unwrap();
    let most = konyok_graph::BAN_MAX as u64;
    for columns in [33u64, 1025, 5000] {
        let edges = [0, columns - 1, 31, 32, columns, u64::from(u32::MAX - 1)];
        let full: Vec<u64> = (columns - most..columns).collect();
        for tokens in [&edges[..], &edges[..1], &edges[1..2], &[], &full] {
            let rows = 3;
            let mut data = Noise(3).row(rows * columns as usize, 1 << 30);
            data[7] = f32::NAN;
            let logits = write(&ctx, &data);
            let mut info = vec![columns, tokens.len() as u64];
            info.extend(tokens);
            let mut enc = Enc::new(&ctx, 0);
            enc.dispatch("mask", &mask, &[&logits], &info, (rows, 1, 1), 32);
            enc.finish().unwrap();
            for row in data.chunks_mut(columns as usize) {
                for &token in tokens.iter().filter(|&&token| token < columns) {
                    row[token as usize] = f32::NEG_INFINITY;
                }
            }
            let bits = |row: &[f32]| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let got = logits.read_f32(data.len());
            assert_eq!(bits(&got), bits(&data), "{columns} columns, {tokens:?}");
        }
    }
}

/// A sampled row gives every token as often as its probability says, whichever draft it checks, and
/// keeps the draft as often as that one's says (chi-squared of 65536 rows, 32 degrees of freedom).
#[test]
fn a_draft_changes_no_probability() {
    const COLUMNS: usize = 33;
    const ROWS: usize = 1 << 16;
    let mut ctx = Ctx::new().unwrap();
    let pipeline = sampler(&mut ctx);
    let mut noise = Noise(11);
    let temperature = 0.8;
    let row: Vec<f32> = (0..COLUMNS).map(|at| (at % 5) as f32 * 0.5).collect();
    let weights: Vec<f64> = row
        .iter()
        .map(|&value| f64::from(value / temperature).exp())
        .collect();
    let whole: f64 = weights.iter().sum();
    let info = Chain(1024, 1.0, 0.0, temperature).info(COLUMNS, true);
    for draft in [-1, 4, 5] {
        let call = Call {
            logits: row.repeat(ROWS),
            uniforms: (0..2 * ROWS).map(|_| noise.uniform()).collect(),
            drafts: vec![draft; ROWS],
        };
        let (chosen, kept) = together(&ctx, &pipeline, &call, &info);
        let mut seen = [0.0; COLUMNS];
        for at in chosen {
            seen[at as usize] += 1.0;
        }
        let expected = |at: usize| weights[at] / whole * ROWS as f64;
        let distance: f64 = (0..COLUMNS)
            .map(|at| (seen[at] - expected(at)).powi(2) / expected(at))
            .sum();
        assert!(distance < 80.0, "draft {draft}: {distance}");
        if draft >= 0 {
            let kept = kept.iter().filter(|&&one| one == 1).count() as f64;
            let expected = expected(draft as usize);
            let spread = expected.sqrt();
            assert!(
                (kept - expected).abs() < 5.0 * spread,
                "{kept} of {expected}"
            );
        }
    }
}
