// SPDX-License-Identifier: Apache-2.0

//! The attention to listed key pools (`attn_list_pools`, `attn_lists_plain`, `attn_lists_units`,
//! `attn_split_lists`)
//! against a reference in `f64`, on both kinds of matrix product whatever the GPU. Every key that no
//! row of a tile may read is NaN: one read of it spoils the output.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use half::f16;
use konyok_exec::metal::buf::Buf;
use konyok_exec::metal::{Ctx, Enc};

const HEAD_DIM: usize = 256;
const POOL: usize = 4;
const SELECTED: usize = 512;

/// Pseudo-random values in `-span..span`.
fn noise(count: usize, span: f32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            ((state >> 40) as f32 / 8_388_608.0 - 1.0) * span
        })
        .collect()
}

fn bytes_of<Value: bytemuck::Pod>(ctx: &Ctx, data: &[Value]) -> Buf {
    let buf = ctx.shared(size_of_val(data)).unwrap();
    buf.write(data);
    buf
}

fn halves(data: &[f32]) -> Vec<u16> {
    data.iter().map(|&at| f16::from_f32(at).to_bits()).collect()
}

/// Values of a split's partial result.
const PARTIAL: usize = HEAD_DIM + 2;

/// How the listed keys are attended to: a prompt's tiles (entry, rows of a tile) or the key splits
/// of a few decode rows, each with its own list.
#[derive(Clone, Copy, Debug)]
enum Way {
    Tiles(&'static str, usize),
    Splits,
}

const TILES: [Way; 2] = [
    Way::Tiles("attn_lists_plain", 32),
    Way::Tiles("attn_lists_units", 64),
];

/// Which complete pools a row selects.
#[derive(Clone, Copy, Debug)]
enum Spread {
    /// The last ones.
    Recent,
    /// Evenly over the whole context, shifted per row.
    Even,
    /// At random, different for every row.
    Random,
    /// The first and the last ones.
    Ends,
}

#[derive(Clone, Copy, Debug)]
struct Call {
    position: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    spread: Spread,
}

impl Call {
    fn known(&self, row: usize) -> usize {
        self.position + row + 1
    }

    fn pools(&self) -> usize {
        (self.position + self.rows) / POOL + 3
    }

    /// The complete pools `row` attends to: all while there are at most [`SELECTED`].
    fn selection(&self, row: usize) -> Vec<bool> {
        let complete = self.known(row) / POOL;
        let mut chosen = vec![complete <= SELECTED; complete];
        if complete > SELECTED {
            let mut order: Vec<usize> = (0..complete).collect();
            match self.spread {
                Spread::Recent => order.reverse(),
                Spread::Even => {
                    order = (0..SELECTED)
                        .map(|at| (at * complete / SELECTED + row % 3) % complete)
                        .collect();
                }
                Spread::Random => {
                    let key = noise(complete, 1.0, 101 + row as u64);
                    order.sort_by(|&left, &right| key[left].total_cmp(&key[right]));
                }
                Spread::Ends => order.sort_by_key(|&pool| pool.min(complete - 1 - pool)),
            }
            for pool in order.into_iter().take(SELECTED) {
                chosen[pool] = true;
            }
        }
        chosen
    }

    /// The pools with a key for one of the `tokens` rows from `first`.
    fn listed(&self, first: usize, tokens: usize) -> Vec<u32> {
        let rows = first..(first + tokens).min(self.rows);
        let reach = self.known(rows.end - 1).div_ceil(POOL);
        let mut used = vec![false; reach];
        for row in rows {
            let chosen = self.selection(row);
            for (pool, used) in used.iter_mut().enumerate() {
                *used |= chosen
                    .get(pool)
                    .copied()
                    .unwrap_or(pool * POOL < self.known(row));
            }
        }
        (0..reach as u32).filter(|&at| used[at as usize]).collect()
    }
}

/// The highest error of a launch against the reference, over the largest reference value.
fn error(ctx: &mut Ctx, call: Call, way: Way) -> f64 {
    let (rows, heads, kv_heads) = (call.rows, call.heads, call.kv_heads);
    let sharing = heads / kv_heads;
    let tokens = match way {
        Way::Tiles(_, tile_rows) => tile_rows / sharing,
        Way::Splits => 1,
    };
    let (pools, words) = (call.pools(), 1 + tokens * SELECTED + tokens / POOL + 2);
    let groups = rows.div_ceil(tokens);
    let context = call.position + rows + 64;
    let queries = halves(&noise(rows * heads * HEAD_DIM, 3.0, 11));
    let mut keys = halves(&noise(context * kv_heads * HEAD_DIM, 3.0, 13));
    let mut values = halves(&noise(context * kv_heads * HEAD_DIM, 3.0, 17));
    let gates = noise(rows * heads * 2 * HEAD_DIM, 4.0, 19);
    let mut keep = vec![0u8; rows * pools];
    let mut wanted = vec![false; context];
    for row in 0..rows {
        for (pool, &chosen) in call.selection(row).iter().enumerate() {
            keep[row * pools + pool] = u8::from(chosen);
        }
    }
    let lists: Vec<Vec<u32>> = (0..groups)
        .map(|group| call.listed(group * tokens, tokens))
        .collect();
    for &pool in lists.iter().flatten() {
        let first = pool as usize * POOL;
        wanted[first..(first + POOL).min(call.known(rows - 1))].fill(true);
    }
    for (key, _) in wanted.iter().enumerate().filter(|&(_, &wanted)| !wanted) {
        let row = key * kv_heads * HEAD_DIM..(key + 1) * kv_heads * HEAD_DIM;
        keys[row.clone()].fill(f16::NAN.to_bits());
        values[row].fill(f16::NAN.to_bits());
    }
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let out = bytes_of(ctx, &vec![f32::NAN; rows * heads * HEAD_DIM + 16]);
    let table = bytes_of(ctx, &vec![u32::MAX; groups * words]);
    let keep_buf = bytes_of(ctx, &keep);
    let bound = [
        bytes_of(ctx, &queries),
        bytes_of(ctx, &keys),
        bytes_of(ctx, &values),
        bytes_of(ctx, &gates),
    ];
    let list = ctx.pso("attn_list_pools").unwrap();
    let mut enc = Enc::new(ctx, 0);
    let place = [call.position, POOL, pools, words].map(|word| word as u64);
    enc.dispatch(
        "list_pools",
        &list,
        &[&keep_buf, &table],
        &[&[rows as u64, tokens as u64], &place[..]].concat(),
        (groups, 1, 1),
        256,
    );
    let scale_word = u64::from(scale.to_bits());
    match way {
        Way::Tiles(entry, tile_rows) => enc.dispatch(
            "list_attn",
            &ctx.pso(entry).unwrap(),
            &[
                &bound[0], &bound[1], &bound[2], &bound[3], &out, &keep_buf, &table,
            ],
            &[
                rows as u64,
                heads as u64,
                kv_heads as u64,
                place[0],
                scale_word,
                place[1],
                place[2],
                place[3],
            ],
            (groups, kv_heads, 1),
            if tile_rows == 32 { 256 } else { 128 },
        ),
        Way::Splits => {
            let splits = ((words - 1) * POOL).div_ceil(256);
            let partials = bytes_of(ctx, &vec![f32::NAN; rows * heads * splits * PARTIAL]);
            let wide: Vec<f32> = queries
                .iter()
                .map(|&at| f16::from_bits(at).to_f32())
                .collect();
            let wide = bytes_of(ctx, &wide);
            let info = |constants: &[usize]| {
                let mut info: Vec<u64> = constants.iter().map(|&word| word as u64).collect();
                info.resize(16, 0);
                for row in 0..rows {
                    info.extend([(call.position + row) as u64, 0, splits as u64, 0]);
                }
                info
            };
            let mut words = info(&[heads, kv_heads, 0, 0, 1, POOL, words, 256, splits]);
            words[3] = scale_word;
            enc.dispatch(
                "list_split",
                &ctx.pso("attn_split_lists").unwrap(),
                &[&wide, &bound[1], &bound[2], &partials, &table],
                &words,
                (heads, rows, splits),
                256,
            );
            enc.dispatch(
                "list_combine",
                &ctx.pso("attn_combine_rows").unwrap(),
                &[&partials, &bound[3], &out],
                &info(&[heads, splits]),
                (heads, rows, 1),
                256,
            );
        }
    }
    enc.finish().unwrap();
    let table = table.read_i32(groups * words);
    for (group, list) in lists.iter().enumerate() {
        let got = &table[group * words..(group + 1) * words];
        assert_eq!(got[0] as usize, list.len(), "{call:?}: pools of {group}");
        assert!(
            list.iter()
                .zip(&got[1..])
                .all(|(&want, &got)| want == got as u32),
            "{call:?}: list of {group}"
        );
    }
    let out = out.read_f32(rows * heads * HEAD_DIM + 16);
    assert!(out[rows * heads * HEAD_DIM..].iter().all(|at| at.is_nan()));
    let half = |data: &[u16], at: usize| f64::from(f16::from_bits(data[at]).to_f32());
    let (mut worst, mut highest) = (0.0f64, 0.0f64);
    let checked = (0..rows).filter(|row| rows <= 80 || row % 61 == 0 || row + 1 == rows);
    for row in checked {
        let chosen = call.selection(row);
        let seen: Vec<usize> = (0..call.known(row))
            .filter(|&key| chosen.get(key / POOL).copied().unwrap_or(true))
            .collect();
        for head in 0..heads {
            let query = (row * heads + head) * HEAD_DIM;
            let first = |key: usize| (key * kv_heads + head / sharing) * HEAD_DIM;
            let scores: Vec<f64> = seen
                .iter()
                .map(|&key| {
                    (0..HEAD_DIM)
                        .map(|at| half(&queries, query + at) * half(&keys, first(key) + at))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let parts: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
            let total: f64 = parts.iter().sum();
            for at in 0..HEAD_DIM {
                let sum: f64 = seen
                    .iter()
                    .zip(&parts)
                    .map(|(&key, part)| part * half(&values, first(key) + at))
                    .sum();
                let gate = f64::from(gates[2 * query + HEAD_DIM + at]);
                let want = sum / total / (1.0 + (-gate).exp());
                let got = f64::from(out[query + at]);
                assert!(got.is_finite(), "{call:?} {way:?}: row {row} head {head}");
                worst = worst.max((got - want).abs());
                highest = highest.max(want.abs());
            }
        }
    }
    worst / highest
}

fn check(calls: &[Call], ways: &[Way]) {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    for &call in calls {
        for &way in ways {
            let error = error(&mut ctx, call, way);
            assert!(error < 1e-3, "{way:?} {call:?}: {error:.2e}");
        }
    }
}

const HEADS: (usize, usize) = (16, 2);

fn call(position: usize, rows: usize, (heads, kv_heads): (usize, usize), spread: Spread) -> Call {
    Call {
        position,
        rows,
        heads,
        kv_heads,
        spread,
    }
}

#[test]
fn every_spread_of_the_selection() {
    let spreads = [Spread::Recent, Spread::Even, Spread::Random, Spread::Ends];
    check(&spreads.map(|spread| call(9001, 40, HEADS, spread)), &TILES);
    check(
        &spreads.map(|spread| call(9002, 5, HEADS, spread)),
        &[Way::Splits],
    );
}

/// The first complete pool over the selection's size falls in the middle of the rows, on the first
/// and on the last one; positions inside a pool.
#[test]
fn the_selection_starts_inside_the_call() {
    let limit = (SELECTED + 1) * POOL;
    check(
        &[
            call(limit - 30, 70, HEADS, Spread::Random),
            call(limit - 1, 33, HEADS, Spread::Even),
            call(limit - 33, 33, HEADS, Spread::Ends),
            call(0, limit + 9, HEADS, Spread::Random),
        ],
        &TILES,
    );
    check(
        &[
            call(limit - 1, 1, HEADS, Spread::Even),
            call(limit - 4, 8, HEADS, Spread::Random),
            call(limit + 2, 1, HEADS, Spread::Ends),
        ],
        &[Way::Splits],
    );
}

/// Calls that end just before, on and just after the depth from which the matrix units list.
#[test]
fn around_the_depth_where_the_lists_begin() {
    let ends = [24_575, 24_576, 24_577];
    check(
        &ends.map(|end| call(end - 9, 9, HEADS, Spread::Random)),
        &TILES,
    );
}

#[test]
fn part_filled_tiles_and_other_head_counts() {
    check(
        &[
            call(5002, 9, HEADS, Spread::Random),
            call(5003, 17, (2, 1), Spread::Even),
            call(5001, 31, (8, 8), Spread::Random),
        ],
        &TILES,
    );
    check(&[call(5003, 3, (2, 1), Spread::Even)], &[Way::Splits]);
}
