// SPDX-License-Identifier: Apache-2.0

//! The `#[cube]` kernels that run the rows of several sequences in one launch give, byte for byte,
//! what the single-sequence MSL kernels give in one launch per sequence: outputs, caches and
//! states, with the bytes that belong to nobody left alone.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;

use konyok_core::Result;
use konyok_exec::metal::buf::{Buf, Pso};
use konyok_exec::metal::{Ctx, Enc};
use konyok_exec::plan::PlanLoad;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_ir::kernel::{BufId, BufRef, Encoder, HostJob, Launch, LoadCx, Prep, PsoId, StepCx};
use konyok_ir::ty::SeqRows;
use konyok_ir::{Kernel, KernelRegistry, Match};
use std::collections::HashMap;

const HEAD_DIM: usize = 256;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const PARTIAL: usize = HEAD_DIM + 2;
const CHUNK: usize = 256;
const POOL: usize = 4;
const CONTEXT: usize = 1024;
const POOLS: usize = CONTEXT / POOL + 1;
const TABLE: usize = 16;

fn context() -> Ctx {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    ctx.compile(&m3::old_lib("q", &m3::fmts()).unwrap())
        .unwrap();
    ctx
}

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

fn floats(ctx: &Ctx, data: &[f32]) -> Buf {
    let buf = ctx.shared(data.len() * 4).unwrap();
    buf.write(data);
    buf
}

fn halves(ctx: &Ctx, data: &[f32]) -> Buf {
    let bits: Vec<u16> = data
        .iter()
        .map(|&value| half::f16::from_f32(value).to_bits())
        .collect();
    let buf = ctx.shared(bits.len() * 2).unwrap();
    buf.write(&bits);
    buf
}

fn bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}

/// The first differing words of two buffers of `len` bytes.
fn same(what: &str, got: &Buf, want: &Buf, len: usize) {
    let (got, want) = (got.read_i32(len / 4), want.read_i32(len / 4));
    let differ: Vec<usize> = (0..got.len()).filter(|&at| got[at] != want[at]).collect();
    let shown: Vec<String> = differ
        .iter()
        .take(6)
        .map(|&at| {
            let (left, right) = (got[at] as u32, want[at] as u32);
            format!(
                "{at}: {left:08x} ({}) for {right:08x} ({})",
                f32::from_bits(left),
                f32::from_bits(right)
            )
        })
        .collect();
    assert!(
        differ.is_empty(),
        "{what}: {} of {} words differ: {shown:?}",
        differ.len(),
        got.len()
    );
}

/// One launch: pipeline, buffers, words, grid, threads.
fn launch(
    enc: &mut Enc,
    pipeline: &Pso,
    buffers: &[&Buf],
    info: &[u64],
    grid: (usize, usize, usize),
    threads: usize,
) {
    enc.dispatch("seq", pipeline, buffers, info, grid, threads);
}

/// A slot's rows in a call: its position and rows.
#[derive(Clone, Copy)]
struct Slot {
    position: usize,
    rows: usize,
}

/// The slots of a call: one, two and three splits, in an order that is not the caches' order.
fn slots(rows: [usize; 3]) -> [Slot; 3] {
    [5, 300, 700].map(|position| Slot {
        position,
        rows: rows[[5, 300, 700].iter().position(|&at| at == position).unwrap()],
    })
}

const CACHE_SLOTS: [usize; 3] = [2, 0, 1];
const CACHE: usize = (CONTEXT + 64) * KV_HEADS * HEAD_DIM;

fn splits_of(slot: Slot) -> usize {
    (slot.position + slot.rows).div_ceil(CHUNK)
}

/// The words of a call: constants, then position, K offset, splits, V offset per row.
fn table(constants: &[u64], slots: &[Slot]) -> Vec<u64> {
    let mut info = constants.to_vec();
    info.resize(TABLE, 0);
    for (slot, cache) in slots.iter().zip(CACHE_SLOTS) {
        for row in 0..slot.rows {
            info.extend([
                (slot.position + row) as u64,
                (cache * CACHE) as u64,
                splits_of(*slot) as u64,
                (((cache + 1) % 3) * CACHE) as u64,
            ]);
        }
    }
    info
}

const ROW_SETS: [[usize; 3]; 4] = [[1, 1, 1], [2, 2, 2], [1, 2, 1], [2, 1, 2]];

#[test]
fn combined_splits_give_the_bits_of_the_solo_kernel() {
    let mut ctx = context();
    let frozen = ctx.pso("q_attn_comb").unwrap();
    let cube = ctx.pso("attn_combine_rows").unwrap();
    for set in ROW_SETS {
        let slots = slots(set);
        let rows: usize = set.iter().sum();
        let most = slots.iter().map(|&slot| splits_of(slot)).max().unwrap();
        for special in [None, Some(f32::NEG_INFINITY), Some(f32::NAN)] {
            let gates = floats(&ctx, &noise(rows * HEADS * 2 * HEAD_DIM, 6.0, 3));
            let mut data = noise(rows * HEADS * most * PARTIAL, 9.0, 5);
            if let Some(value) = special {
                for part in data.chunks_mut(PARTIAL).step_by(2) {
                    part[0] = value;
                }
            }
            let filler = noise(rows * HEADS * HEAD_DIM, 1.0, 7);
            let (want, got) = (floats(&ctx, &filler), floats(&ctx, &filler));
            let partials = floats(&ctx, &data);
            let mut enc = Enc::new(&ctx, 0);
            let mut first = 0;
            for &slot in &slots {
                let splits = splits_of(slot);
                for row in first..first + slot.rows {
                    if splits < 2 {
                        continue;
                    }
                    let packed: Vec<f32> = (0..HEADS)
                        .flat_map(|head| {
                            let at = (row * HEADS + head) * most * PARTIAL;
                            data[at..at + splits * PARTIAL].to_vec()
                        })
                        .collect();
                    let gate_bytes = HEADS * 2 * HEAD_DIM * 4;
                    let out_bytes = HEADS * HEAD_DIM * 4;
                    launch(
                        &mut enc,
                        &frozen,
                        &[
                            &floats(&ctx, &packed),
                            &gates.at(row * gate_bytes, gate_bytes),
                            &want.at(row * out_bytes, out_bytes),
                        ],
                        &[HEADS as u64, splits as u64],
                        (HEADS, 1, 1),
                        256,
                    );
                }
                first += slot.rows;
            }
            launch(
                &mut enc,
                &cube,
                &[&partials, &gates, &got],
                &table(&[HEADS as u64, most as u64], &slots),
                (HEADS, rows, 1),
                256,
            );
            enc.finish().unwrap();
            same(
                &format!("combine {set:?} {special:?}"),
                &got,
                &want,
                filler.len() * 4,
            );
        }
    }
}

/// What an attention kernel reads: queries, K and V caches of three slots, gates, pool mask.
struct Inputs {
    queries: Buf,
    keys: Buf,
    values: Buf,
    gates: Buf,
    keep: Buf,
}

fn inputs(ctx: &Ctx, rows: usize, special: Option<f32>) -> Inputs {
    let mut queries = noise(rows * HEADS * HEAD_DIM, 2.0, 11);
    let mut keys = noise(3 * CACHE, 2.0, 13);
    if let Some(value) = special {
        queries[HEAD_DIM + 17] = value;
        for key in keys.chunks_mut(HEAD_DIM).step_by(37) {
            key[9] = value;
        }
    }
    let keep = ctx.shared(rows * POOLS).unwrap();
    let mask: Vec<u8> = noise(rows * POOLS, 1.0, 23)
        .iter()
        .map(|&value| u8::from(value > -0.3))
        .collect();
    keep.write(&mask);
    Inputs {
        queries: floats(ctx, &queries),
        keys: halves(ctx, &keys),
        values: halves(ctx, &noise(3 * CACHE, 3.0, 17)),
        gates: floats(ctx, &noise(rows * HEADS * 2 * HEAD_DIM, 6.0, 19)),
        keep,
    }
}

#[test]
fn whole_rows_give_the_bits_of_the_solo_kernel() {
    let mut ctx = context();
    let frozen = ctx.pso("q_attn").unwrap();
    let cube = ctx.pso("attn_rows").unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    for set in ROW_SETS {
        let slots = slots(set);
        let rows: usize = set.iter().sum();
        for (special, selects, whole) in [
            (None, 0u64, false),
            (None, 0, true),
            (None, 1, true),
            (Some(f32::NAN), 0, true),
            (Some(f32::INFINITY), 0, true),
        ] {
            let read = inputs(&ctx, rows, special);
            let filler = noise(rows * HEADS * HEAD_DIM, 1.0, 7);
            let (want, got) = (floats(&ctx, &filler), floats(&ctx, &filler));
            let mut enc = Enc::new(&ctx, 0);
            let mut first = 0;
            for (&slot, cache) in slots.iter().zip(CACHE_SLOTS) {
                if whole || splits_of(slot) < 2 {
                    let (row_bytes, cache_bytes) = (HEADS * HEAD_DIM * 4, CACHE * 2);
                    launch(
                        &mut enc,
                        &frozen,
                        &[
                            &read.queries.at(first * row_bytes, slot.rows * row_bytes),
                            &read.keys.at(cache * cache_bytes, cache_bytes),
                            &read.values.at((cache + 1) % 3 * cache_bytes, cache_bytes),
                            &read
                                .gates
                                .at(first * 2 * row_bytes, slot.rows * 2 * row_bytes),
                            &want.at(first * row_bytes, slot.rows * row_bytes),
                            &read.keep.at(first * POOLS, slot.rows * POOLS),
                        ],
                        &[
                            HEADS as u64,
                            KV_HEADS as u64,
                            slot.position as u64,
                            bits(scale),
                            selects,
                            POOL as u64,
                            POOLS as u64,
                        ],
                        (HEADS, slot.rows, 1),
                        256,
                    );
                }
                first += slot.rows;
            }
            let mut info = table(
                &[
                    HEADS as u64,
                    KV_HEADS as u64,
                    0,
                    bits(scale),
                    selects,
                    POOL as u64,
                    POOLS as u64,
                ],
                &slots,
            );
            if whole {
                for row in 0..rows {
                    info[TABLE + row * 4 + 2] = 1;
                }
            }
            launch(
                &mut enc,
                &cube,
                &[
                    &read.queries,
                    &read.keys,
                    &read.values,
                    &read.gates,
                    &got,
                    &read.keep,
                ],
                &info,
                (HEADS, rows, 1),
                256,
            );
            enc.finish().unwrap();
            same(
                &format!("attention {set:?} {special:?} select {selects} whole {whole}"),
                &got,
                &want,
                filler.len() * 4,
            );
        }
    }
}

/// The filler of a buffer a kernel writes, the same for both sides.
fn pair(ctx: &Ctx, len: usize, seed: u64) -> (Buf, Buf) {
    let data = noise(len, 1.0, seed);
    (floats(ctx, &data), floats(ctx, &data))
}

#[test]
fn prepared_rows_give_the_bits_of_the_solo_kernel() {
    let mut ctx = context();
    let frozen = ctx.pso("q_attn_prep").unwrap();
    let cube = ctx.pso("attn_prep_rows").unwrap();
    let (row_bytes, kv_bytes, cache_bytes) =
        (HEADS * HEAD_DIM * 4, KV_HEADS * HEAD_DIM * 4, CACHE * 2);
    for (set, rotated, special) in ROW_SETS
        .into_iter()
        .flat_map(|set| [(set, 256usize, None), (set, 64, None)])
        .chain([
            ([1, 2, 1], 256, Some(f32::NAN)),
            ([1, 2, 1], 256, Some(f32::INFINITY)),
            ([1, 2, 1], 256, Some(1e30)),
        ])
    {
        let slots = slots(set);
        let rows: usize = set.iter().sum();
        let mut query_rows = noise(rows * HEADS * 2 * HEAD_DIM, 4.0, 29);
        let mut key_rows = noise(rows * KV_HEADS * HEAD_DIM, 4.0, 31);
        if let Some(value) = special {
            query_rows[2 * HEAD_DIM + 3] = value;
            key_rows[HEAD_DIM + 200] = value;
        } else {
            query_rows[..HEAD_DIM].fill(0.0);
        }
        let (query_rows, key_rows) = (floats(&ctx, &query_rows), floats(&ctx, &key_rows));
        let value_rows = floats(&ctx, &noise(rows * KV_HEADS * HEAD_DIM, 4.0, 37));
        let query_norm = floats(&ctx, &noise(HEAD_DIM, 1.5, 41));
        let key_norm = floats(&ctx, &noise(HEAD_DIM, 1.5, 43));
        let queries = pair(&ctx, rows * HEADS * HEAD_DIM, 47);
        let half_queries = pair(&ctx, rows * HEADS * HEAD_DIM / 2, 53);
        let keys = pair(&ctx, 3 * CACHE / 2, 59);
        let values = pair(&ctx, 3 * CACHE / 2, 61);
        let constants = [
            HEADS as u64,
            KV_HEADS as u64,
            HEAD_DIM as u64,
            rotated as u64,
            bits(1e6),
            bits(1e-6),
        ];
        let mut enc = Enc::new(&ctx, 0);
        let mut first = 0;
        for (&slot, cache) in slots.iter().zip(CACHE_SLOTS) {
            let rows_of = |buf: &Buf, bytes: usize| buf.at(first * bytes, slot.rows * bytes);
            let mut info = constants.to_vec();
            info.extend([slot.position as u64, 0]);
            launch(
                &mut enc,
                &frozen,
                &[
                    &rows_of(&query_rows, 2 * row_bytes),
                    &rows_of(&key_rows, kv_bytes),
                    &rows_of(&value_rows, kv_bytes),
                    &query_norm,
                    &key_norm,
                    &rows_of(&queries.1, row_bytes),
                    &keys.1.at(cache * cache_bytes, cache_bytes),
                    &values.1.at((cache + 1) % 3 * cache_bytes, cache_bytes),
                    &rows_of(&half_queries.1, row_bytes / 2),
                ],
                &info,
                (HEADS + KV_HEADS, slot.rows, 1),
                256,
            );
            first += slot.rows;
        }
        launch(
            &mut enc,
            &cube,
            &[
                &query_rows,
                &key_rows,
                &value_rows,
                &query_norm,
                &key_norm,
                &queries.0,
                &keys.0,
                &values.0,
                &half_queries.0,
            ],
            &table(&constants, &slots),
            (HEADS + KV_HEADS, rows, 1),
            256,
        );
        enc.finish().unwrap();
        let name = format!("prepare {set:?} rotated {rotated} {special:?}");
        for (what, (got, want)) in [
            ("queries", &queries),
            ("half queries", &half_queries),
            ("keys", &keys),
            ("values", &values),
        ] {
            same(&format!("{name}: {what}"), got, want, got.len);
        }
    }
}

#[test]
fn split_rows_give_the_bits_of_the_solo_kernel() {
    let mut ctx = context();
    let frozen = ctx.pso("q_attn_split").unwrap();
    let cube = ctx.pso("attn_split_rows").unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let (row_bytes, cache_bytes, part_bytes) = (HEADS * HEAD_DIM * 4, CACHE * 2, PARTIAL * 4);
    for set in ROW_SETS {
        let slots = slots(set);
        let rows: usize = set.iter().sum();
        let most = slots.iter().map(|&slot| splits_of(slot)).max().unwrap();
        for (special, selects) in [
            (None, 0u64),
            (None, 1),
            (Some(f32::NAN), 0),
            (Some(f32::INFINITY), 0),
        ] {
            let read = inputs(&ctx, rows, special);
            let constants = |position: usize, stride: usize| {
                vec![
                    HEADS as u64,
                    KV_HEADS as u64,
                    position as u64,
                    bits(scale),
                    selects,
                    POOL as u64,
                    POOLS as u64,
                    CHUNK as u64,
                    stride as u64,
                ]
            };
            let filler = noise(rows * HEADS * most * PARTIAL, 1.0, 67);
            let got = floats(&ctx, &filler);
            let mut want = filler.clone();
            let mut enc = Enc::new(&ctx, 0);
            let mut packed = Vec::new();
            let mut first = 0;
            for (&slot, cache) in slots.iter().zip(CACHE_SLOTS) {
                let splits = splits_of(slot);
                if splits >= 2 {
                    let part = ctx.shared(slot.rows * HEADS * splits * part_bytes).unwrap();
                    launch(
                        &mut enc,
                        &frozen,
                        &[
                            &read.queries.at(first * row_bytes, slot.rows * row_bytes),
                            &read.keys.at(cache * cache_bytes, cache_bytes),
                            &read.values.at((cache + 1) % 3 * cache_bytes, cache_bytes),
                            &part,
                            &read.keep.at(first * POOLS, slot.rows * POOLS),
                        ],
                        &constants(slot.position, splits),
                        (HEADS, slot.rows, splits),
                        256,
                    );
                    packed.push((first, slot.rows, splits, part));
                }
                first += slot.rows;
            }
            launch(
                &mut enc,
                &cube,
                &[&read.queries, &read.keys, &read.values, &got, &read.keep],
                &table(&constants(0, most), &slots),
                (HEADS, rows, most),
                256,
            );
            enc.finish().unwrap();
            for (first, count, splits, part) in packed {
                let len = splits * PARTIAL;
                let solo = part.read_f32(count * HEADS * len);
                for (at, block) in solo.chunks(len).enumerate() {
                    let to = (first * HEADS + at) * most * PARTIAL;
                    want[to..to + len].copy_from_slice(block);
                }
            }
            same(
                &format!("split {set:?} {special:?} select {selects}"),
                &got,
                &floats(&ctx, &want),
                filler.len() * 4,
            );
        }
    }
}

const STATE: usize = 128;
const KEY_GROUPS: usize = 2;
const VALUE_HEADS: usize = 4;
const CHANNELS: usize = (2 * KEY_GROUPS + VALUE_HEADS) * STATE;
const EMBED: usize = 512;

/// A sequence of the delta net's call: its rows, its slot, its current history part.
type Sequence = (usize, usize, bool);

#[test]
fn delta_net_sequences_give_the_bits_of_the_solo_kernel() {
    let mut ctx = context();
    let frozen = ctx.pso("q_gdn_fused").unwrap();
    let cube = ctx.pso("delta_net_rows").unwrap();
    let history = 3 * CHANNELS;
    let cells = VALUE_HEADS * STATE * STATE;
    let output = VALUE_HEADS * STATE;
    let calls: [&[Sequence]; 4] = [
        &[(1, 2, false), (2, 0, true), (1, 1, false)],
        &[(1, 0, true), (2, 1, false), (1, 2, true)],
        &[(8, 1, true)],
        &[(3, 1, false), (5, 2, true)],
    ];
    for (sequences, embed, special) in calls
        .into_iter()
        .flat_map(|call| [(call, EMBED, None), (call, 5120, None)])
        .chain([
            (calls[0], EMBED, Some(f32::NAN)),
            (calls[1], EMBED, Some(f32::INFINITY)),
            (calls[1], EMBED, Some(1e20)),
        ])
    {
        let rows: usize = sequences.iter().map(|sequence| sequence.0).sum();
        let mut hidden = noise(rows * embed, 1.0, 71);
        let mut channels = noise(rows * CHANNELS, 3.0, 73);
        if let Some(value) = special {
            hidden[embed + 7] = value;
            channels[CHANNELS + 300] = value;
        }
        let hidden = floats(&ctx, &hidden);
        let channels = floats(&ctx, &channels);
        let gates = floats(&ctx, &noise(rows * output, 5.0, 79));
        let unused = floats(&ctx, &noise(rows * VALUE_HEADS, 1.0, 83));
        let kernel = floats(&ctx, &noise(CHANNELS * 4, 1.0, 89));
        let bias = floats(&ctx, &noise(VALUE_HEADS, 2.0, 97));
        let slope = floats(&ctx, &[-0.1, -1.0, -0.01, -0.5]);
        let norm = floats(&ctx, &noise(STATE, 1.5, 101));
        let beta = floats(&ctx, &noise(VALUE_HEADS * embed, 0.2, 103));
        let alpha = floats(&ctx, &noise(VALUE_HEADS * embed, 0.6, 107));
        let first_part = pair(&ctx, 3 * history, 109);
        let second_part = pair(&ctx, 3 * history, 113);
        let states = pair(&ctx, 3 * cells, 127);
        let out = pair(&ctx, rows * output, 131);
        let constants = |count: usize| {
            vec![
                count as u64,
                KEY_GROUPS as u64,
                VALUE_HEADS as u64,
                CHANNELS as u64,
                bits(1e-6),
                CHANNELS as u64,
                output as u64,
                1,
                embed as u64,
                0,
                cells as u64,
            ]
        };
        for _ in 0..2 {
            let mut enc = Enc::new(&ctx, 0);
            let mut info = constants(0);
            info.truncate(9);
            info.resize(TABLE, 0);
            let mut first = 0;
            for &(count, slot, flipped) in sequences {
                let rows_of =
                    |buf: &Buf, values: usize| buf.at(first * values * 4, count * values * 4);
                let part_of = |buf: &Buf, values: usize| buf.at(slot * values * 4, values * 4);
                let parts = (
                    part_of(&first_part.1, history),
                    part_of(&second_part.1, history),
                );
                let (current, next) = if flipped {
                    (&parts.1, &parts.0)
                } else {
                    (&parts.0, &parts.1)
                };
                launch(
                    &mut enc,
                    &frozen,
                    &[
                        &rows_of(&channels, CHANNELS),
                        &rows_of(&gates, output),
                        &unused,
                        &unused,
                        &kernel,
                        current,
                        next,
                        &bias,
                        &slope,
                        &part_of(&states.1, cells),
                        &norm,
                        &rows_of(&out.1, output),
                        &beta,
                        &alpha,
                        &rows_of(&hidden, embed),
                        &unused,
                        &unused,
                    ],
                    &constants(count),
                    (VALUE_HEADS, 1, 1),
                    1024,
                );
                info.extend([
                    first as u64,
                    count as u64 | u64::from(flipped) << 8,
                    (slot * history) as u64,
                    (slot * cells) as u64,
                    (slot * history) as u64,
                    0,
                    0,
                ]);
                first += count;
            }
            launch(
                &mut enc,
                &cube,
                &[
                    &channels,
                    &gates,
                    &unused,
                    &unused,
                    &kernel,
                    &first_part.0,
                    &second_part.0,
                    &bias,
                    &slope,
                    &states.0,
                    &norm,
                    &out.0,
                    &beta,
                    &alpha,
                    &hidden,
                ],
                &info,
                (VALUE_HEADS, sequences.len(), 1),
                1024,
            );
            enc.finish().unwrap();
            let name = format!("delta net {sequences:?} embed {embed} {special:?}");
            for (what, (got, want)) in [
                ("output", &out),
                ("state", &states),
                ("first history", &first_part),
                ("second history", &second_part),
            ] {
                same(&format!("{name}: {what}"), got, want, got.len);
            }
        }
    }
}

const INDEX_DIM: usize = 128;

#[test]
fn index_caches_give_the_bits_of_the_solo_kernels() {
    let mut ctx = context();
    let (frozen_store, frozen_pool) = (
        ctx.pso("q_idx_store").unwrap(),
        ctx.pso("q_idx_pool").unwrap(),
    );
    let (store, pool) = (
        ctx.pso("index_store_rows").unwrap(),
        ctx.pso("index_pool_rows").unwrap(),
    );
    let (raw_len, pooled_len) = (CONTEXT * INDEX_DIM, POOLS * INDEX_DIM);
    for (special, rotated) in [(None, 64usize), (None, 128), (Some(f32::NAN), 64)] {
        let sequences = [(3usize, 1usize, 2usize), (8, 4, 0), (701, 3, 1)];
        let rows: usize = sequences.iter().map(|sequence| sequence.1).sum();
        let mut keys = noise(rows * INDEX_DIM, 3.0, 137);
        if let Some(value) = special {
            keys[2 * INDEX_DIM + 5] = value;
        }
        let keys = floats(&ctx, &keys);
        let norm = floats(&ctx, &noise(INDEX_DIM, 1.5, 139));
        let raw = pair(&ctx, 3 * raw_len, 149);
        let pooled = pair(&ctx, 3 * pooled_len, 151);
        let mut enc = Enc::new(&ctx, 0);
        let mut stored = vec![0u64; TABLE];
        let mut blocks = vec![POOL as u64, bits(1e-6), rotated as u64, bits(1e7)];
        blocks.resize(TABLE, 0);
        let mut first = 0;
        for (position, count, slot) in sequences {
            let raw_bytes = raw_len * 4;
            let solo_raw = raw.1.at(slot * raw_bytes, raw_bytes);
            launch(
                &mut enc,
                &frozen_store,
                &[
                    &keys.at(first * INDEX_DIM * 4, count * INDEX_DIM * 4),
                    &solo_raw,
                ],
                &[position as u64, INDEX_DIM as u64],
                (count, 1, 1),
                128,
            );
            for row in 0..count {
                stored.extend([(position + row) as u64, (slot * raw_len) as u64]);
            }
            let complete: Vec<usize> = (0..POOLS)
                .filter(|block| (position..position + count).contains(&(block * POOL + POOL - 1)))
                .collect();
            for &block in &complete {
                blocks.extend([
                    block as u64,
                    (slot * raw_len) as u64,
                    (slot * pooled_len) as u64,
                ]);
            }
            launch(
                &mut enc,
                &frozen_pool,
                &[
                    &solo_raw,
                    &norm,
                    &pooled.1.at(slot * pooled_len * 4, pooled_len * 4),
                ],
                &[
                    complete[0] as u64,
                    POOL as u64,
                    INDEX_DIM as u64,
                    bits(1e-6),
                    rotated as u64,
                    bits(1e7),
                ],
                (complete.len(), 1, 1),
                128,
            );
            first += count;
        }
        launch(
            &mut enc,
            &store,
            &[&keys, &raw.0],
            &stored,
            (rows, 1, 1),
            128,
        );
        let count = (blocks.len() - TABLE) / 3;
        launch(
            &mut enc,
            &pool,
            &[&raw.0, &norm, &pooled.0],
            &blocks,
            (count, 1, 1),
            128,
        );
        enc.finish().unwrap();
        same(&format!("raw keys {special:?}"), &raw.0, &raw.1, raw.0.len);
        let name = format!("pooled keys {special:?} rotated {rotated}");
        same(&name, &pooled.0, &pooled.1, pooled.0.len);
    }
}

/// A launch and where it was emitted: the pipeline's entry, the slot its states are of.
struct Emitted {
    entry: String,
    slot: usize,
    launch: Launch,
}

/// An encoder that records launches over slots laid out one after the other.
struct Slots {
    call: StepCx,
    step: StepCx,
    sequences: Vec<SeqRows>,
    focused: Option<usize>,
    /// The slot of an unfocused state reference.
    base: usize,
    /// Bytes of each state part of a slot; `None`: [`Encoder::state_delta`] does not know.
    placed: Option<HashMap<BufId, u64>>,
    entries: Vec<String>,
    registers: HashMap<(Option<usize>, &'static str), [u64; 6]>,
    emitted: Vec<Emitted>,
}

const FLIP: &str = "seq.q.flip";

impl Slots {
    fn new(row: &m3::Row, position: usize, sequences: Vec<SeqRows>, base: usize) -> Slots {
        let rows = sequences.last().map_or(1, |sequence| sequence.rows.end);
        let step = m3::step(rows, position, row.max_t, row.max_ctx);
        Slots {
            call: step.clone(),
            step,
            sequences,
            focused: None,
            base,
            placed: None,
            entries: Vec::new(),
            registers: HashMap::new(),
            emitted: Vec::new(),
        }
    }
    fn entries(&self) -> Vec<&str> {
        self.emitted.iter().map(|one| one.entry.as_str()).collect()
    }
}

impl Encoder for Slots {
    fn step(&self) -> &StepCx {
        &self.step
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        self.entries.push(entry.to_owned());
        Ok(self.entries.len() as PsoId - 1)
    }
    fn pso_src(&mut self, entry: &str, _src: &str) -> Result<PsoId> {
        self.pso(entry)
    }
    fn launch(&mut self, launch: Launch) {
        if !launch.grid.contains(&0) {
            self.emitted.push(Emitted {
                entry: self.entries[launch.pso as usize].clone(),
                slot: self.focused.map_or(self.base, |at| self.sequences[at].slot),
                launch,
            });
        }
    }
    fn write(&mut self, _to: BufRef, _bytes: &[u8]) -> Result<()> {
        Ok(())
    }
    fn commit(&mut self) {}
    fn barrier(&mut self) {}
    fn wait(&mut self, _event: u8, _value: u64) {}
    fn signal(&mut self, _event: u8, _value: u64) {}
    fn host(&mut self, _job: HostJob) -> Result<()> {
        Ok(())
    }
    fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
        let slot = self.focused.map(|at| self.sequences[at].slot);
        self.registers.entry((slot, key)).or_insert([0; 6])
    }
    fn tap(&mut self, _: &str, _: i32, _: BufRef, _: usize, _: usize) -> Result<()> {
        Ok(())
    }
    fn seqs(&self) -> &[SeqRows] {
        &self.sequences
    }
    fn focus(&mut self, at: Option<usize>) -> Result<()> {
        self.focused = at;
        self.step = self.call.clone();
        if let Some(at) = at {
            self.step.nt = self.sequences[at].rows.len();
            self.step.p0 = self.sequences[at].pos0;
        }
        Ok(())
    }
    fn state_delta(&mut self, part: BufRef) -> Option<u64> {
        let slot = self.sequences[self.focused?].slot;
        Some((slot - self.base) as u64 * self.placed.as_ref()?[&part.id])
    }
}

/// A mixer kernel prepared on the first layer it matches of a recorded header.
struct Mixer {
    row: m3::Row,
    kernel: &'static dyn Kernel,
    found: Match,
    load: PlanLoad,
    prep: Prep,
}

impl Mixer {
    fn new(kernel: &str, snapshots: bool) -> Mixer {
        let mut row = m3::row("q4-t8");
        row.max_ctx = 4096;
        let (_, found) = mk_q::matches(&row, kernel).remove(0);
        let kernel: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
        let mut load = mk_q::load(&row);
        load.set_tops(m3::TOPS);
        load.set_undo_rows(if snapshots { 8 } else { 1 });
        let prep = kernel
            .prepare(
                &found,
                &mut LoadCx {
                    g: &row.g,
                    x: &mut load,
                },
            )
            .unwrap();
        Mixer {
            row,
            kernel,
            found,
            load,
            prep,
        }
    }

    /// Bytes of each state part of one slot.
    fn part_bytes(&self) -> HashMap<BufId, u64> {
        let context = self.row.max_ctx as u64;
        let parts = &self.load.decls().state;
        parts
            .iter()
            .map(|&(state, part, each, fixed)| (BufId::State(state, part), each * context + fixed))
            .collect()
    }

    fn emit(&self, encoder: &mut dyn Encoder) {
        self.kernel.emit(&self.found, &self.prep, encoder).unwrap();
    }

    /// The launches of a call over `sequences`, `placed` or not; every odd slot is flipped.
    fn call(&self, sequences: &[SeqRows], placed: bool) -> Slots {
        self.call_after(sequences, placed, [0; 3])
    }

    /// [`Mixer::call`] of slots that keep `kept` rows of their last calls.
    fn call_after(&self, sequences: &[SeqRows], placed: bool, kept: [u64; 3]) -> Slots {
        let mut slots = Slots::new(&self.row, 0, sequences.to_vec(), 0);
        slots.placed = placed.then(|| self.part_bytes());
        for sequence in sequences {
            let flip = [sequence.slot as u64 % 2, 0, 0, 0, 0, 0];
            slots.registers.insert((Some(sequence.slot), FLIP), flip);
            let kept = [kept[sequence.slot], 0, 0, 0, 0, 0];
            slots
                .registers
                .insert((Some(sequence.slot), "q.kept"), kept);
        }
        self.emit(&mut slots);
        assert_eq!(slots.focused, None);
        slots
    }

    /// The launches of one sequence alone.
    fn solo(&self, sequence: &SeqRows) -> Slots {
        let mut slots = Slots::new(&self.row, sequence.pos0, Vec::new(), sequence.slot);
        slots.call = m3::step(
            sequence.rows.len(),
            sequence.pos0,
            self.row.max_t,
            self.row.max_ctx,
        );
        slots.step = slots.call.clone();
        let flip = [sequence.slot as u64 % 2, 0, 0, 0, 0, 0];
        slots.registers.insert((None, FLIP), flip);
        self.emit(&mut slots);
        slots
    }
}

/// Sequences of (position, rows, slot), their rows one after the other.
fn sequences(of: &[(usize, usize, usize)]) -> Vec<SeqRows> {
    let mut first = 0;
    of.iter()
        .map(|&(position, count, slot)| {
            first += count;
            SeqRows {
                rows: first - count..first,
                pos0: position,
                slot,
                shift: 0,
            }
        })
        .collect()
}

const MIXED: [(usize, usize, usize); 3] = [(700, 1, 2), (6, 2, 0), (300, 1, 1)];
const MIXERS: [&str; 2] = ["q_attn", "q_gdn"];
/// The projection of a sequence that selects key pools (its own: only some sequences do).
const INDEX_QUERY: &str = "gemv_bf16_512x2048";

/// What a launch does, less where its buffers lie.
fn shape(one: &Emitted) -> (String, String, Vec<u64>, [u32; 3], u32) {
    let launch = &one.launch;
    (
        one.entry.clone(),
        launch.name.clone(),
        launch.params.to_vec(),
        launch.grid,
        launch.threads,
    )
}

fn projects(one: &&Emitted) -> bool {
    one.entry.contains("gemv") && one.launch.name != INDEX_QUERY
}

/// The projections of `call` are those of one sequence with all its rows; everything else is,
/// sequence after sequence, what the sequence launches alone, on its own slot.
fn runs_per_sequence(mixer: &Mixer, call: &Slots, sequences: &[SeqRows]) {
    let rows = sequences.last().unwrap().rows.end;
    let whole = mixer.solo(&SeqRows {
        rows: 0..rows,
        pos0: 0,
        slot: 0,
        shift: 0,
    });
    let of = |slots: &Slots, project: bool| -> Vec<_> {
        let all = slots.emitted.iter();
        all.filter(|one| projects(one) == project)
            .map(|one| (one.slot, shape(one)))
            .collect()
    };
    assert_eq!(of(call, true), of(&whole, true));
    let alone: Vec<_> = sequences
        .iter()
        .flat_map(|sequence| of(&mixer.solo(sequence), false))
        .collect();
    assert_eq!(of(call, false), alone);
    let ends = [call.emitted.first(), call.emitted.last()];
    assert!(ends.iter().flatten().all(projects));
}

#[test]
fn unplaced_slots_run_per_sequence() {
    let sequences = sequences(&MIXED);
    for kernel in MIXERS {
        let mixer = Mixer::new(kernel, false);
        runs_per_sequence(&mixer, &mixer.call(&sequences, false), &sequences);
    }
}

#[test]
fn a_sequence_the_kernels_cannot_take_runs_per_sequence() {
    let past_selection = sequences(&[(5, 1, 0), (3000, 1, 1)]);
    let mixer = Mixer::new("q_attn", false);
    runs_per_sequence(&mixer, &mixer.call(&past_selection, true), &past_selection);
}

/// The prologue of a call brings the histories of all its sequences back in one launch per layer and
/// copies no state: the delta net starts from the snapshot. Unplaced slots keep their own launches.
#[test]
fn sequences_roll_back_together() {
    let mixer = Mixer::new("q_state", true);
    let layers = mk_q::layers_of(&mixer.row, "gdn").len();
    let sequences = sequences(&[(5, 1, 2), (300, 2, 1), (9, 1, 0)]);
    let launched = |placed: bool| {
        let mut slots = Slots::new(&mixer.row, 0, sequences.clone(), 0);
        slots.placed = placed.then(|| mixer.part_bytes());
        for (slot, keep) in [(0, 0), (1, 1), (2, 7)] {
            let pending = [keep, 0, 0, 0, 0, 0];
            slots.registers.insert((Some(slot), "seq.rb"), pending);
        }
        mixer.emit(&mut slots);
        for (slot, keep) in [(0, 0), (1, 1), (2, 7)] {
            assert_eq!(slots.registers[&(Some(slot), "seq.rb")][0], 0);
            let kept = slots.registers.get(&(Some(slot), "q.kept"));
            assert_eq!(
                kept.map_or(0, |words| words[0]),
                if placed { keep } else { 0 }
            );
            assert_eq!(slots.registers[&(Some(slot), FLIP)][0], 1);
        }
        let count = |name: &str| {
            let all = slots.emitted.iter();
            all.filter(|one| one.launch.name == name).count()
        };
        ["rb_ssm", "rb_conv"].map(count)
    };
    assert_eq!(launched(true), [0, layers]);
    assert_eq!(launched(false), [2 * layers, 2 * layers]);
}

/// A call whose sequences keep rollback snapshots still launches the delta net once.
#[test]
fn verified_sequences_share_the_delta_net() {
    let mixer = Mixer::new("q_gdn", true);
    for of in [
        vec![(5, 1, 0), (300, 1, 1)],
        vec![(5, 1, 0), (300, 2, 1)],
        vec![(5, 8, 2), (300, 2, 1), (9, 1, 0)],
    ] {
        let call = mixer.call(&sequences(&of), true);
        let core = call.entries().into_iter();
        let core: Vec<&str> = core.filter(|entry| !entry.contains("gemv")).collect();
        assert_eq!(core, ["delta_net_rows"], "{of:?}");
    }
}

#[test]
fn one_sequence_keeps_its_launches() {
    for kernel in MIXERS {
        let mixer = Mixer::new(kernel, false);
        for rows in [1usize, 2, 8, 9] {
            let step = m3::step(rows, 300, mixer.row.max_t, mixer.row.max_ctx);
            let mut plain = TraceEnc::new(step.clone(), None);
            mixer.emit(&mut plain);
            for sequences in [Vec::new(), sequences(&[(300, rows, 0)])] {
                let mut slots = Slots::new(&mixer.row, 300, sequences, 0);
                slots.call = step.clone();
                slots.step = step.clone();
                slots.placed = Some(mixer.part_bytes());
                mixer.emit(&mut slots);
                let launches: Vec<&Launch> = slots.emitted.iter().map(|one| &one.launch).collect();
                assert_eq!(launches.len(), plain.launches().len());
                for (got, want) in launches.iter().zip(plain.launches()) {
                    assert_eq!(
                        (&got.name, &got.bufs, &got.params, got.grid, got.threads),
                        (
                            &want.name,
                            &want.bufs,
                            &want.params,
                            want.grid,
                            want.threads
                        )
                    );
                }
                assert!(
                    slots
                        .entries()
                        .iter()
                        .all(|entry| !entry.ends_with("_rows"))
                );
            }
        }
    }
}

#[test]
fn placed_slots_share_their_launches() {
    let sequences = sequences(&MIXED);
    let launched = |kernel: &str| -> Vec<String> {
        let call = Mixer::new(kernel, false).call(&sequences, true);
        let entries = call.entries().into_iter();
        entries
            .filter(|entry| !entry.contains("gemv"))
            .map(str::to_owned)
            .collect()
    };
    let attention = ["attn_rows", "attn_split_rows", "attn_combine_rows"];
    let index = ["index_store_rows", "index_pool_rows"];
    assert_eq!(
        launched("q_attn"),
        [&["attn_prep_rows"], &index[..], &attention[..]].concat()
    );
    assert_eq!(launched("q_gdn"), ["delta_net_rows"]);
}

/// The buffers of a run: weights, scratch and the slots' states.
struct Memory {
    buffers: HashMap<BufId, Buf>,
    part_bytes: HashMap<BufId, u64>,
}

impl Memory {
    fn find(&self, one: &Emitted, at: &BufRef) -> Buf {
        let buffer = &self.buffers[&at.id];
        let slot = match at.id {
            BufId::State(..) => one.slot as u64 * self.part_bytes[&at.id],
            _ => 0,
        };
        let first = (slot + at.off) as usize;
        buffer.at(first, buffer.len - first)
    }

    fn run(&self, ctx: &mut Ctx, slots: &Slots) {
        let mut enc = Enc::new(ctx, 0);
        for one in &slots.emitted {
            let pipeline = ctx.pso(&one.entry).unwrap();
            let buffers: Vec<Buf> = one
                .launch
                .bufs
                .iter()
                .map(|at| self.find(one, at))
                .collect();
            let grid = one.launch.grid.map(|count| count as usize);
            enc.dispatch(
                &one.launch.name,
                &pipeline,
                &buffers.iter().collect::<Vec<_>>(),
                &one.launch.params,
                (grid[0], grid[1], grid[2]),
                one.launch.threads as usize,
            );
        }
        enc.finish().unwrap();
    }
}

/// Weights the launches read, by what reads them: 8-bit blocks, `bf16`, else `f32`.
fn weights(ctx: &Ctx, calls: &[&Slots]) -> HashMap<BufId, Buf> {
    let mut sizes: HashMap<BufId, (u64, &str)> = HashMap::new();
    for one in calls.iter().flat_map(|slots| &slots.emitted) {
        for (place, at) in one.launch.bufs.iter().enumerate() {
            if matches!(at.id, BufId::W(_)) {
                let kind = match one.entry.as_str() {
                    entry if entry.contains("q8") && place < 2 => "q8",
                    entry if entry.contains("bf16") && place < 1 => "bf16",
                    _ => "f32",
                };
                let size = sizes.entry(at.id).or_insert((0, kind));
                assert_eq!(size.1, kind);
                size.0 = size.0.max(at.off + at.len);
            }
        }
    }
    sizes
        .into_iter()
        .map(|(id, (len, kind))| {
            let len = len as usize;
            let data = noise(len / 2, 1.0, len as u64 + 157);
            let buffer = match kind {
                "q8" => {
                    let codes = noise(len, 127.0, 163);
                    let mut bytes: Vec<u8> = codes.iter().map(|&code| code as i8 as u8).collect();
                    for (block, scale) in bytes.chunks_exact_mut(34).zip(&data) {
                        let scale = half::f16::from_f32(scale / 2048.0);
                        block[..2].copy_from_slice(&scale.to_le_bytes());
                    }
                    let buffer = ctx.shared(len).unwrap();
                    buffer.write(&bytes);
                    buffer
                }
                "bf16" => {
                    let words: Vec<u16> = data
                        .iter()
                        .map(|&value| ((value / 32.0).to_bits() >> 16) as u16)
                        .collect();
                    let buffer = ctx.shared(len).unwrap();
                    buffer.write(&words);
                    buffer
                }
                _ => floats(ctx, &data[..len / 4]),
            };
            (id, buffer)
        })
        .collect()
}

#[test]
fn attention_over_slots_gives_the_bits_of_the_solo_calls() {
    gives_the_bits_of_the_solo_calls("q_attn", false, [0; 3]);
}

#[test]
fn the_delta_net_over_slots_gives_the_bits_of_the_solo_calls() {
    gives_the_bits_of_the_solo_calls("q_gdn", false, [0; 3]);
}

/// With rollback snapshots too: they are state parts, compared like the others.
#[test]
fn the_delta_net_keeps_the_snapshots_of_the_solo_calls() {
    gives_the_bits_of_the_solo_calls("q_gdn", true, [0; 3]);
}

/// After a rollback a sequence starts from a snapshot of its last call, as if the snapshot were
/// copied to its state before.
#[test]
fn the_delta_net_starts_from_the_kept_snapshot() {
    for kept in [[1, 0, 0], [0, 7, 2], [3, 1, 1]] {
        gives_the_bits_of_the_solo_calls("q_gdn", true, kept);
    }
}

/// The histories of sequences that roll back together get the bits of a launch for each.
#[test]
fn rolled_back_histories_give_the_bits_of_the_solo_kernel() {
    const CHANNELS: usize = 300;
    const ROWS: usize = 8;
    let mut ctx = context();
    let (solo, shared) = (
        ctx.pso("q_gdn_conv_rb").unwrap(),
        ctx.pso("history_rows").unwrap(),
    );
    let sequences: Vec<(usize, usize, bool)> = (1..=ROWS)
        .flat_map(|keep| {
            [false, true].map(|flipped| (keep - 1 + ROWS * usize::from(flipped), keep, flipped))
        })
        .rev()
        .collect();
    let slots = 2 * ROWS;
    let (history, rows) = (3 * CHANNELS, ROWS * CHANNELS);
    let kept = floats(&ctx, &noise(slots * rows, 1.0, 5));
    let parts = |ctx: &Ctx| [7, 11].map(|seed| floats(ctx, &noise(slots * history, 1.0, seed)));
    let (alone, together) = (parts(&ctx), parts(&ctx));
    let mut enc = Enc::new(&ctx, 0);
    let mut info = vec![CHANNELS as u64, 0, 0, 0];
    for &(slot, keep, flipped) in &sequences {
        let (old, new) = if flipped { (0, 1) } else { (1, 0) };
        let own = |part: &Buf, len: usize| part.at(slot * len * 4, len * 4);
        launch(
            &mut enc,
            &solo,
            &[
                &own(&alone[old], history),
                &own(&kept, rows),
                &own(&alone[new], history),
            ],
            &[CHANNELS as u64, keep as u64],
            (CHANNELS.div_ceil(256), 1, 1),
            256,
        );
        info.extend([
            keep as u64 + if flipped { 256 } else { 0 },
            (slot * history) as u64,
            (slot * history) as u64,
            (slot * rows) as u64,
        ]);
    }
    launch(
        &mut enc,
        &shared,
        &[&together[0], &together[1], &kept],
        &info,
        (CHANNELS.div_ceil(256), sequences.len(), 1),
        256,
    );
    enc.finish().unwrap();
    for (got, want) in together.iter().zip(&alone) {
        same("history", got, want, want.len);
    }
}

/// `kernel` on the device: a call over three slots leaves the outputs and the slots' states that
/// the sequences leave alone, placed or not. `kept`: the rows each slot keeps of its last call.
fn gives_the_bits_of_the_solo_calls(kernel: &str, snapshots: bool, kept: [u64; 3]) {
    let mut ctx = context();
    let mixer = Mixer::new(kernel, snapshots);
    let part_bytes = mixer.part_bytes();
    let scratch = |name: &str| mixer.load.scratch_ref(name).unwrap();
    let (hidden, mixed) = (scratch("q.cur"), scratch("q.bo"));
    let row_bytes = hidden.len as usize / mixer.row.max_t;
    for of in [
        MIXED.to_vec(),
        vec![(3, 1, 1), (255, 2, 2), (11, 1, 0)],
        vec![(1027, 2, 0), (512, 1, 2), (0, 3, 1)],
    ] {
        let sequences = sequences(&of);
        let rows = sequences.last().unwrap().rows.end;
        let solo: Vec<Slots> = sequences.iter().map(|one| mixer.solo(one)).collect();
        let calls = [true, false].map(|placed| mixer.call_after(&sequences, placed, kept));
        let every: Vec<&Slots> = solo.iter().chain(&calls).collect();
        let weights = weights(&ctx, &every);
        let input = noise(rows * row_bytes / 4, 1.0, 167);
        let memory = |ctx: &Ctx| {
            let mut buffers = weights.clone();
            for (&id, &bytes) in &part_bytes {
                let halves_part = kernel != "q_gdn" && matches!(id, BufId::State(_, 0 | 1));
                let data = noise(3 * bytes as usize / 4, 1.0, 173);
                let buffer = if halves_part && bytes > 0 && is_cache(&mixer, id) {
                    halves(ctx, &[data.as_slice(), data.as_slice()].concat())
                } else {
                    floats(ctx, &data)
                };
                buffers.insert(id, buffer);
            }
            for one in every.iter().flat_map(|slots| &slots.emitted) {
                for at in one
                    .launch
                    .bufs
                    .iter()
                    .filter(|at| !buffers.contains_key(&at.id))
                    .copied()
                    .collect::<Vec<_>>()
                {
                    let len = scratch_len(&mixer, at.id).max(at.off + at.len);
                    buffers.insert(at.id, ctx.shared(len as usize).unwrap());
                }
            }
            Memory {
                buffers,
                part_bytes: part_bytes.clone(),
            }
        };
        let alone = memory(&ctx);
        for (slot, &kept) in kept.iter().enumerate().filter(|(_, kept)| **kept > 0) {
            let BufId::State(state, _) = *part_bytes.keys().next().unwrap() else {
                panic!("a state part");
            };
            let [values, snapshots] = [2, 3].map(|part| BufId::State(state, part));
            let len = part_bytes[&values] as usize;
            let first = slot * part_bytes[&snapshots] as usize + (kept as usize - 1) * len;
            let snapshot = alone.buffers[&snapshots].at(first, len).read_f32(len / 4);
            alone.buffers[&values].at(slot * len, len).write(&snapshot);
        }
        let mut want = Vec::new();
        for (sequence, slots) in sequences.iter().zip(&solo) {
            let words = row_bytes / 4;
            let own = &input[sequence.rows.start * words..sequence.rows.end * words];
            alone.buffers[&hidden.id]
                .at(hidden.off as usize, own.len() * 4)
                .write(own);
            alone.run(&mut ctx, slots);
            let out = &alone.buffers[&mixed.id];
            want.extend(
                out.at(mixed.off as usize, own.len() * 4)
                    .read_f32(own.len()),
            );
        }
        assert!(
            want.iter().all(|value| value.is_finite()),
            "{kernel} {of:?}"
        );
        assert!(want.iter().any(|&value| value != 0.0), "{kernel} {of:?}");
        for (slots, placed) in calls.iter().zip([true, false]) {
            let batch = memory(&ctx);
            batch.buffers[&hidden.id]
                .at(hidden.off as usize, input.len() * 4)
                .write(&input);
            batch.run(&mut ctx, slots);
            let name = format!("{kernel} {of:?} placed {placed}");
            let out = batch.buffers[&mixed.id].at(mixed.off as usize, want.len() * 4);
            same(&name, &out, &floats(&ctx, &want), want.len() * 4);
            for id in part_bytes.keys() {
                let (got, want) = (&batch.buffers[id], &alone.buffers[id]);
                same(&format!("{name}: {id:?}"), got, want, got.len);
            }
        }
    }
}

/// Whether state part `id` is a K or V cache (an attention layer's first state).
fn is_cache(mixer: &Mixer, id: BufId) -> bool {
    let BufId::State(state, _) = id else {
        return false;
    };
    let node = mixer
        .row
        .g
        .nodes
        .iter()
        .find(|node| node.op == "kv_append" && node.state == Some(state));
    node.is_some()
}

/// Declared bytes of scratch `id`.
fn scratch_len(mixer: &Mixer, id: BufId) -> u64 {
    match id {
        BufId::Scratch(place) => mixer.load.decls().scratch[place as usize].1,
        _ => 0,
    }
}
