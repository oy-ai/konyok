// SPDX-License-Identifier: Apache-2.0

//! The `#[cube]` kernels that run several rows of a decode call over one weight tile
//! (`mk::gemv_rows`, `mk::swiglu_rows`): every row has the bits of the one-row
//! kernel launched for it alone.

#![cfg(target_vendor = "apple")]

use crate::{m3, mk_q};

use konyok_core::Result;
use konyok_exec::metal::buf::{Buf, Pso};
use konyok_exec::metal::fmt::{Fmt, NSG};
use konyok_exec::metal::{Ctx, Enc};
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_ir::kernel::{BufRef, Encoder, HostJob, Launch, LoadCx, PsoId, StepCx};
use konyok_ir::ty::SeqRows;
use konyok_ir::{Kernel, KernelRegistry, SeqBucket};
use konyok_quant::cube::kq::KqFmt;
use std::ops::Range;

const THREADS: usize = 32 * NSG;

/// A deterministic word stream.
struct Words(u64);

impl Words {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        self.0 >> 32
    }
    /// In `-1..1`.
    fn unit(&mut self) -> f32 {
        (self.next() % (1 << 24)) as f32 / 8_388_608.0 - 1.0
    }
}

/// Rows of random blocks: every byte is noise, every half scale is a small finite number.
fn weights(fmt: Fmt, rows: usize, columns: usize, seed: u64) -> (Vec<u8>, usize) {
    let mut words = Words(seed);
    let scale = |words: &mut Words| half::f16::from_f32(words.unit() / 64.0).to_le_bytes();
    let (block, values, scales): (usize, usize, &[usize]) = match fmt {
        Fmt::Bf16 => (2, 1, &[]),
        Fmt::Kq(KqFmt::Q8_0) => (34, 32, &[0]),
        Fmt::Kq(KqFmt::Q4K) => (144, 256, &[0, 2]),
        Fmt::Kq(KqFmt::Q5K) => (176, 256, &[0, 2]),
        Fmt::Kq(KqFmt::Q6K) => (210, 256, &[208]),
        other => panic!("{other:?}"),
    };
    let row_bytes = columns / values * block;
    let mut data = vec![0u8; rows * row_bytes];
    for chunk in data.chunks_mut(block) {
        if fmt == Fmt::Bf16 {
            chunk.copy_from_slice(&((words.unit().to_bits() >> 16) as u16).to_le_bytes());
            continue;
        }
        chunk.fill_with(|| words.next() as u8);
        for &at in scales {
            chunk[at..at + 2].copy_from_slice(&scale(&mut words));
        }
    }
    (data, row_bytes)
}

fn bytes(ctx: &Ctx, data: &[u8]) -> Buf {
    let buf = ctx.shared(data.len()).unwrap();
    buf.write(data);
    buf
}

fn floats(ctx: &Ctx, data: &[f32]) -> Buf {
    let buf = ctx.shared(data.len() * 4).unwrap();
    buf.write(data);
    buf
}

fn bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}

/// A pipeline of the one-row kernels, in a context of its own.
fn solo(entry: &str) -> Pso {
    Ctx::new().unwrap().pso(entry).unwrap()
}

struct Case {
    rows: usize,
    columns: usize,
    stride: usize,
    act: (u64, f32),
}

fn gemv_rows(ctx: &mut Ctx, fmt: Fmt, solo: &Pso, entry: &str, tokens: usize, case: &Case) {
    let &Case {
        rows,
        columns,
        stride,
        act,
    } = case;
    let (data, row_bytes) = weights(fmt, rows, columns, rows as u64 + 3);
    let weight = bytes(ctx, &data);
    let mut words = Words(tokens as u64 + 99);
    let mut activations: Vec<f32> = (0..tokens * stride).map(|_| words.unit() * 3.0).collect();
    activations[stride - 1] = 1e30;
    if tokens > 2 {
        activations[2 * stride + 7] = f32::NAN;
        activations[stride + 1] = f32::INFINITY;
    }
    let input = floats(ctx, &activations);
    let info = [
        columns as u64,
        rows as u64,
        row_bytes as u64,
        stride as u64,
        rows as u64,
        act.0,
        bits(act.1),
        tokens as u64,
    ];
    let guard = 16;
    let fill = vec![-7.5f32; tokens * rows + guard];
    let (want, got) = (floats(ctx, &fill), floats(ctx, &fill));
    let pipeline = ctx.pso(entry).unwrap();
    let mut enc = Enc::new(ctx, 0);
    for token in 0..tokens {
        enc.dispatch(
            "solo",
            solo,
            &[
                &weight,
                &input.at(token * stride * 4, stride * 4),
                &want.at(token * rows * 4, rows * 4),
            ],
            &info,
            (fmt.tiles(rows), 1, 1),
            THREADS,
        );
    }
    enc.dispatch(
        "rows",
        &pipeline,
        &[&weight, &input, &got],
        &info,
        (fmt.tiles(rows), 1, 1),
        THREADS,
    );
    enc.finish().unwrap();
    same(
        &want,
        &got,
        tokens * rows + guard,
        &format!("{entry} {rows}x{columns} T={tokens} act={act:?}"),
    );
}

/// The two buffers hold the same bits.
fn same(want: &Buf, got: &Buf, count: usize, what: &str) {
    let (want, got) = (want.read_i32(count), got.read_i32(count));
    let differ: Vec<usize> = (0..count).filter(|&at| want[at] != got[at]).collect();
    if let Some(&at) = differ.first() {
        panic!(
            "{what}: {} of {count} differ, first at {at}: want {} got {} ({:08x} {:08x})",
            differ.len(),
            f32::from_bits(want[at] as u32),
            f32::from_bits(got[at] as u32),
            want[at],
            got[at],
        );
    }
}

const CASES: [Case; 4] = [
    Case {
        rows: 130,
        columns: 512,
        stride: 512,
        act: (0, 0.0),
    },
    Case {
        rows: 5,
        columns: 512,
        stride: 640,
        act: (1, 0.75),
    },
    Case {
        rows: 1,
        columns: 2048,
        stride: 2048,
        act: (0, 0.0),
    },
    Case {
        rows: 33,
        columns: 2304,
        stride: 2304,
        act: (1, 1.0),
    },
];

fn check_gemv(fmt: Fmt, entry: impl Fn(usize) -> String) {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let solo = solo(&format!("q_gemv_{}", fmt.tag()));
    for case in &CASES {
        for tokens in 2..=if fmt == Fmt::Kq(KqFmt::Q6K) { 8 } else { 32 } {
            gemv_rows(&mut ctx, fmt, &solo, &entry(tokens), tokens, case);
        }
    }
}

#[test]
fn six_bit_rows_have_the_bits_of_their_own_launches() {
    check_gemv(Fmt::Kq(KqFmt::Q6K), |tokens| {
        format!("gemv_rows_q6k_{tokens}")
    });
}

#[test]
fn four_bit_rows_have_the_bits_of_their_own_launches() {
    check_gemv(Fmt::Kq(KqFmt::Q4K), |_| "gemv_rows_q4k".into());
}

#[test]
fn five_bit_rows_have_the_bits_of_their_own_launches() {
    check_gemv(Fmt::Kq(KqFmt::Q5K), |_| "gemv_rows_q5k".into());
}

/// The Q8_0 kernel over two weights that share their input, `tokens` rows in one launch, against
/// `q_gemvt_q8` launched for each row alone.
fn eight_bit_pair(ctx: &mut Ctx, solo: &Pso, tokens: usize, case: &Case) {
    let &Case {
        rows,
        columns,
        stride,
        act,
    } = case;
    let more = rows / 2 + 3;
    let (first, row_bytes) = weights(Fmt::Kq(KqFmt::Q8_0), rows, columns, rows as u64 + 3);
    let (second, _) = weights(Fmt::Kq(KqFmt::Q8_0), more, columns, rows as u64 + 4);
    let (first, second) = (bytes(ctx, &first), bytes(ctx, &second));
    let mut words = Words(tokens as u64 + 99);
    let mut activations: Vec<f32> = (0..tokens * stride).map(|_| words.unit() * 3.0).collect();
    activations[stride - 1] = 1e30;
    if tokens > 2 {
        activations[2 * stride + 7] = f32::NAN;
        activations[stride + 1] = f32::INFINITY;
    }
    let input = floats(ctx, &activations);
    let info = |tokens: usize| {
        let sizes = [columns, rows, more, row_bytes, row_bytes, stride, tokens];
        let mut info = sizes.map(|word| word as u64).to_vec();
        info.extend([act.0, bits(act.1)]);
        info
    };
    let guard = 16;
    let [(want, got), (want_more, got_more)] = [rows, more].map(|height| {
        let fill = vec![-7.5f32; tokens * height + guard];
        (floats(ctx, &fill), floats(ctx, &fill))
    });
    let pipeline = ctx.pso("gemv_rounds_q8").unwrap();
    let mut enc = Enc::new(ctx, 0);
    for token in 0..tokens {
        enc.dispatch(
            "solo",
            solo,
            &[
                &first,
                &second,
                &input.at(token * stride * 4, stride * 4),
                &want.at(token * rows * 4, rows * 4),
                &want_more.at(token * more * 4, more * 4),
            ],
            &info(1),
            (rows + more, 1, 1),
            128,
        );
    }
    enc.dispatch(
        "rows",
        &pipeline,
        &[&first, &second, &input, &got, &got_more],
        &info(tokens),
        (rows + more, 1, 1),
        128,
    );
    enc.finish().unwrap();
    let what = format!("{rows}+{more}x{columns} T={tokens} act={act:?}");
    same(&want, &got, tokens * rows + guard, &format!("{what} first"));
    same(
        &want_more,
        &got_more,
        tokens * more + guard,
        &format!("{what} second"),
    );
}

#[test]
fn eight_bit_rows_have_the_bits_of_their_own_launches() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let solo = solo("q_gemvt_q8_1_1");
    for case in &CASES {
        for tokens in (1..=9).chain([16, 24, 31, 32]) {
            eight_bit_pair(&mut ctx, &solo, tokens, case);
        }
    }
}

#[test]
fn brain_float_rows_have_the_bits_of_their_own_launches() {
    check_gemv(Fmt::Bf16, |_| "gemv_rows_bf16".into());
}

/// `rows` x `columns` weights of `fmt` as a model has them, with the rows of 1, 3 and 7 drafts.
fn check_large(fmt: Fmt, sizes: &[(usize, usize)], entry: impl Fn(usize) -> String) {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let solo = solo(&format!("q_gemv_{}", fmt.tag()));
    for &(rows, columns) in sizes {
        let case = Case {
            rows,
            columns,
            stride: columns,
            act: (0, 0.0),
        };
        for tokens in [2, 4, 8] {
            gemv_rows(&mut ctx, fmt, &solo, &entry(tokens), tokens, &case);
        }
    }
}

/// The output table of Qwen4-35B-A3B in UD-Q4_K_XL.
#[test]
fn a_whole_output_table_has_the_bits_of_single_launches() {
    check_large(Fmt::Kq(KqFmt::Q6K), &[(248_320, 2048)], |tokens| {
        format!("gemv_rows_q6k_{tokens}")
    });
}

/// The feed-forward and n-gram weights of the dense Qwen4.
#[test]
fn wide_weights_have_the_bits_of_single_launches() {
    let sizes = [(5120, 6144), (5120, 17_408), (12_288, 5120)];
    check_large(Fmt::Bf16, &sizes, |_| "gemv_rows_bf16".into());
}

/// The output table of the dense Qwen4, 2.5 GB.
#[test]
#[ignore = "2.5 GB of weights"]
fn a_dense_output_table_has_the_bits_of_single_launches() {
    check_large(Fmt::Bf16, &[(248_320, 5120)], |_| "gemv_rows_bf16".into());
}

/// Launches the kernel that lists the pairs of `chosen` by expert; gives its list.
fn couples(enc: &mut Enc, ctx: &Ctx, couple: &Pso, chosen: &Buf, pairs: usize) -> Buf {
    let list = ctx.shared(pairs * 4).unwrap();
    enc.dispatch(
        "couple",
        couple,
        &[chosen, &list],
        &[pairs as u64],
        (pairs.div_ceil(256), 1, 1),
        256,
    );
    list
}

/// Pairs of the same expert are listed together, in their order, and in twos.
#[test]
fn pairs_are_coupled_by_expert() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let couple = ctx.pso("couple_pairs").unwrap();
    for (pairs, experts) in [(1usize, 4u64), (16, 5), (256, 90), (512, 60), (512, 1)] {
        let mut words = Words(pairs as u64);
        let picks: Vec<i32> = (0..pairs)
            .map(|_| (words.next() % experts) as i32)
            .collect();
        let chosen = ctx.shared(pairs * 4).unwrap();
        chosen.write(&picks);
        let mut enc = Enc::new(&ctx, 0);
        let list = couples(&mut enc, &ctx, &couple, &chosen, pairs);
        enc.finish().unwrap();
        let mut order: Vec<usize> = (0..pairs).collect();
        order.sort_by_key(|&pair| picks[pair]);
        let runs = order.chunk_by(|&one, &other| picks[one] == picks[other]);
        let expected: Vec<i32> = runs
            .flat_map(|run| {
                run.chunks(2).flat_map(|two| {
                    let lead = |at| if at == 0 { two.len() } else { 0 };
                    two.iter()
                        .enumerate()
                        .map(move |(at, &pair)| (4 * pair + lead(at)) as i32)
                })
            })
            .collect();
        assert_eq!(
            list.read_i32(pairs),
            expected,
            "{pairs} pairs of {experts} experts"
        );
    }
}

/// Eight experts, two per row, the same expert picked by several rows: the launch by row and the one
/// by expert.
fn check_swiglu(routed: KqFmt) {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let (columns, slots, experts) = (256usize, 2usize, 8usize);
    let (routed, shared) = (Fmt::Kq(routed), Fmt::Kq(KqFmt::Q8_0));
    let (tag, shared_tag) = (routed.tag(), shared.tag());
    let solo = solo(&format!("q_glu2_{tag}_{shared_tag}"));
    let pipeline = ctx
        .pso(&format!("swiglu_shared_rows_{tag}_{shared_tag}"))
        .unwrap();
    let couple = ctx.pso("couple_pairs").unwrap();
    let by_two = ctx
        .pso(&format!("gate_experts_{tag}_{shared_tag}"))
        .unwrap();
    let height = routed.nr().min(shared.nr());
    for rows in [64usize, 61] {
        let (gate, row_bytes) = weights(routed, experts * rows, columns, 5);
        let (up, _) = weights(routed, experts * rows, columns, 6);
        let (shared_gate, shared_row_bytes) = weights(shared, rows, columns, 7);
        let (shared_up, _) = weights(shared, rows, columns, 8);
        let [gate, up, shared_gate, shared_up] =
            [&gate, &up, &shared_gate, &shared_up].map(|data| bytes(&ctx, data));
        for tokens in 1..=8usize {
            let mut words = Words(tokens as u64);
            let mut activations: Vec<f32> =
                (0..tokens * columns).map(|_| words.unit() * 3.0).collect();
            if tokens > 2 {
                activations[columns + 9] = f32::NAN;
            }
            let input = floats(&ctx, &activations);
            let picks: Vec<i32> = (0..tokens * slots)
                .map(|pair| [3, 7, 3, 0, 7, 3][pair % 6])
                .collect();
            let chosen = ctx.shared(picks.len() * 4).unwrap();
            chosen.write(&picks);
            let info = |tokens: usize| {
                [
                    columns,
                    rows,
                    row_bytes,
                    row_bytes,
                    rows * row_bytes,
                    rows * row_bytes,
                    slots,
                    shared_row_bytes,
                    shared_row_bytes,
                    tokens * slots,
                    tokens,
                ]
                .map(|word| word as u64)
            };
            let tiles = rows.div_ceil(height * NSG);
            let routed_fill = vec![-7.5f32; tokens * slots * rows + 8];
            let shared_fill = vec![-7.5f32; tokens * rows + 8];
            let [want, got, sorted] = [(); 3].map(|()| floats(&ctx, &routed_fill));
            let [shared_want, shared_got, shared_sorted] =
                [(); 3].map(|()| floats(&ctx, &shared_fill));
            let mut enc = Enc::new(&ctx, 0);
            for token in 0..tokens {
                let pairs = token * slots;
                enc.dispatch(
                    "solo",
                    &solo,
                    &[
                        &gate,
                        &up,
                        &input.at(token * columns * 4, columns * 4),
                        &chosen.at(pairs * 4, slots * 4),
                        &want.at(pairs * rows * 4, slots * rows * 4),
                        &shared_gate,
                        &shared_up,
                        &shared_want.at(token * rows * 4, rows * 4),
                    ],
                    &info(1)[..10],
                    (tiles, 1, slots + 1),
                    THREADS,
                );
            }
            enc.dispatch(
                "rows",
                &pipeline,
                &[
                    &gate,
                    &up,
                    &input,
                    &chosen,
                    &got,
                    &shared_gate,
                    &shared_up,
                    &shared_got,
                ],
                &info(tokens),
                (tiles, 1, tokens * slots + 1),
                THREADS,
            );
            let list = couples(&mut enc, &ctx, &couple, &chosen, tokens * slots);
            enc.dispatch(
                "by_two",
                &by_two,
                &[
                    &gate,
                    &up,
                    &input,
                    &chosen,
                    &list,
                    &sorted,
                    &shared_gate,
                    &shared_up,
                    &shared_sorted,
                ],
                &info(tokens),
                (tiles, 1, tokens * slots + 1),
                THREADS,
            );
            enc.finish().unwrap();
            for (label, routed, shared) in [
                ("by row", &got, &shared_got),
                ("by expert", &sorted, &shared_sorted),
            ] {
                let what = format!("{tag} rows {rows} T={tokens} {label}");
                same(&want, routed, routed_fill.len(), &format!("{what} routed"));
                same(
                    &shared_want,
                    shared,
                    shared_fill.len(),
                    &format!("{what} shared"),
                );
            }
        }
    }
}

#[test]
fn four_bit_swiglu_has_the_bits_of_the_one_row_launches() {
    check_swiglu(KqFmt::Q4K);
}

#[test]
fn five_bit_swiglu_has_the_bits_of_the_one_row_launches() {
    check_swiglu(KqFmt::Q5K);
}

/// The output products of the experts by expert, `columns` values per weight row, against the one-row
/// launches.
fn check_projection(routed: KqFmt, columns: usize) {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let (rows, slots, experts) = (300usize, 3usize, 8usize);
    let (routed, shared) = (Fmt::Kq(routed), Fmt::Kq(KqFmt::Q8_0));
    let tag = routed.tag();
    let solo = solo(&format!("q_down_{tag}_{}", shared.tag()));
    let parts = (1024 / columns).max(1);
    let suffix = if parts > 1 {
        format!("_{parts}")
    } else {
        String::new()
    };
    let pipelines = [
        "couple_pairs".to_string(),
        "gemv_rows_q8_tiles".to_string(),
        format!("project_experts_{tag}{suffix}"),
        "add_experts".to_string(),
    ];
    let [couple, once, project, add] = pipelines.map(|entry| ctx.pso(&entry).unwrap());
    let height = routed.nr().min(shared.nr());
    let (weight, row_bytes) = weights(routed, experts * rows, columns, 15);
    let (shared_weight, shared_bytes) = weights(shared, rows, columns, 17);
    let [weight, shared_weight] = [&weight, &shared_weight].map(|data| bytes(&ctx, data));
    for tokens in 1..=9usize {
        let mut words = Words(tokens as u64 + 7);
        let mut noise = |count: usize| -> Vec<f32> { (0..count).map(|_| words.unit()).collect() };
        let pairs = tokens * slots;
        let mut values = noise(pairs * columns);
        if tokens > 2 {
            values[4 * columns + 9] = f32::NAN;
        }
        let [input, shares, shared_input, gate] =
            [values, noise(pairs), noise(tokens * columns), noise(tokens)]
                .map(|data| floats(&ctx, &data));
        let picks: Vec<i32> = (0..pairs)
            .map(|pair| [3, 7, 0, 5, 3, 7, 3][pair % 7])
            .collect();
        let chosen = ctx.shared(pairs * 4).unwrap();
        chosen.write(&picks);
        let fill = vec![-7.5f32; tokens * rows + 8];
        let [want, got] = [(); 2].map(|()| floats(&ctx, &fill));
        let info = [
            columns,
            rows,
            row_bytes,
            rows * row_bytes,
            slots,
            columns,
            shared_bytes,
        ]
        .map(|word| word as u64);
        let mut enc = Enc::new(&ctx, 0);
        for token in 0..tokens {
            let first = token * slots;
            enc.dispatch(
                "solo",
                &solo,
                &[
                    &weight,
                    &input.at(first * columns * 4, slots * columns * 4),
                    &chosen.at(first * 4, slots * 4),
                    &shares.at(first * 4, slots * 4),
                    &shared_weight,
                    &shared_input.at(token * columns * 4, columns * 4),
                    &gate.at(token * 4, 4),
                    &want.at(token * rows * 4, rows * 4),
                ],
                &info,
                (rows.div_ceil(height * NSG), 1, 1),
                THREADS,
            );
        }
        let list = couples(&mut enc, &ctx, &couple, &chosen, pairs);
        enc.dispatch(
            "shared",
            &once,
            &[&shared_weight, &shared_input, &got],
            &[columns, rows, shared_bytes, columns, rows, 0, 0, tokens].map(|word| word as u64),
            (rows.div_ceil(shared.nr() * NSG), 1, 1),
            THREADS,
        );
        let products = ctx.shared(pairs * rows * 4).unwrap();
        enc.dispatch(
            "project",
            &project,
            &[&weight, &input, &chosen, &list, &products],
            &info[..4],
            (rows.div_ceil(height * parts * NSG), 1, pairs),
            THREADS,
        );
        enc.dispatch(
            "add",
            &add,
            &[&products, &shares, &gate, &got],
            &[rows as u64, slots as u64],
            (rows.div_ceil(256), tokens, 1),
            256,
        );
        enc.finish().unwrap();
        same(
            &want,
            &got,
            fill.len(),
            &format!("{tag} {columns} columns T={tokens}"),
        );
    }
}

#[test]
fn output_products_by_expert_have_the_bits_of_the_one_row_launches() {
    for routed in [KqFmt::Q4K, KqFmt::Q5K, KqFmt::Q6K] {
        for columns in [256, 512, 1024] {
            check_projection(routed, columns);
        }
    }
}

#[test]
fn convolution_of_several_sequences_has_the_bits_of_their_own_launches() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let solo = solo("q_ple_conv");
    let pipeline = ctx.pso("conv_rows").unwrap();
    let (channels, taps, dilation) = (300usize, 3usize, 3usize);
    let kept = (taps - 1) * dilation;
    let slots = [(2usize, 1usize), (0, 7), (3, 2)];
    let rows: usize = slots.iter().map(|&(_, count)| count).sum();
    let mut words = Words(41);
    let mut noise = |count: usize| -> Vec<f32> { (0..count).map(|_| words.unit()).collect() };
    let mut normed = noise(rows * channels);
    normed[5 * channels + 4] = f32::NAN;
    let [normed, gated, weight] =
        [normed, noise(rows * channels), noise(channels * taps)].map(|data| floats(&ctx, &data));
    let (past, streams) = (noise(4 * kept * channels), noise(rows * channels));
    let [want_past, got_past] = [(); 2].map(|()| floats(&ctx, &past));
    let [want, got] = [(); 2].map(|()| floats(&ctx, &streams));
    let after = noise(4 * 8 * kept * channels);
    let [want_after, got_after] = [(); 2].map(|()| floats(&ctx, &after));
    let row = channels * 4;
    let mut table = vec![channels as u64, taps as u64, dilation as u64, 0];
    let mut enc = Enc::new(&ctx, 0);
    let mut first = 0;
    for (slot, count) in slots {
        let (keeps, kept_first) = (count > 1, slot * 8 * kept * channels);
        let kept_words = if keeps { kept_first + 1 } else { 0 };
        let words = [first, count, slot * kept * channels, kept_words];
        table.extend(words.map(|word| word as u64));
        let span = |buf: &Buf| buf.at(first * row, count * row);
        let own = want_past.at(slot * kept * row, kept * row);
        enc.dispatch(
            "solo",
            &solo,
            &[
                &span(&normed),
                &span(&gated),
                &own,
                &weight,
                &span(&want),
                &want_after.at(kept_first * 4, 8 * kept * row),
            ],
            &[channels, count, taps, dilation, usize::from(keeps)].map(|word| word as u64),
            (channels.div_ceil(256), 1, 1),
            256,
        );
        first += count;
    }
    enc.dispatch(
        "rows",
        &pipeline,
        &[&normed, &gated, &got_past, &weight, &got, &got_after],
        &table,
        (channels.div_ceil(256), slots.len(), 1),
        256,
    );
    enc.finish().unwrap();
    same(&want, &got, rows * channels, "streams");
    same(&want_past, &got_past, 4 * kept * channels, "histories");
    same(&want_after, &got_after, after.len(), "snapshots");
}

#[test]
fn gathered_rows_are_copies() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let pipeline = ctx.pso("gather_rows").unwrap();
    let width = 700usize;
    let mut words = Words(13);
    let data: Vec<i32> = (0..6 * width).map(|_| words.next() as i32).collect();
    let wanted = [0usize, 2, 5];
    let mut expected: Vec<i32> = wanted
        .iter()
        .flat_map(|&row| data[row * width..(row + 1) * width].to_vec())
        .collect();
    expected.extend([-1; 8]);
    let input = ctx.shared(data.len() * 4).unwrap();
    input.write(&data);
    let got = ctx.shared(expected.len() * 4).unwrap();
    got.write(&vec![-1i32; expected.len()]);
    let mut info = vec![width as u64];
    info.extend(wanted.map(|row| row as u64));
    let mut enc = Enc::new(&ctx, 0);
    enc.dispatch(
        "rows",
        &pipeline,
        &[&input, &got],
        &info,
        (width.div_ceil(256), wanted.len(), 1),
        256,
    );
    enc.finish().unwrap();
    assert_eq!(got.read_i32(expected.len()), expected);
}

/// Three decode sequences of one call: rows 0, 1..3 and 3 of slots 2, 0 and 1.
struct Sequences {
    trace: TraceEnc,
    call: StepCx,
    focused: Option<usize>,
    current: StepCx,
    seqs: Vec<SeqRows>,
    /// Each sequence's tokens ([`Encoder::history`]).
    tokens: Vec<Vec<u32>>,
    /// The bytes between two slots' states ([`Encoder::state_delta`]).
    between: Option<u64>,
}

impl Sequences {
    fn new(row: &m3::Row, tokens: Vec<Vec<u32>>, between: Option<u64>) -> Sequences {
        let mut call = m3::step(4, 0, row.max_t, row.max_ctx);
        call.want = (0..4).collect();
        call.class.seqs = SeqBucket::Many;
        let seq = |rows: Range<usize>, position, slot| SeqRows {
            rows,
            pos0: position,
            slot,
            shift: 0,
        };
        Sequences {
            trace: TraceEnc::new(call.clone(), None),
            current: call.clone(),
            call,
            focused: None,
            seqs: vec![seq(0..1, 5, 2), seq(1..3, 1, 0), seq(3..4, 9, 1)],
            tokens,
            between,
        }
    }
}

impl Encoder for Sequences {
    fn step(&self) -> &StepCx {
        &self.current
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        self.trace.pso(entry)
    }
    fn pso_src(&mut self, entry: &str, src: &str) -> Result<PsoId> {
        self.trace.pso_src(entry, src)
    }
    fn launch(&mut self, launch: Launch) {
        self.trace.launch(launch);
    }
    fn write(&mut self, to: BufRef, data: &[u8]) -> Result<()> {
        self.trace.write(to, data)
    }
    fn commit(&mut self) {}
    fn barrier(&mut self) {}
    fn wait(&mut self, _event: u8, _value: u64) {}
    fn signal(&mut self, _event: u8, _value: u64) {}
    fn host(&mut self, _job: HostJob) -> Result<()> {
        Ok(())
    }
    fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
        self.trace.regs(key)
    }
    fn tap(&mut self, _: &str, _: i32, _: BufRef, _: usize, _: usize) -> Result<()> {
        Ok(())
    }
    fn history(&self) -> &[u32] {
        &self.tokens[self.focused.unwrap_or(0)]
    }
    fn seqs(&self) -> &[SeqRows] {
        &self.seqs
    }
    fn focus(&mut self, place: Option<usize>) -> Result<()> {
        self.focused = place;
        self.current = self.call.clone();
        if let Some(place) = place {
            self.current.nt = self.seqs[place].rows.len();
            self.current.p0 = self.seqs[place].pos0;
        }
        Ok(())
    }
    fn state_delta(&mut self, _state: BufRef) -> Option<u64> {
        let slot = self.focused.map_or(0, |place| self.seqs[place].slot);
        self.between.map(|bytes| bytes * slot as u64)
    }
}

/// The launches of the first match of `kernel` on `row` for the call of [`Sequences`].
fn launches(row: &m3::Row, kernel: &str, encoder: &mut Sequences) -> Vec<Launch> {
    let found: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
    let mut load = mk_q::load(row);
    let (_, matched) = mk_q::matches(row, kernel).remove(0);
    let mut context = LoadCx {
        g: &row.g,
        x: &mut load,
    };
    let part = found.prepare(&matched, &mut context).unwrap();
    found.emit(&matched, &part, encoder).unwrap();
    encoder.trace.launches().to_vec()
}

fn named<'a>(launches: &'a [Launch], name: &str) -> Vec<&'a Launch> {
    launches.iter().filter(|one| one.name == name).collect()
}

/// Several sequences: each large weight and the shared expert are launched once for all rows, and
/// the per-sequence work runs in one launch when the encoder knows every slot's place and tokens.
#[test]
fn a_call_of_several_sequences_reads_a_weight_once() {
    let row = m3::row("q4-t8");
    let tokens = vec![vec![7; 6], vec![8; 3], vec![9; 10]];
    let run = |kernel: &str, tokens: &[Vec<u32>], between: Option<u64>| {
        launches(
            &row,
            kernel,
            &mut Sequences::new(&row, tokens.to_vec(), between),
        )
    };
    let count = |list: &[Launch], name: &str| named(list, name).len();

    let picked = run("q_pick", &tokens, None);
    let head = named(&picked, "gemv_rows_q6k_248320x2048");
    assert_eq!(head.len(), 1);
    assert_eq!((head[0].grid[2], head[0].params[7]), (1, 4));

    let last = run("q_last", &tokens, None);
    let gathered = named(&last, "gather_rows");
    assert_eq!(gathered.len(), 1);
    assert_eq!(gathered[0].params[1..], [0, 1, 2, 3]);
    assert_eq!(count(&last, "gather_row"), 0);

    let experts = run("q_moe", &tokens, None);
    let gated: Vec<&Launch> = experts
        .iter()
        .filter(|one| one.name.starts_with("glu2"))
        .collect();
    assert_eq!(gated.len(), 1);
    assert!(gated[0].name.starts_with("glu2_rows_"));
    assert_eq!(gated[0].params[10], 4);
    assert_eq!(u64::from(gated[0].grid[2]), 4 * gated[0].params[6] + 1);

    let slot = 4 * 1024;
    let layer = run("q_ple", &tokens, Some(slot));
    assert_eq!(count(&layer, "gemv_rows_bf16_8192x2048"), 1);
    assert_eq!(count(&layer, "gemv_rows_bf16_2048x2048"), 1);
    assert_eq!(count(&layer, "ple_gate"), 1);
    assert_eq!(count(&layer, "ple_conv"), 0);
    let convolved = named(&layer, "ple_conv_rows");
    assert_eq!(convolved.len(), 1);
    let table = [0, 1, 2048, 0, 1, 2, 0, 0, 3, 1, 1024, 0];
    assert_eq!(convolved[0].params[4..], table);
    let apart = run("q_ple", &tokens, None);
    let rows: Vec<u64> = named(&apart, "ple_conv")
        .iter()
        .map(|one| one.params[1])
        .collect();
    assert_eq!((rows, count(&apart, "ple_gate")), (vec![1, 2, 1], 1));

    let embedded = run("q_embed", &tokens, None);
    let names: Vec<&str> = embedded.iter().map(|one| one.name.as_str()).collect();
    assert_eq!(names, ["embed"], "the host makes the table's rows");
}

/// Device time of one launch per row, of the one launch over all rows, and of one launch per row
/// again (the A/A control), interleaved, on the size of a large output projection. Prints; asserts
/// nothing (a shared GPU is noisy).
#[test]
#[ignore = "a measurement: run alone on an idle GPU with --ignored --nocapture"]
fn gemv_rows_device_time() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    for (fmt, rows, columns, tokens) in [
        (Fmt::Kq(KqFmt::Q6K), 248_320usize, 2048usize, 2usize),
        (Fmt::Kq(KqFmt::Q6K), 248_320, 2048, 4),
        (Fmt::Kq(KqFmt::Q6K), 248_320, 2048, 6),
        (Fmt::Kq(KqFmt::Q6K), 248_320, 2048, 8),
        (Fmt::Bf16, 8192, 2048, 6),
        (Fmt::Kq(KqFmt::Q4K), 16_384, 2048, 6),
    ] {
        let solo = solo(&format!("q_gemv_{}", fmt.tag()));
        let entry = match fmt {
            Fmt::Kq(KqFmt::Q6K) => format!("gemv_rows_q6k_{tokens}"),
            _ => format!("gemv_rows_{}", fmt.tag()),
        };
        let once = ctx.pso(&entry).unwrap();
        let (data, row_bytes) = weights(fmt, rows, columns, 3);
        let weight = bytes(&ctx, &data);
        let input = floats(&ctx, &vec![0.25f32; tokens * columns]);
        let out = floats(&ctx, &vec![0f32; tokens * rows]);
        let info = [columns, rows, row_bytes, columns, rows, 0, 0, tokens].map(|word| word as u64);
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        for round in 0..43 {
            for turn in 0..3 {
                let side = (round + turn) % 3;
                let (pipeline, words, slices) = match side {
                    1 => (&once, &info[..], 1),
                    _ => (&solo, &info[..7], tokens),
                };
                let mut enc = Enc::new(&ctx, 0);
                for _ in 0..4 {
                    enc.dispatch(
                        "gemv",
                        pipeline,
                        &[&weight, &input, &out],
                        words,
                        (fmt.tiles(rows), 1, slices),
                        THREADS,
                    );
                }
                let spans = enc.finish().unwrap();
                let busy: f64 = spans.iter().map(|(start, end)| end - start).sum();
                if round >= 3 {
                    times[side].push(busy / 4.0 * 1e6);
                }
            }
        }
        let quartiles = |mut values: Vec<f64>| {
            values.sort_by(f64::total_cmp);
            [values[10], values[20], values[30]]
        };
        let ratio = |side: usize| {
            let pairs = times[side].iter().zip(&times[0]);
            quartiles(pairs.map(|(new, base)| new / base).collect())
        };
        println!(
            "{} {rows}x{columns} T={tokens}: us {:.1?} once {:.1?}; once / each {:.4?}, each / each {:.4?}",
            fmt.tag(),
            quartiles(times[0].clone()),
            quartiles(times[1].clone()),
            ratio(1),
            ratio(2),
        );
    }
}

/// One shape of the experts' output projections: weight rows, values per routed and per shared row.
struct Output {
    rows: usize,
    columns: usize,
    shared_columns: usize,
}

/// The output projections of several rows, against one launch of the one-row kernel per row.
fn check_down(routed: KqFmt) {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let (slots, experts) = (3usize, 8usize);
    let (routed, shared) = (Fmt::Kq(routed), Fmt::Kq(KqFmt::Q8_0));
    let (tag, shared_tag) = (routed.tag(), shared.tag());
    let solo = solo(&format!("q_down_{tag}_{shared_tag}"));
    let once = ctx.pso("gemv_rows_q8_tiles").unwrap();
    let height = routed.nr().min(shared.nr());
    let shapes = [
        (130, 512, 512, 2),
        (61, 256, 512, 4),
        (64, 768, 256, 1),
        (33, 2048, 2304, 1),
    ];
    for (rows, columns, shared_columns, parts) in shapes {
        let shape = Output {
            rows,
            columns,
            shared_columns,
        };
        let suffix = if parts > 1 {
            format!("_{parts}")
        } else {
            String::new()
        };
        let entry = format!("down_rows_{tag}_{shared_tag}{suffix}");
        let pipeline = ctx.pso(&entry).unwrap();
        for tokens in [1usize, 2, 3, 8, 32] {
            let kernels = [&solo, &once, &pipeline];
            let what = format!("{entry} {rows}x{columns} T={tokens}");
            let order = [height * parts, experts, slots];
            down_rows(
                &ctx,
                kernels,
                (routed, shared),
                &shape,
                order,
                tokens,
                &what,
            );
        }
    }
}

fn down_rows(
    ctx: &Ctx,
    [solo, once, pipeline]: [&Pso; 3],
    (routed, shared): (Fmt, Fmt),
    shape: &Output,
    [lines, experts, slots]: [usize; 3],
    tokens: usize,
    what: &str,
) {
    let &Output {
        rows,
        columns,
        shared_columns,
    } = shape;
    let (weight, row_bytes) = weights(routed, experts * rows, columns, 15);
    let (shared_weight, shared_row_bytes) = weights(shared, rows, shared_columns, 17);
    let [weight, shared_weight] = [&weight, &shared_weight].map(|data| bytes(ctx, data));
    let mut words = Words(tokens as u64 + 5);
    let mut noise = |count: usize| -> Vec<f32> { (0..count).map(|_| words.unit() * 3.0).collect() };
    let mut middle = noise(tokens * slots * columns);
    if tokens > 2 {
        middle[slots * columns + 9] = f32::NAN;
        middle[2 * slots * columns + 3] = f32::INFINITY;
    }
    let input = floats(ctx, &middle);
    let shared_input = floats(ctx, &noise(tokens * shared_columns));
    let shares = floats(ctx, &noise(tokens * slots));
    let gates = floats(ctx, &noise(tokens));
    let picks: Vec<i32> = (0..tokens * slots)
        .map(|pair| [3, 7, 3, 0, 7][pair % 5])
        .collect();
    let chosen = ctx.shared(picks.len() * 4).unwrap();
    chosen.write(&picks);
    let count = tokens * rows + 16;
    let [want, got] = [(); 2].map(|()| floats(ctx, &vec![-7.5f32; count]));
    let info = [
        columns,
        rows,
        row_bytes,
        rows * row_bytes,
        slots,
        shared_columns,
        shared_row_bytes,
    ]
    .map(|word| word as u64);
    let mut enc = Enc::new(ctx, 0);
    let height = routed.nr().min(shared.nr());
    for token in 0..tokens {
        let pairs = token * slots;
        enc.dispatch(
            "down_solo",
            solo,
            &[
                &weight,
                &input.at(pairs * columns * 4, slots * columns * 4),
                &chosen.at(pairs * 4, slots * 4),
                &shares.at(pairs * 4, slots * 4),
                &shared_weight,
                &shared_input.at(token * shared_columns * 4, shared_columns * 4),
                &gates.at(token * 4, 4),
                &want.at(token * rows * 4, rows * 4),
            ],
            &info,
            (rows.div_ceil(height * NSG), 1, 1),
            THREADS,
        );
    }
    enc.dispatch(
        "gemv_rows_shared",
        once,
        &[&shared_weight, &shared_input, &got],
        &[
            shared_columns as u64,
            rows as u64,
            shared_row_bytes as u64,
            shared_columns as u64,
            rows as u64,
            0,
            0,
            tokens as u64,
        ],
        (rows.div_ceil(shared.nr() * NSG), 1, 1),
        THREADS,
    );
    let tiles = rows.div_ceil(lines * NSG);
    enc.dispatch(
        "down_rows",
        pipeline,
        &[&weight, &input, &chosen, &shares, &gates, &got],
        &info[..5],
        (tiles, 1, tokens),
        THREADS,
    );
    enc.finish().unwrap();
    same(&want, &got, count, what);
}

#[test]
fn four_bit_output_projections_have_the_bits_of_their_own_launches() {
    check_down(KqFmt::Q4K);
}

#[test]
fn five_bit_output_projections_have_the_bits_of_their_own_launches() {
    check_down(KqFmt::Q5K);
}

#[test]
fn six_bit_output_projections_have_the_bits_of_their_own_launches() {
    check_down(KqFmt::Q6K);
}
