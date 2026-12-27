// SPDX-License-Identifier: Apache-2.0

//! The `#[cube]` kernels of a decode call that may round (`mk/half_matmul.rs`, `mk/pointwise.rs`)
//! against the MSL text a prompt runs for the same step: one launch of each on the same buffers,
//! every byte of every buffer compared, so a write to the wrong place shows too. The sums of the
//! products are ordered differently, so those agree within [`SUM_ORDER`].

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::metal::buf::{Buf, Pso};
use konyok_exec::metal::{Ctx, Enc};
use konyok_quant::cube::kq::{KqFmt, gemm_source};
use konyok_quant::cube::moe::{MAP_SRC, gemm_id_source};
use konyok_quant::cube::tensor_ops::{TopsMode, TopsTile};

/// Threads of a group of the pointwise kernels.
const LINE: usize = 256;
/// Rows a product may read past the last one.
const SPARE_ROWS: usize = 63;

/// The text of the prompt's kernels and a context for each side.
struct Twins {
    library: String,
    text: Ctx,
    cube: Ctx,
}

/// How far two results are apart.
#[derive(Debug)]
#[allow(dead_code)]
struct Apart {
    values: usize,
    differ: usize,
    /// The largest difference over the largest magnitude of the buffer.
    relative: f32,
}

type Launch<'a> = (&'a [u64], (usize, usize, usize), usize);

/// The words of all buffers after `pipeline` ran on copies of `buffers`.
fn run(ctx: &Ctx, pipeline: &Pso, buffers: &[Vec<u8>], launch: Launch<'_>) -> Vec<Vec<i32>> {
    let (info, grid, threads) = launch;
    let bound: Vec<Buf> = buffers
        .iter()
        .map(|data| {
            let buffer = ctx.shared(data.len()).unwrap();
            buffer.write(data);
            buffer
        })
        .collect();
    let views: Vec<&Buf> = bound.iter().collect();
    let mut enc = Enc::new(ctx, 0);
    enc.dispatch("twin", pipeline, &views, info, grid, threads);
    enc.finish().unwrap();
    bound
        .iter()
        .zip(buffers)
        .map(|(buffer, data)| buffer.read_i32(data.len() / 4))
        .collect()
}

impl Twins {
    fn new() -> Twins {
        m3::link();
        Twins {
            library: m3::old_lib("q", &m3::fmts()).unwrap(),
            text: Ctx::new().unwrap(),
            cube: Ctx::new().unwrap(),
        }
    }

    /// `launch` of the text `entry` of `source` and of the kernel `cube`.
    fn run(
        &mut self,
        (entry, source): (&str, &str),
        cube: &str,
        buffers: &[Vec<u8>],
        launch: Launch<'_>,
    ) -> [Vec<Vec<i32>>; 2] {
        let (text, kernel) = (
            self.text.pso_src(entry, source).unwrap(),
            self.cube.pso(cube).unwrap(),
        );
        [
            run(&self.text, &text, buffers, launch),
            run(&self.cube, &kernel, buffers, launch),
        ]
    }

    /// [`same_bits`] of the kernel `entry` and the text of that name.
    fn same(&mut self, entry: &str, case: &str, buffers: &[Vec<u8>], launch: Launch<'_>) {
        let library = self.library.clone();
        let results = self.run((entry, &library), entry, buffers, launch);
        same_bits(&format!("{entry} {case}"), buffers, &results);
    }
}

/// Fails when a byte of a buffer differs, or when the launch wrote nothing.
fn same_bits(case: &str, buffers: &[Vec<u8>], [want, got]: &[Vec<Vec<i32>>; 2]) {
    let before = |data: &[u8]| -> Vec<i32> {
        data.chunks_exact(4)
            .map(|word| i32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect()
    };
    assert!(
        want.iter()
            .zip(buffers)
            .any(|(after, data)| *after != before(data)),
        "{case}: the launch wrote nothing"
    );
    for (index, (want, got)) in want.iter().zip(got).enumerate() {
        let differ: Vec<usize> = (0..want.len()).filter(|&at| want[at] != got[at]).collect();
        assert!(
            differ.is_empty(),
            "{case}: buffer {index}: {} of {} words differ, first at {:?}",
            differ.len(),
            want.len(),
            differ.first()
        );
    }
}

fn apart_of(want: &[i32], got: &[i32]) -> Apart {
    let pairs = || {
        want.iter()
            .zip(got)
            .map(|(left, right)| (f32::from_bits(*left as u32), f32::from_bits(*right as u32)))
    };
    let top = pairs().fold(0.0f32, |top, (left, _)| top.max(left.abs()));
    assert!(top > 0.0, "the text gave only zeros");
    let most = pairs().fold(0.0f32, |most, (left, right)| {
        let apart = (left - right).abs();
        if apart.is_nan() {
            f32::INFINITY
        } else {
            most.max(apart)
        }
    });
    Apart {
        values: want.len(),
        differ: pairs()
            .filter(|(left, right)| left.to_bits() != right.to_bits())
            .count(),
        relative: most / top.max(f32::MIN_POSITIVE),
    }
}

struct Noise(u64);

impl Noise {
    fn word(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        self.0 >> 33
    }

    fn values(&mut self, count: usize, span: f32) -> Vec<f32> {
        (0..count)
            .map(|_| ((self.word() >> 7) as f32 / 8_388_608.0 * 2.0 - 1.0) * span)
            .collect()
    }

    fn floats(&mut self, count: usize, span: f32) -> Vec<u8> {
        bytes(&self.values(count, span))
    }

    fn halves(&mut self, count: usize, span: f32) -> Vec<u8> {
        self.values(count, span)
            .iter()
            .flat_map(|&value| half::f16::from_f32(value).to_le_bytes())
            .collect()
    }

    fn picks(&mut self, count: usize, below: usize) -> Vec<u8> {
        (0..count)
            .flat_map(|_| ((self.word() as usize % below) as u32).to_le_bytes())
            .collect()
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// `value` as a launch word.
fn word(value: f32) -> u64 {
    u64::from(value.to_bits())
}

fn line(count: usize) -> (usize, usize, usize) {
    (count.div_ceil(LINE), 1, 1)
}

#[test]
fn pointwise_kernels_give_the_bits_of_their_text() {
    let mut twins = Twins::new();
    let mut noise = Noise(3);
    let count = 2 * 1000;
    let mut wide = noise.values(count, 30.0);
    for (place, value) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 1e-41]
        .into_iter()
        .enumerate()
    {
        wide[place * 7] = value;
    }
    let wide = bytes(&wide);
    let copied = [wide.clone(), noise.floats(count, 1.0)];
    twins.same(
        "q_copy",
        "",
        &copied,
        (&[count as u64 - 3], line(count), LINE),
    );
    let info = [count as u64 - 3, word(0.37)];
    twins.same(
        "q_act",
        "",
        std::slice::from_ref(&wide),
        (&info, line(count), LINE),
    );
    let halves = [wide.clone(), noise.halves(4 * 500, 1.0)];
    twins.same("q_to_half", "", &halves, (&[300, 4, 500], (2, 4, 1), LINE));
    let gathered = [wide.clone(), noise.picks(6, 5), noise.halves(6 * 400, 1.0)];
    twins.same("q_gather_half", "", &gathered, (&[400], (2, 6, 1), LINE));
    for mode in [0, 1] {
        let gated = [
            wide.clone(),
            noise.floats(count, 5.0),
            noise.halves(count, 1.0),
            noise.floats(count, 1.0),
        ];
        let info = [count as u64 - 4, mode];
        twins.same(
            "q_swiglu",
            &format!("{mode}"),
            &gated,
            (&info, line(count), LINE),
        );
    }
    let pairs = [wide.clone(), noise.floats(count / 2, 1.0)];
    let info = [200, count as u64 / 2];
    twins.same("q_swiglu_cat", "", &pairs, (&info, line(count / 2), LINE));
}

#[test]
fn sums_of_partials_and_experts_give_the_bits_of_their_text() {
    let mut twins = Twins::new();
    let mut noise = Noise(5);
    let (width, rows, parts) = (320, 9, 10);
    for act in [0, 1] {
        let buffers = [
            noise.floats(width * rows * parts, 3.0),
            noise.floats(width * rows, 1.0),
        ];
        let info = [width as u64, rows as u64, parts as u64, act, word(0.7)];
        let launch: Launch<'_> = (&info, (2, rows, 1), LINE);
        twins.same("q_splitk_reduce", &format!("act {act}"), &buffers, launch);
    }
    let experts = 8;
    let buffers = [
        noise.floats(width * rows * experts, 3.0),
        noise.picks(rows * experts, rows * experts),
        noise.floats(rows * experts, 1.0),
        noise.floats(width * rows, 2.0),
        noise.floats(rows, 1.0),
        noise.floats(width * rows, 1.0),
    ];
    let info = [width as u64, experts as u64];
    twins.same("q_combine", "", &buffers, (&info, (2, rows, 1), LINE));
}

#[test]
fn tile_lists_are_the_same() {
    let mut twins = Twins::new();
    let mut noise = Noise(7);
    for (experts, most, height) in [(256usize, 70, 32u64), (1024, 3, 32), (60, 2000, 64)] {
        let table: Vec<u8> = (0..experts)
            .flat_map(|_| {
                let rows = noise.word() as u32 % most;
                [1u32, 2, rows].into_iter().flat_map(u32::to_le_bytes)
            })
            .collect();
        let tiles = vec![0xAAu8; 8 * (experts * (most as usize / height as usize + 1) + 1)];
        let info = [experts as u64, height];
        let case = format!("{experts} experts");
        twins.same(
            "q_moe_tiles",
            &case,
            &[table, tiles],
            (&info, (1, 1, 1), 1024),
        );
    }
}

#[test]
fn experts_are_bucketed_alike() {
    let mut twins = Twins::new();
    let mut noise = Noise(41);
    for (rows, experts) in [(8usize, 256usize), (600, 60), (4096, 256)] {
        let blank = vec![0xEEu8; rows * 4];
        let buffers = [
            noise.picks(rows, experts),
            blank.clone(),
            blank,
            vec![0u8; experts * 12],
        ];
        let info = [rows as u64, experts as u64, 8];
        let case = format!("{rows} rows");
        let results = twins.run(
            ("konyok_moe_map", MAP_SRC),
            "bucket_experts",
            &buffers,
            (&info, (experts, 1, 1), 256),
        );
        same_bits(&case, &buffers, &results);
    }
}

fn weight(noise: &mut Noise, format: KqFmt, rows: usize, columns: usize) -> (Vec<u8>, usize) {
    if format == KqFmt::F32 {
        return (noise.floats(rows * columns, 1.0), columns * 4);
    }
    let (values, size, scales): (usize, usize, &[usize]) = match format {
        KqFmt::Q4K => (256, 144, &[0, 2]),
        KqFmt::Q5K => (256, 176, &[0, 2]),
        KqFmt::Q6K => (256, 210, &[208]),
        _ => (32, 34, &[0]),
    };
    let row = columns / values * size;
    let mut data: Vec<u8> = (0..rows * row).map(|_| noise.word() as u8).collect();
    for block in data.chunks_mut(size) {
        for &place in scales {
            let scale = half::f16::from_f32(noise.values(1, 0.01)[0]);
            block[place..place + 2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    (data, row)
}

const FORMATS: [KqFmt; 4] = [KqFmt::Q8_0, KqFmt::Q4K, KqFmt::Q5K, KqFmt::Q6K];

/// The summation orders differ; the sums may by this share of the largest one.
const SUM_ORDER: f32 = 2e-6;

#[test]
fn products_are_those_of_their_text() {
    let mut twins = Twins::new();
    let mut noise = Noise(31);
    for format in FORMATS.into_iter().chain([KqFmt::F32]) {
        for (height, rows, columns) in [
            (64, 128usize, 512usize),
            (64, 100, 256),
            (32, 320, 1024),
            (128, 256, 6144),
        ] {
            for (width, tokens) in [(64, 64usize), (64, 70), (32, 32), (32, 20), (32, 40)] {
                let tile = TopsTile::new(height, width, 4, 32, false);
                let (entry, source) = gemm_source(tile, TopsMode::Half, &[format]);
                let (data, row) = weight(&mut noise, format, rows, columns);
                let input = noise.halves((tokens + SPARE_ROWS) * columns, 1.0);
                let out = vec![0u8; tokens * rows * 4];
                let buffers = [data, input, vec![0u8; 16], out];
                let grid = (tokens.div_ceil(width), rows.div_ceil(height), 1);
                let info = [columns, tokens, rows, row, grid.1].map(|size| size as u64);
                let cube = entry.replacen("konyok_", "half_", 1);
                let [want, got] = twins.run((&entry, &source), &cube, &buffers, (&info, grid, 128));
                let apart = apart_of(&want[3], &got[3]);
                assert!(
                    apart.relative < SUM_ORDER,
                    "{entry} {tokens} x {rows}: {apart:?}"
                );
            }
        }
    }
}

/// The splits of a weight's columns add up to the whole product, whatever tile computes them.
#[test]
fn splits_add_up_to_the_whole_product() {
    const SPLIT: usize = 512;
    let mut ctx = Ctx::new().unwrap();
    let mut noise = Noise(37);
    let floats = |words: &[i32]| -> Vec<f32> {
        words
            .iter()
            .map(|&word| f32::from_bits(word as u32))
            .collect()
    };
    for (height, end, rows, columns) in [
        (32, "_q8_half_s4", 256usize, 8192usize),
        (64, "d_q8_half_s4", 100, 1024),
        (128, "d_q8_half_s4", 1024, 2048),
    ] {
        for (width, tokens) in [(32, 16usize), (32, 27), (64, 64)] {
            let whole = ctx
                .pso(&format!("half_kq_gemm_{height}x{width}s4k32{end}"))
                .unwrap();
            let split = ctx
                .pso(&format!("half_kq_gemm_{height}x{width}s4k32{end}_sk"))
                .unwrap();
            let splits = columns / SPLIT;
            let (data, row) = weight(&mut noise, KqFmt::Q8_0, rows, columns);
            let input = noise.halves((tokens + SPARE_ROWS) * columns, 1.0);
            let tiles = (tokens.div_ceil(width), rows.div_ceil(height));
            let product = |columns: usize, splits: usize, extra: &[usize], kernel: &Pso| {
                let info: Vec<u64> = [columns, tokens, rows, row, tiles.1]
                    .iter()
                    .chain(extra)
                    .map(|&size| size as u64)
                    .collect();
                let out = vec![0u8; splits * tokens * rows * 4];
                let buffers = [data.clone(), input.clone(), vec![0u8; 16], out];
                let grid = (tiles.0, tiles.1, splits);
                floats(&run(&ctx, kernel, &buffers, (&info, grid, 128))[3])
            };
            let want = product(columns, 1, &[], &whole);
            let parts = product(SPLIT, splits, &[columns, SPLIT / 32 * 34], &split);
            let most = want.iter().fold(0.0f32, |top, value| top.max(value.abs()));
            assert!(most > 0.0);
            for (at, want) in want.iter().enumerate() {
                let sum: f32 = parts.iter().skip(at).step_by(tokens * rows).sum();
                assert!(
                    (sum - want).abs() <= SUM_ORDER * most,
                    "{height}x{width}, {tokens} tokens, value {at}: {sum} for {want}"
                );
            }
        }
    }
}

#[test]
fn expert_products_are_those_of_whole_weights() {
    let mut twins = Twins::new();
    let mut noise = Noise(37);
    let (columns, rows, experts) = (512usize, 96usize, 3usize);
    let counts = [70usize, 0, 5];
    let bucketed: usize = counts.iter().sum();
    for format in FORMATS {
        for height in [16usize, 32, 64] {
            let tile = TopsTile::new(32, height, 4, 64, false);
            for pair in [false, true] {
                let (entry, source) = gemm_id_source(tile, TopsMode::Half, format, pair);
                let staged = matches!(format, KqFmt::Q4K | KqFmt::Q5K);
                let cube_entry = format!(
                    "{}{}_tl",
                    entry.replacen("konyok_", "half_", 1),
                    if staged { "_vst" } else { "" }
                );
                let (first, row) = weight(&mut noise, format, experts * rows, columns);
                let (second, _) = weight(&mut noise, format, experts * rows, columns);
                let (mut table, mut tiles, mut start) = (Vec::new(), Vec::new(), 0);
                for (expert, &count) in counts.iter().enumerate() {
                    table.extend([expert as u32, start as u32, count as u32]);
                    for token in (0..count).step_by(height) {
                        tiles.extend([expert as u32, token as u32]);
                    }
                    start += count;
                }
                let listed = tiles.len() / 2;
                let words = |values: &[u32]| -> Vec<u8> {
                    values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect()
                };
                let tiles = words(&[&[listed as u32, 0][..], &tiles].concat());
                let out = vec![0u8; bucketed * rows * 4];
                let buffers = [
                    first,
                    noise.halves((bucketed + SPARE_ROWS) * columns, 1.0),
                    tiles,
                    out.clone(),
                    words(&table),
                    second,
                    out,
                ];
                let info = [columns, bucketed, rows, row, rows * row, experts];
                let info = info.map(|size| size as u64);
                let banks = 1 + usize::from(pair);
                let row_tiles = rows / 32;
                let text = twins.text.pso_src(&entry, &source).unwrap();
                let grid = (5, row_tiles, banks * experts);
                let want = run(&twins.text, &text, &buffers, (&info, grid, 128));
                let kernel = twins.cube.pso(&cube_entry).unwrap();
                let grid = (listed + 4, row_tiles, banks);
                let got = run(&twins.cube, &kernel, &buffers, (&info, grid, 128));
                for index in [3, 6].into_iter().take(banks) {
                    let apart = apart_of(&want[index], &got[index]);
                    assert!(
                        apart.relative < SUM_ORDER,
                        "{cube_entry} {index}: {apart:?}"
                    );
                }
            }
        }
    }
}
