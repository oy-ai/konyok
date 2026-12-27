// SPDX-License-Identifier: Apache-2.0

//! The Qwen4 decode kernels write the bytes the MSL kernels they replaced wrote:
//! `fixtures/cube/q_decode.tsv` holds one digest per case, taken from the MSL text on the GPU its
//! first line names, before that text was deleted.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic, clippy::print_stdout)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::metal::buf::Buf;
use konyok_exec::metal::fmt::{Fmt, NSG};
use konyok_exec::metal::{Ctx, Enc};
use konyok_quant::cube::kq::KqFmt;

const Q4: Fmt = Fmt::Kq(KqFmt::Q4K);
const Q5: Fmt = Fmt::Kq(KqFmt::Q5K);
const Q6: Fmt = Fmt::Kq(KqFmt::Q6K);
const Q8: Fmt = Fmt::Kq(KqFmt::Q8_0);
const TILE_THREADS: usize = 32 * NSG;
const WIDTH: usize = 2048;
const STREAMS: usize = 4;
const EXPERTS: usize = 256;
const TAKEN: usize = 8;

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
    fn floats(&mut self, count: usize, span: f32) -> Vec<u8> {
        (0..count)
            .flat_map(|_| (self.unit() * span).to_le_bytes())
            .collect()
    }
    /// Rows of random blocks of `format`, and the bytes of one.
    fn weights(&mut self, format: Fmt, rows: usize, columns: usize) -> (Vec<u8>, usize) {
        let (block, values, scales): (usize, usize, &[usize]) = match format {
            Fmt::Bf16 => (2, 1, &[]),
            Q8 => (34, 32, &[0]),
            Q4 => (144, 256, &[0, 2]),
            Q5 => (176, 256, &[0, 2]),
            Q6 => (210, 256, &[208]),
            other => panic!("{other:?}"),
        };
        let row_bytes = columns / values * block;
        let mut data = vec![0u8; rows * row_bytes];
        for chunk in data.chunks_mut(block) {
            if format == Fmt::Bf16 {
                let high = (self.unit().to_bits() >> 16) as u16;
                chunk.copy_from_slice(&high.to_le_bytes());
                continue;
            }
            chunk.fill_with(|| self.next() as u8);
            for &at in scales {
                let scale = half::f16::from_f32(self.unit() / 64.0);
                chunk[at..at + 2].copy_from_slice(&scale.to_le_bytes());
            }
        }
        (data, row_bytes)
    }
}

fn integers(values: impl IntoIterator<Item = i32>) -> Vec<u8> {
    values.into_iter().flat_map(i32::to_le_bytes).collect()
}

/// Room for `count` values an output buffer starts with.
fn room(count: usize) -> Vec<u8> {
    (0..count + 16)
        .flat_map(|_| (-7.5f32).to_le_bytes())
        .collect()
}

fn bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}

/// One launch.
struct Case {
    entry: String,
    what: String,
    buffers: Vec<Vec<u8>>,
    info: Vec<u64>,
    grid: (usize, usize, usize),
    threads: usize,
}

/// FNV-1a over the bytes of every buffer of `case`.
fn digest(buffers: &[Buf], case: &Case) -> u64 {
    let words = buffers
        .iter()
        .zip(&case.buffers)
        .flat_map(|(buffer, bytes)| buffer.read_i32(bytes.len() / 4));
    words
        .flat_map(i32::to_le_bytes)
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

const DIGESTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/cube/q_decode.tsv"
);

/// The buffers of `case` after its launch.
fn run(ctx: &mut Ctx, case: &Case) -> Vec<Buf> {
    let pipeline = ctx.pso(&case.entry).unwrap();
    let buffers: Vec<Buf> = case
        .buffers
        .iter()
        .map(|bytes| {
            let buffer = ctx.shared(bytes.len()).unwrap();
            buffer.write(bytes);
            buffer
        })
        .collect();
    let bound: Vec<&Buf> = buffers.iter().collect();
    let mut enc = Enc::new(ctx, 0);
    enc.dispatch(
        "case",
        &pipeline,
        &bound,
        &case.info,
        case.grid,
        case.threads,
    );
    enc.finish().unwrap();
    buffers
}

/// Entry, case and digest of what the kernel of `case` writes, a line of the record.
fn written(ctx: &mut Ctx, case: &Case) -> String {
    let buffers = run(ctx, case);
    format!(
        "{}\t{}\t{:016x}",
        case.entry,
        case.what,
        digest(&buffers, case)
    )
}

/// Every case writes the recorded bytes. Another GPU than the record's only runs them: its math
/// functions may round differently.
fn check(cases: Vec<Case>) {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let recorded = std::fs::read_to_string(DIGESTS).unwrap();
    let known: Vec<&str> = recorded.lines().collect();
    let same_gpu = known[0] == format!("gpu\t{}", ctx.gpu());
    let lines: Vec<String> = cases.iter().map(|case| written(&mut ctx, case)).collect();
    if !same_gpu {
        println!(
            "not compared: recorded on {}, this is {}",
            known[0],
            ctx.gpu()
        );
        return;
    }
    let wrong: Vec<String> = lines
        .into_iter()
        .filter(|line| !known.contains(&line.as_str()))
        .collect();
    assert!(wrong.is_empty(), "not recorded:\n{}", wrong.join("\n"));
}

fn eight_bit_case(tokens: usize, rows: usize, columns: usize, act: (u64, f32)) -> Case {
    let mut words = Words(tokens as u64);
    let more = rows / 2 + 3;
    let (first, row_bytes) = words.weights(Q8, rows, columns);
    let (second, _) = words.weights(Q8, more, columns);
    let sizes = [columns, rows, more, row_bytes, row_bytes, columns, tokens];
    let mut info = sizes.map(|word| word as u64).to_vec();
    info.extend([act.0, bits(act.1)]);
    Case {
        entry: format!("q_gemvt_q8_{tokens}_1"),
        what: format!("{rows}+{more}x{columns} act {act:?}"),
        buffers: vec![
            first,
            second,
            words.floats(tokens * columns, 3.0),
            room(tokens * rows),
            room(tokens * more),
        ],
        info,
        grid: (rows + more, 1, 1),
        threads: 128,
    }
}

fn eight_bit_products_cases() -> Vec<Case> {
    let cases = (1..=8).flat_map(|tokens| {
        [
            (130, 512, (0, 0.0)),
            (5, 2048, (1, 0.25)),
            (256, 8192, (1, 0.25)),
        ]
        .map(|(rows, columns, act)| eight_bit_case(tokens, rows, columns, act))
    });
    cases.into_iter().collect()
}

#[test]
fn eight_bit_products_agree() {
    check(eight_bit_products_cases());
}

/// The norm of the streams: `flags` are combine, norm, inject; `form` how the half rows are written.
fn norm_case(rows: usize, width: usize, split: usize, flags: [u64; 3], form: u64) -> Case {
    let mut words = Words((rows + split) as u64);
    let values = rows * STREAMS * width;
    let partials = STREAMS * split;
    let info = [
        width as u64,
        STREAMS as u64,
        bits(1e-6),
        flags[0],
        flags[1],
        flags[2],
        split as u64,
        partials as u64,
        form,
    ];
    Case {
        entry: "q_hc_pre".into(),
        what: format!("rows {rows} width {width} split {split} {flags:?} form {form}"),
        buffers: vec![
            words.floats(values, 2.0),
            words.floats(rows * width, 0.5),
            words.floats(rows * partials * STREAMS, 0.2),
            words.floats(STREAMS * width, 1.0),
            words.floats(STREAMS * STREAMS * width, 0.05),
            room(values),
            room(rows * partials * STREAMS),
            room(values),
            room(values / 2),
        ],
        info: info.to_vec(),
        grid: (STREAMS * split, rows, 1),
        threads: 256,
    }
}

fn stream_norms_cases() -> Vec<Case> {
    let flags = [[1, 1, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0]];
    let decode = flags.map(|flags| norm_case(16, WIDTH, 8, flags, 0));
    let wide = flags.map(|flags| norm_case(16, 5120, 10, flags, 0));
    let whole = flags.map(|flags| norm_case(16, WIDTH, 1, flags, 0));
    let halves = [1, 3].map(|form| norm_case(3, WIDTH, 1, [1, 1, 1], form));
    let cases = decode.into_iter().chain(wide).chain(whole).chain(halves);
    cases.into_iter().collect()
}

#[test]
fn stream_norms_agree() {
    check(stream_norms_cases());
}

fn mix_case(tokens: usize, columns: usize, rank: usize) -> Case {
    let mut words = Words(tokens as u64 + 40);
    let (weight, row_bytes) = words.weights(Q8, STREAMS * WIDTH, rank);
    Case {
        entry: if columns == 4 {
            "q_hc_upmix_s4".into()
        } else {
            "q_hc_upmix_s".into()
        },
        what: format!("tokens {tokens} rank {rank}"),
        buffers: vec![
            weight,
            words.floats(tokens * rank, 2.0),
            words.floats(tokens * STREAMS * WIDTH, 2.0),
            room(tokens * WIDTH),
        ],
        info: [WIDTH, STREAMS, rank, row_bytes, tokens]
            .map(|word| word as u64)
            .to_vec(),
        grid: (WIDTH / columns, 1, 1),
        threads: 128,
    }
}

fn stream_mixes_cases() -> Vec<Case> {
    let cases = (1..=8)
        .flat_map(|tokens| {
            [(4, 256), (8, 256), (8, 288), (8, 320), (4, 512)].map(|at| (tokens, at))
        })
        .map(|(tokens, (columns, rank))| mix_case(tokens, columns, rank));
    cases.into_iter().collect()
}

#[test]
fn stream_mixes_agree() {
    check(stream_mixes_cases());
}

/// A launch of more than eight rows writes what the launches of its groups of eight write.
#[test]
fn wide_stream_mixes_agree() {
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    for (tokens, (columns, rank)) in [9, 16, 19, 32, 64]
        .into_iter()
        .flat_map(|tokens| [(4, 256), (8, 288), (4, 512)].map(|at| (tokens, at)))
    {
        let whole = mix_case(tokens, columns, rank);
        let got = run(&mut ctx, &whole)[3].read_i32(tokens * WIDTH);
        let mut want = Vec::new();
        for first in (0..tokens).step_by(8) {
            let rows = (tokens - first).min(8);
            let mut part = mix_case(rows, columns, rank);
            part.buffers[0].clone_from(&whole.buffers[0]);
            for (at, values) in [(1, rank), (2, STREAMS * WIDTH)] {
                part.buffers[at] =
                    whole.buffers[at][first * values * 4..][..rows * values * 4].to_vec();
            }
            want.extend(run(&mut ctx, &part)[3].read_i32(rows * WIDTH));
        }
        assert!(got == want, "{tokens} rows, {columns} columns, rank {rank}");
    }
}

fn router_case(tokens: usize) -> Case {
    let mut words = Words(tokens as u64 + 70);
    Case {
        entry: "q_router_route".into(),
        what: format!("tokens {tokens}"),
        buffers: vec![
            words.floats(EXPERTS * WIDTH, 0.1),
            words.floats(WIDTH, 0.1),
            words.floats(tokens * WIDTH, 1.0),
            room(tokens * EXPERTS),
            room(tokens * TAKEN),
            room(tokens * TAKEN),
            room(tokens),
            vec![0; tokens * 4],
        ],
        info: [WIDTH, EXPERTS, TAKEN, WIDTH]
            .map(|word| word as u64)
            .to_vec(),
        grid: (EXPERTS + 1, 1, tokens),
        threads: 256,
    }
}

/// `special` is written over some scores: ties, and scores that are no number.
fn route_case(tokens: usize, experts: usize, special: Option<f32>) -> Case {
    let mut words = Words((tokens + experts) as u64);
    let mut scores = words.floats(tokens * experts, 4.0);
    if let Some(value) = special {
        for score in scores.chunks_mut(4).step_by(3) {
            score.copy_from_slice(&value.to_le_bytes());
        }
    }
    Case {
        entry: "q_route".into(),
        what: format!("tokens {tokens} experts {experts} {special:?}"),
        buffers: vec![
            scores,
            words.floats(tokens, 1.0),
            room(tokens * TAKEN),
            room(tokens * TAKEN),
            room(tokens),
        ],
        info: [experts, TAKEN, experts, 1]
            .map(|word| word as u64)
            .to_vec(),
        grid: (tokens, 1, 1),
        threads: 256,
    }
}

fn float_pair_case(tokens: usize) -> Case {
    let mut words = Words(tokens as u64 + 90);
    Case {
        entry: "q_gemv2_f32ks".into(),
        what: format!("tokens {tokens}"),
        buffers: vec![
            words.floats(33 * WIDTH, 0.1),
            words.floats(2 * WIDTH, 0.1),
            words.floats(tokens * WIDTH, 1.0),
            room(tokens * 33),
            room(tokens * 2),
        ],
        info: [WIDTH, 33, 2, WIDTH].map(|word| word as u64).to_vec(),
        grid: (35, 1, tokens),
        threads: 256,
    }
}

fn expert_choices_cases() -> Vec<Case> {
    let special = [None, Some(4.5), Some(f32::NEG_INFINITY)];
    let routes = [1, 5]
        .into_iter()
        .flat_map(|tokens| [40, 256, 1000].map(|experts| (tokens, experts)))
        .flat_map(|(tokens, experts)| special.map(|value| route_case(tokens, experts, value)));
    let cases = [1, 8, 32]
        .map(router_case)
        .into_iter()
        .chain(routes)
        .chain([1, 4].map(float_pair_case));
    cases.into_iter().collect()
}

#[test]
fn expert_choices_agree() {
    check(expert_choices_cases());
}

fn slice_case(
    format: Fmt,
    tokens: usize,
    (rows, columns): (usize, usize),
    act: (u64, f32),
) -> Case {
    let mut words = Words(rows as u64);
    let (weight, row_bytes) = words.weights(format, rows, columns);
    let sizes = [columns, rows, row_bytes, columns, rows].map(|word| word as u64);
    Case {
        entry: format!("q_gemv_{}", format.tag()),
        what: format!("{rows}x{columns} tokens {tokens} act {act:?}"),
        buffers: vec![
            weight,
            words.floats(tokens * columns, 3.0),
            room(tokens * rows),
        ],
        info: sizes.into_iter().chain([act.0, bits(act.1)]).collect(),
        grid: (format.tiles(rows), 1, tokens),
        threads: TILE_THREADS,
    }
}

fn slice_pair_case(format: Fmt, tokens: usize) -> Case {
    let (rows, more, columns) = (130, 37, 2048);
    let mut words = Words(tokens as u64 + 11);
    let (first, row_bytes) = words.weights(format, rows, columns);
    let (second, _) = words.weights(format, more, columns);
    let tiles = format.tiles(rows);
    Case {
        entry: format!("q_gemv2_{}", format.tag()),
        what: format!("tokens {tokens}"),
        buffers: vec![
            first,
            second,
            words.floats(tokens * columns, 3.0),
            room(tokens * rows),
            room(tokens * more),
        ],
        info: [columns, rows, more, row_bytes, row_bytes, tiles, columns]
            .map(|word| word as u64)
            .to_vec(),
        grid: (tiles + format.tiles(more), 1, tokens),
        threads: TILE_THREADS,
    }
}

fn sliced_products_cases() -> Vec<Case> {
    let formats = [Q4, Q5, Q6, Fmt::Bf16];
    let shapes = [((130, 512), (0, 0.0)), ((5, 2048), (1, 0.75))];
    let single = formats.into_iter().flat_map(|format| {
        shapes.map(|(shape, act)| slice_case(format, 1 + shape.0 % 3, shape, act))
    });
    let pairs = formats
        .into_iter()
        .flat_map(|format| [1, 3].map(|tokens| slice_pair_case(format, tokens)));
    let cases = single.chain(pairs);
    cases.into_iter().collect()
}

#[test]
fn sliced_products_agree() {
    check(sliced_products_cases());
}

const EXPERT_ROWS: usize = 512;
const STORED: usize = 6;

fn picks(count: usize) -> Vec<u8> {
    integers((0..count).map(|pair| [3, 5, 0, 1, 4, 2][pair % STORED]))
}

fn swiglu_case(routed: Fmt, shared: Fmt, tokens: usize) -> Case {
    let mut words = Words(tokens as u64 + 21);
    let (gate, row_bytes) = words.weights(routed, STORED * EXPERT_ROWS, WIDTH);
    let (up, _) = words.weights(routed, STORED * EXPERT_ROWS, WIDTH);
    let (shared_gate, shared_bytes) = words.weights(shared, EXPERT_ROWS, WIDTH);
    let (shared_up, _) = words.weights(shared, EXPERT_ROWS, WIDTH);
    let pairs = tokens * TAKEN;
    let height = routed.nr().min(shared.nr());
    Case {
        entry: format!("q_glu2_{}_{}", routed.tag(), shared.tag()),
        what: format!("tokens {tokens}"),
        buffers: vec![
            gate,
            up,
            words.floats(tokens * WIDTH, 2.0),
            picks(pairs),
            room(pairs * EXPERT_ROWS),
            shared_gate,
            shared_up,
            room(tokens * EXPERT_ROWS),
        ],
        info: [
            WIDTH,
            EXPERT_ROWS,
            row_bytes,
            row_bytes,
            EXPERT_ROWS * row_bytes,
            EXPERT_ROWS * row_bytes,
            TAKEN,
            shared_bytes,
            shared_bytes,
            pairs,
        ]
        .map(|word| word as u64)
        .to_vec(),
        grid: (EXPERT_ROWS.div_ceil(height * NSG), 1, pairs + tokens),
        threads: TILE_THREADS,
    }
}

fn down_case(routed: Fmt, shared: Fmt, tokens: usize) -> Case {
    let mut words = Words(tokens as u64 + 31);
    let (weight, row_bytes) = words.weights(routed, STORED * WIDTH, EXPERT_ROWS);
    let (shared_weight, shared_bytes) = words.weights(shared, WIDTH, EXPERT_ROWS);
    let pairs = tokens * TAKEN;
    let height = routed.nr().min(shared.nr());
    Case {
        entry: format!("q_down_{}_{}", routed.tag(), shared.tag()),
        what: format!("tokens {tokens}"),
        buffers: vec![
            weight,
            words.floats(pairs * EXPERT_ROWS, 2.0),
            picks(pairs),
            words.floats(pairs, 1.0),
            shared_weight,
            words.floats(tokens * EXPERT_ROWS, 2.0),
            words.floats(tokens, 1.0),
            room(tokens * WIDTH),
        ],
        info: [
            EXPERT_ROWS,
            WIDTH,
            row_bytes,
            WIDTH * row_bytes,
            TAKEN,
            EXPERT_ROWS,
            shared_bytes,
        ]
        .map(|word| word as u64)
        .to_vec(),
        grid: (WIDTH.div_ceil(height * NSG), 1, tokens),
        threads: TILE_THREADS,
    }
}

/// Every format of the routed experts with every one of the shared expert.
fn format_pairs() -> Vec<(Fmt, Fmt)> {
    let formats = [Q8, Q4, Q5, Q6];
    formats
        .into_iter()
        .flat_map(|routed| formats.map(|shared| (routed, shared)))
        .collect()
}

fn expert_slices_cases() -> Vec<Case> {
    format_pairs()
        .into_iter()
        .flat_map(|(routed, shared)| {
            [1, 3].into_iter().flat_map(move |tokens| {
                [
                    swiglu_case(routed, shared, tokens),
                    down_case(routed, shared, tokens),
                ]
            })
        })
        .collect()
}

#[test]
fn expert_slices_agree() {
    check(expert_slices_cases());
}

fn embed_case() -> Case {
    let mut words = Words(5);
    let (table, row_bytes) = words.weights(Q8, 40, WIDTH);
    let tokens = [3, 0, 39, 40, -1, 17];
    Case {
        entry: "q_embed".into(),
        what: String::new(),
        buffers: vec![
            table,
            integers(tokens),
            room(tokens.len() * STREAMS * WIDTH),
        ],
        info: [WIDTH, row_bytes, STREAMS, 40]
            .map(|word| word as u64)
            .to_vec(),
        grid: (WIDTH / 256, tokens.len(), 1),
        threads: 256,
    }
}

/// A token table of half-byte codes gives the same rows, bit for bit, as its copy in bytes.
#[test]
fn a_table_of_codes_embeds_as_its_copy_in_bytes() {
    use konyok_quant::ggml_tables::KVALUES_IQ4NL;
    m3::link();
    let mut ctx = Ctx::new().unwrap();
    let bytes_case = embed_case();
    let rows = bytes_case.info[3] as usize;
    let mut words = Words(9);
    let (mut codes, mut bytes) = (Vec::new(), Vec::new());
    for _ in 0..rows * WIDTH / 32 {
        let scale = half::f16::from_f32(words.unit()).to_le_bytes();
        let pairs: [u8; 16] = std::array::from_fn(|_| (words.next() >> 20) as u8);
        codes.extend(scale.iter().chain(&pairs));
        bytes.extend(scale);
        for shift in [0, 4] {
            let level = |pair: &u8| KVALUES_IQ4NL[usize::from(pair >> shift & 0xf)] as u8;
            bytes.extend(pairs.iter().map(level));
        }
    }
    let mut code_case = embed_case();
    code_case.info[1] = (WIDTH / 32 * 18) as u64;
    let levels = KVALUES_IQ4NL.map(|level| level as u8);
    let halves = levels.as_chunks::<8>().0.iter();
    code_case
        .info
        .extend(halves.map(|&half| u64::from_le_bytes(half)));
    let mut written = |mut case: Case, table: Vec<u8>| {
        case.buffers[0] = table;
        let count = case.buffers[2].len() / 4;
        run(&mut ctx, &case)[2].read_i32(count)
    };
    assert_eq!(written(code_case, codes), written(bytes_case, bytes));
}

fn gate_case(tokens: usize) -> Case {
    let mut words = Words(tokens as u64 + 61);
    let values = tokens * STREAMS * WIDTH;
    let mut norm = || words.floats(STREAMS * WIDTH, 1.0);
    let norms = [norm(), norm(), norm()];
    let [key_norm, stream_norm, value_norm] = norms;
    Case {
        entry: "q_ple_gate".into(),
        what: format!("tokens {tokens}"),
        buffers: vec![
            words.floats(values, 2.0),
            words.floats(tokens * WIDTH, 2.0),
            words.floats(values, 3.0),
            key_norm,
            stream_norm,
            value_norm,
            room(values),
            room(values),
            room(tokens * STREAMS),
        ],
        info: vec![WIDTH as u64, STREAMS as u64, bits(1e-6)],
        grid: (STREAMS, tokens, 1),
        threads: 256,
    }
}

fn conv_case(tokens: usize, keep: bool) -> Case {
    let (taps, dilation) = (4, 3);
    let channels = STREAMS * WIDTH;
    let kept = (taps - 1) * dilation;
    let mut words = Words(tokens as u64 + 81);
    Case {
        entry: "q_ple_conv".into(),
        what: format!("tokens {tokens} keep {keep}"),
        buffers: vec![
            words.floats(tokens * channels, 2.0),
            words.floats(tokens * channels, 2.0),
            words.floats(kept * channels, 2.0),
            words.floats(channels * taps, 1.0),
            words.floats(tokens * channels, 3.0),
            room(tokens * kept * channels),
        ],
        info: [channels, tokens, taps, dilation, usize::from(keep)]
            .map(|word| word as u64)
            .to_vec(),
        grid: (channels / 256, 1, 1),
        threads: 256,
    }
}

fn stored_mix_case(tokens: usize) -> Case {
    let mut words = Words(tokens as u64 + 101);
    let values = tokens * STREAMS * WIDTH;
    Case {
        entry: "q_hc_mixed".into(),
        what: format!("tokens {tokens}"),
        buffers: vec![
            words.floats(values, 2.0),
            words.floats(values, 4.0),
            room(tokens * WIDTH),
        ],
        info: vec![WIDTH as u64, STREAMS as u64],
        grid: (WIDTH / 256, tokens, 1),
        threads: 256,
    }
}

fn draft_case(tokens: usize) -> Case {
    let mut words = Words(tokens as u64 + 111);
    let values = tokens * STREAMS * WIDTH;
    Case {
        entry: "q_mtp_stage".into(),
        what: format!("tokens {tokens}"),
        buffers: vec![
            words.floats(tokens * WIDTH, 2.0),
            words.floats(values, 3.0),
            words.floats(WIDTH, 1.0),
            words.floats(STREAMS * WIDTH, 1.0),
            room(2 * values),
        ],
        info: vec![WIDTH as u64, STREAMS as u64, bits(1e-6)],
        grid: (STREAMS, tokens, 1),
        threads: 256,
    }
}

/// One row of `columns` logits of `levels` values through top-k `top`, top-p, min-p and temperature.
fn sample_case(columns: usize, levels: u64, top: u64, chain: [f32; 3], checks: bool) -> Case {
    let mut words = Words(columns as u64 + levels + top);
    let logits = (0..columns)
        .map(|_| (words.next() % levels) as f32 * (12.0 / levels as f32) - 6.0)
        .flat_map(f32::to_le_bytes)
        .collect();
    let uniforms = [words.unit().abs(), words.unit().abs()];
    let info = [columns as u64, top].into_iter().chain(chain.map(bits));
    Case {
        entry: "q_sample".into(),
        what: format!("{columns} of {levels} levels, top {top} {chain:?} checks {checks}"),
        buffers: vec![
            logits,
            room(1),
            uniforms.into_iter().flat_map(f32::to_le_bytes).collect(),
            integers([(words.next() % columns as u64) as i32]),
            room(1),
        ],
        info: info.chain([u64::from(checks)]).collect(),
        grid: (1, 1, 1),
        threads: 1024,
    }
}

fn samples_cases() -> Vec<Case> {
    let chains = [
        (40, [0.95, 0.05, 0.7]),
        (1024, [0.9, 0.0, 1.5]),
        (7, [1.0, 0.2, 0.3]),
        (1, [0.5, 0.1, 1.0]),
    ];
    let rows = [(300, 5), (5000, 1 << 20), (151_936, 1 << 20)];
    rows.into_iter()
        .flat_map(|row| chains.map(|chain| (row, chain)))
        .flat_map(|((columns, levels), (top, chain))| {
            [false, true].map(|checks| sample_case(columns, levels, top, chain, checks))
        })
        .collect()
}

#[test]
fn samples_agree() {
    check(samples_cases());
}

fn token_rows_cases() -> Vec<Case> {
    let convolutions = [(1, false), (4, false), (4, true), (20, false)];
    let cases = [embed_case()]
        .into_iter()
        .chain([1, 5, 32].map(gate_case))
        .chain(convolutions.map(|(tokens, keep)| conv_case(tokens, keep)))
        .chain([1, 16].map(stored_mix_case))
        .chain([1, 16, 64].map(draft_case));
    cases.into_iter().collect()
}

#[test]
fn token_rows_agree() {
    check(token_rows_cases());
}
