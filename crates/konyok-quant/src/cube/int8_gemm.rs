// SPDX-License-Identifier: Apache-2.0

//! Prefill GEMM of 2-bit affine weights (Q2_0 / Q2_0g64 / PQ2_0, any group that is a multiple of
//! 16) on int8 cooperative matrices: ONE `#[cube]` source for every client that lists an
//! `i8 × i8 → i32` `cmma` shape (Metal 4 tensor ops, `vendor/cubecl-cpp/METAL4.md`; Vulkan
//! `KHR_cooperative_matrix` where the driver exposes signed 8-bit operands).
//!
//! * [`quantize_tokens`]: the activations as int8 codes per token, `code = rint(x · 127 / peak)`,
//!   `peak = max |x|` over the token's row, `scale = peak · (1 / 127)`. One pass per input, shared by
//!   every weight of that input.
//! * [`gemm_int8`]: a cube owns `R` weight rows × `T` tokens. Per `ks`-value K stage it writes the
//!   rows' weights into shared memory as int8 `(code − 1) · factor`,
//!   `factor = rint(d · 127 / max_row |d|)`, and every plane multiplies its fragments with the
//!   activation codes read from device memory, accumulating exact i32 sums over the whole K. Each
//!   sum is rescaled once: `sum · (max_row |d| / 127) · scale`.
//!
//! Numerics: the arithmetic of the hand-written int8 GEMM of [`super::tensor_ops`]
//! (`TopsMode::Int8`, the Metal default), so the same class: both sides rounded to 8 bits, the
//! sums exact. The row inverse `127 / max` passes through shared memory: `d · (127 / max)` and
//! `(d · 127) / max` round a tie (110.5 in a real 27B row) to different factors, and a compiler
//! may otherwise pick either.
//!
//! One difference: a product `(code − 1) · factor` with code 3 reaches 2 · 127 and does not fit in
//! int8. A row that holds a code 3 is therefore folded with 63 in place of 127 (the cube sees the
//! code while it stages the weights and runs its tile a second time); rows without one, i.e.
//! ternary weights, keep 127 and never pay for the second run. A row's result does not depend on
//! the launch shape.
//!
//! `K ≤ 131072` keeps the i32 sums from overflowing.

#![allow(clippy::manual_is_multiple_of)]

use super::kernels::{F4, f16_at_sel, word_at_even};
use super::u32_of;
use super::universal::{GemmShape, hw_f16};
use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::cmma::MatrixIdent;
use cubecl::prelude::*;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Result};

/// Four int8 values of consecutive columns.
pub type Codes = Vector<i8, Const<4>>;

/// Largest K whose sums of `127 · 127` products fit in an i32.
pub const MAX_COLS: usize = 131_072;

/// Value of one weight or activation step per unit of its peak. Multiplied, not divided by 127:
/// fast-math compilers make that change on their own, others do not, and the last bit differs.
const STEP: f32 = 1.0 / 127.0;

/// [`STEP`] of a weight row that holds a code 3.
const WIDE_STEP: f32 = 1.0 / 63.0;

/// See the module docs. One cube per token: `codes[token · cols / 4 ..]`, `scales[token]`.
///
/// The caller gives `cols % 4 == 0`, `max_planes ≥ units / PLANE_DIM`.
#[cube(launch)]
fn quantize_tokens(
    x: &Tensor<F4>,
    codes: &mut Tensor<Codes>,
    scales: &mut Tensor<f32>,
    cols: u32,
    #[comptime] units: usize,
    #[comptime] max_planes: usize,
) {
    let token = CUBE_POS_X as usize;
    let quads = cols as usize / 4;
    let base = token * quads;
    let unit = UNIT_POS as usize;
    let mut peak = 0.0f32;
    let mut quad = unit;
    while quad < quads {
        let values = Vector::abs(x[base + quad]);
        #[unroll]
        for lane in 0..4usize {
            peak = max(peak, values.extract(lane));
        }
        quad += units;
    }
    let peak = plane_max(peak);
    let mut peaks = Shared::<[f32]>::new_slice(max_planes);
    let planes = units / PLANE_DIM as usize;
    if UNIT_POS_PLANE == 0 {
        peaks[unit / PLANE_DIM as usize] = peak;
    }
    sync_cube();
    let mut peak = peaks[0];
    for plane in 1..planes {
        peak = max(peak, peaks[plane]);
    }
    let mut inverse = 0.0f32;
    if peak > 0.0f32 {
        inverse = 127.0f32 / peak;
    }
    if unit == 0 {
        scales[token] = peak * STEP;
    }
    let mut quad = unit;
    while quad < quads {
        let scaled = Vector::round(x[base + quad] * F4::new(inverse));
        codes[base + quad] = Codes::cast_from(clamp(
            scaled,
            F4::new(-127.0f32),
            F4::new(127.0f32),
        ));
        quad += units;
    }
}

/// The four codes of the low byte of `bits` as int8 `(code − 1) · factor`.
#[cube]
fn fold_codes(bits: u32, factor: i32) -> Codes {
    let spread =
        (bits & 0x3) | ((bits & 0xC) << 6) | ((bits & 0x30) << 12) | ((bits & 0xC0) << 18);
    let less_one = ((spread | 0x8080_8080u32) - 0x0101_0101u32) ^ 0x8080_8080u32;
    Codes::reinterpret(less_one) * Codes::new(i8::cast_from(factor))
}

/// Where a cube of [`gemm_int8`] sits in the weight and the input, and their sizes.
#[derive(CubeType, Clone, Copy)]
struct Place {
    first_token: usize,
    first_row: usize,
    tokens: usize,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    group: usize,
}

/// Per tile row: the peak `max |d|`, its inverse `127 / peak` (0 for a zero row).
#[cube]
fn scale_rows(
    words: &Tensor<i32>,
    peaks: &mut Shared<[f32]>,
    inverses: &mut Shared<[f32]>,
    place: &Place,
    #[comptime] tile: Tile,
) {
    let block_bytes = 2 + place.group / 4;
    #[unroll]
    for turn in 0..comptime![tile.rows.div_ceil(tile.units)] {
        let local = UNIT_POS as usize + tile.units * turn;
        let row = place.first_row + local;
        if local < tile.rows {
            let mut peak = 0.0f32;
            if row < place.rows {
                for block in 0..place.cols / place.group {
                    let at = row * place.row_bytes + block * block_bytes;
                    peak = max(peak, f32::abs(f16_at_sel(words, at, tile.native)));
                }
            }
            peaks[local] = peak;
            let mut inverse = 0.0f32;
            if peak > 0.0f32 {
                inverse = 127.0f32 / peak;
            }
            inverses[local] = inverse;
        }
    }
}

/// Stages K stage `step` of the tile's rows as int8; `seen` collects the code 3 marks.
#[cube]
fn stage_weights(
    words: &Tensor<i32>,
    inverses: &Shared<[f32]>,
    seen: &mut Array<u32>,
    staged: &mut Shared<[Codes]>,
    step: usize,
    place: &Place,
    #[comptime] tile: Tile,
) {
    let per_row = comptime![tile.stage / 16];
    let block_bytes = 2 + place.group / 4;
    #[unroll]
    for slot in 0..comptime![tile.held()] {
        let item = UNIT_POS as usize + tile.units * slot;
        let local = item / per_row;
        let within = 16 * (item % per_row);
        let column = step * tile.stage + within;
        let row = place.first_row + local;
        let mut bits = 0x5555_5555u32;
        let mut factor = 0i32;
        if row < place.rows {
            let base = row * place.row_bytes + (column / place.group) * block_bytes;
            let scale = f16_at_sel(words, base, tile.native);
            bits = word_at_even(words, base + 2 + 4 * ((column % place.group) / 16));
            factor = i32::cast_from(f32::round(scale * inverses[local]));
        }
        seen[slot] |= bits & (bits >> 1) & 0x5555_5555u32;
        let at = (local * tile.stage + within) / 4;
        #[unroll]
        for quad in 0..4usize {
            staged[at + quad] = fold_codes((bits >> comptime![8 * quad as u32]) & 0xFF, factor);
        }
    }
}

/// Adds K stage `step` of virtual plane `block` to its accumulators, those of `turn`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn multiply(
    codes: &Tensor<Codes>,
    staged: &Shared<[Codes]>,
    accumulators: &Sequence<cmma::Matrix<i32>>,
    block: usize,
    step: usize,
    place: &Place,
    #[comptime] turn: usize,
    #[comptime] tile: Tile,
) {
    let (frag_tokens, frag_rows, depth) = tile.fragment;
    let (token_blocks, row_blocks) = tile.blocks;
    let token_block = (block / tile.grid.1) * token_blocks;
    let row_block = (block % tile.grid.1) * row_blocks;
    #[unroll]
    for slice in 0..comptime![tile.stage / depth] {
        let mut right = Sequence::<cmma::Matrix<Codes>>::new();
        #[unroll]
        for row_index in 0..row_blocks {
            let at = ((row_block + row_index) * frag_rows * tile.stage + slice * depth) / 4;
            let len = staged.len();
            right.push(cmma::Matrix::<Codes>::from_slice(
                MatrixIdent::B,
                frag_tokens,
                frag_rows,
                depth,
                cmma::MatrixLayout::ColMajor,
                staged.slice(at, len),
                tile.stage as u32,
            ));
        }
        #[unroll]
        for token_index in 0..token_blocks {
            let token = place.first_token + (token_block + token_index) * frag_tokens;
            let at = (token * place.cols + step * tile.stage + slice * depth) / 4;
            let len = codes.len();
            let left = cmma::Matrix::<Codes>::from_slice(
                MatrixIdent::A,
                frag_tokens,
                frag_rows,
                depth,
                cmma::MatrixLayout::RowMajor,
                codes.slice(at, len),
                place.cols as u32,
            );
            #[unroll]
            for row_index in 0..row_blocks {
                let slot = comptime![(turn * token_blocks + token_index) * row_blocks + row_index];
                cmma::execute::<Codes, Codes, i32, i32, cmma::Plane>(
                    &left,
                    right.index(row_index),
                    accumulators.index(slot),
                    accumulators.index(slot),
                );
            }
        }
    }
}

/// Marks the tile's rows that hold a code 3 in `wide` (at the row's first slot), sets their inverse
/// to `63 / peak` and returns non-zero if there is one.
#[cube]
fn mark_wide(
    seen: &mut Array<u32>,
    wide: &mut Shared<[u32]>,
    peaks: &Shared<[f32]>,
    inverses: &mut Shared<[f32]>,
    #[comptime] tile: Tile,
) -> u32 {
    let per_row = comptime![tile.stage / 16];
    let unit = UNIT_POS as usize;
    #[unroll]
    for slot in 0..comptime![tile.held()] {
        wide[unit + tile.units * slot] = seen[slot];
    }
    sync_cube();
    #[unroll]
    for turn in 0..comptime![tile.rows.div_ceil(tile.units)] {
        let local = unit + tile.units * turn;
        if local < tile.rows {
            let mut any = 0u32;
            #[unroll]
            for item in 0..per_row {
                any |= wide[local * per_row + item];
            }
            seen[turn] = any;
        }
    }
    sync_cube();
    #[unroll]
    for turn in 0..comptime![tile.rows.div_ceil(tile.units)] {
        let local = unit + tile.units * turn;
        if local < tile.rows {
            wide[local * per_row] = seen[turn];
            if seen[turn] != 0 && peaks[local] > 0.0f32 {
                inverses[local] = 63.0f32 / peaks[local];
            }
        }
    }
    sync_cube();
    let mut found = 0u32;
    for local in 0..tile.rows {
        found |= wide[local * per_row];
    }
    found
}

/// Writes one stored fragment, `sums` at `base`, whose first token and tile row are `corner`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn write_fragment(
    sums: &Shared<[i32]>,
    peaks: &Shared<[f32]>,
    wide: &Shared<[u32]>,
    scales: &Tensor<f32>,
    out: &mut Tensor<f32>,
    base: usize,
    corner: (usize, usize),
    place: &Place,
    #[comptime] tile: Tile,
) {
    let (frag_tokens, frag_rows, _) = tile.fragment;
    let area = comptime![frag_tokens * frag_rows];
    let width = PLANE_DIM as usize;
    let mut item = UNIT_POS as usize % width;
    while item < area {
        let token = corner.0 + item / frag_rows;
        let local = corner.1 + item % frag_rows;
        let row = place.first_row + local;
        if token < place.tokens && row < place.rows {
            let mut scale = peaks[local] * STEP;
            if wide[local * comptime![tile.stage / 16]] != 0 {
                scale = peaks[local] * WIDE_STEP;
            }
            out[token * place.rows + row] =
                f32::cast_from(sums[base + item]) * scale * scales[token];
        }
        item += width;
    }
}

/// See the module docs. `out[token · rows + row] = Σ_k w[row, k] · x̂[token, k]`.
///
/// A cube computes `tile.tokens` tokens × `tile.rows` rows; virtual plane `block` of the
/// `tile.grid` owns the `tile.blocks` fragments at token block `block / grid.1`, row block
/// `block % grid.1`. A real plane takes `block = plane + planes · turn`, `turn < tile.turns`.
///
/// The caller gives a [`Tile::of`] these `cols`, `group % 16 == 0`, `codes` holds
/// `tile.tokens · ⌈tokens / tile.tokens⌉` rows of `cols` values (those past `tokens` are read and
/// their products dropped).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn gemm_int8(
    words: &Tensor<i32>,
    codes: &Tensor<Codes>,
    scales: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    cols: u32,
    tokens: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] tile: Tile,
) {
    let (frag_tokens, frag_rows, depth) = tile.fragment;
    let (token_blocks, row_blocks) = tile.blocks;
    let virtual_planes = comptime![tile.grid.0 * tile.grid.1];
    let area = comptime![frag_tokens * frag_rows];
    let unit = UNIT_POS as usize;
    let plane = unit / PLANE_DIM as usize;
    let planes = tile.units / PLANE_DIM as usize;
    let place = Place {
        first_token: CUBE_POS_X as usize * tile.tokens,
        first_row: CUBE_POS_Y as usize * tile.rows,
        tokens: tokens as usize,
        rows: rows as usize,
        cols: cols as usize,
        row_bytes: row_bytes as usize,
        group: group as usize,
    };

    let mut staged = Shared::<[Codes]>::new_slice(comptime![tile.rows * tile.stage / 4]);
    let mut sums = Shared::<[i32]>::new_slice(comptime![virtual_planes * area]);
    let mut peaks = Shared::<[f32]>::new_slice(tile.rows);
    let mut inverses = Shared::<[f32]>::new_slice(tile.rows);
    let mut wide = Shared::<[u32]>::new_slice(comptime![tile.rows * tile.stage / 16]);
    let mut seen = Array::<u32>::new(comptime![tile.held()]);
    scale_rows(words, &mut peaks, &mut inverses, &place, tile);
    #[unroll]
    for slot in 0..comptime![tile.held()] {
        seen[slot] = 0u32;
        wide[unit + tile.units * slot] = 0u32;
    }
    sync_cube();

    let mut again = 0u32;
    for pass in 0..2u32 {
        if pass == 0 || again != 0 {
            let mut accumulators = Sequence::<cmma::Matrix<i32>>::new();
            #[unroll]
            for _slot in 0..comptime![tile.turns * token_blocks * row_blocks] {
                accumulators.push(cmma::Matrix::<i32>::from_value(
                    MatrixIdent::Accumulator,
                    frag_tokens,
                    frag_rows,
                    depth,
                    cmma::MatrixLayout::Undefined,
                    0i32,
                ));
            }
            for step in 0..place.cols / tile.stage {
                stage_weights(words, &inverses, &mut seen, &mut staged, step, &place, tile);
                sync_cube();
                #[unroll]
                for turn in 0..tile.turns {
                    let block = plane + planes * turn;
                    if block < virtual_planes {
                        multiply(codes, &staged, &accumulators, block, step, &place, turn, tile);
                    }
                }
                sync_cube();
            }
            if pass == 0 {
                again = mark_wide(&mut seen, &mut wide, &peaks, &mut inverses, tile);
            }
            if pass == 1 || again == 0 {
                #[unroll]
                for slot in 0..comptime![tile.turns * token_blocks * row_blocks] {
                    let block = plane + planes * comptime![slot / (token_blocks * row_blocks)];
                    if block < virtual_planes {
                        let base = block * area;
                        sync_plane();
                        cmma::store(
                            sums.slice_mut(base, base + area),
                            accumulators.index(slot),
                            frag_rows as u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                        sync_plane();
                        let token_block = (block / tile.grid.1) * token_blocks
                            + comptime![slot / row_blocks % token_blocks];
                        let row_block =
                            (block % tile.grid.1) * row_blocks + comptime![slot % row_blocks];
                        let corner = (
                            place.first_token + token_block * frag_tokens,
                            row_block * frag_rows,
                        );
                        write_fragment(
                            &sums, &peaks, &wide, scales, out, base, corner, &place, tile,
                        );
                    }
                }
            }
        }
    }
}

/// The launch parameters of [`gemm_int8`] for a tile on a client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Tile {
    fragment: (usize, usize, usize),
    blocks: (usize, usize),
    grid: (usize, usize),
    tokens: usize,
    rows: usize,
    stage: usize,
    units: usize,
    turns: usize,
    native: bool,
}

impl Tile {
    /// `shape` on `client` for `cols` values per row: its K stage halved until it divides `cols`.
    /// `None` where the tile or its fragment does not fit the device.
    fn of(client: &cubecl::client::Client, shape: GemmShape, cols: usize) -> Option<Tile> {
        let fragment = shape.frag.or_else(|| fragment(client))?;
        let (frag_tokens, frag_rows, depth) = fragment;
        let hardware = &client.properties().hardware;
        let narrow = hardware.plane_size_min.max(1) as usize;
        let units = shape.pt * shape.pr * narrow;
        let mut stage = shape.ks;
        while stage > depth && !cols.is_multiple_of(stage) {
            stage /= 2;
        }
        let tile = Tile {
            fragment,
            blocks: (
                shape.t / (frag_tokens * shape.pt).max(1),
                shape.r / (frag_rows * shape.pr).max(1),
            ),
            grid: (shape.pt, shape.pr),
            tokens: shape.t,
            rows: shape.r,
            stage,
            units,
            turns: (hardware.plane_size_max as usize / narrow).max(1),
            native: hw_f16(client),
        };
        let max_units = hardware.max_units_per_cube.min(hardware.max_cube_dim.0) as usize;
        let fits = shapes(client).contains(&fragment)
            && tile.blocks.0 * frag_tokens * shape.pt == shape.t
            && tile.blocks.1 * frag_rows * shape.pr == shape.r
            && shape.t * shape.r > 0
            && stage.is_multiple_of(depth.max(16))
            && cols.is_multiple_of(stage)
            && units <= max_units
            && (shape.r * stage / 16).is_multiple_of(units)
            && tile.shared_bytes() <= hardware.max_shared_memory_size;
        fits.then_some(tile)
    }

    /// 16-value weight words a unit stages per K stage.
    fn held(self) -> usize {
        self.rows * self.stage / 16 / self.units
    }

    /// Shared memory of the staged weights, the i32 sums, the row peaks with their inverses and the code 3 marks.
    fn shared_bytes(self) -> usize {
        let area = self.fragment.0 * self.fragment.1;
        self.rows * self.stage
            + 4 * (self.grid.0 * self.grid.1 * area + 2 * self.rows + self.rows * self.stage / 16)
    }
}

/// The default tile where `cmma` runs on Metal 4 tensor ops: that of the hand-written int8 GEMM
/// (64 rows × 128 tokens, 4 planes) with half its K stage: stages of 64 values took 0.72 / 0.65 /
/// 0.72 of the time of 128 on the 27B shapes 17408×5120, 5120×17408, 10240×5120 (M5 Ultra).
const TENSOR_OP_TILE: GemmShape = GemmShape {
    t: 128,
    r: 64,
    pt: 2,
    pr: 2,
    ks: 64,
    frag: Some((32, 32, 32)),
};

/// The default tile elsewhere, on the client's own fragment.
const PORTABLE_TILE: GemmShape = GemmShape {
    t: 64,
    r: 64,
    pt: 2,
    pr: 2,
    ks: 64,
    frag: None,
};

/// Every `i8 × i8 → i32` cooperative-matrix shape (m, n, k) of `client` the GEMM can tile.
pub fn shapes(client: &cubecl::client::Client) -> Vec<(usize, usize, usize)> {
    use cubecl::ir::{ElemType, IntKind};
    let operand = ElemType::Int(IntKind::I8);
    client
        .features()
        .matmul
        .cmma
        .iter()
        .filter(|offer| {
            (offer.a_type, offer.b_type, offer.cd_type)
                == (operand, operand, ElemType::Int(IntKind::I32))
        })
        .map(|offer| (offer.m as usize, offer.n as usize, offer.k as usize))
        .filter(|&(m, n, k)| m <= 64 && n <= 64 && [16, 32, 64].contains(&k))
        .collect()
}

/// The fragment a tile without its own takes: the largest square one.
fn fragment(client: &cubecl::client::Client) -> Option<(usize, usize, usize)> {
    let offers = shapes(client);
    [32usize, 16]
        .into_iter()
        .map(|side| (side, side, side))
        .find(|side| offers.contains(side))
}

/// Whether the universal GEMM hands its launch to [`gemm`] on `client`: the device has the int8
/// fragments and `KONYOK_GEMM_Q8` does not say otherwise. Unset: on where the native GEMM already
/// defaults to int8 activations (Metal 4 tensor ops, unless `KONYOK_QGEMM_TOPS` or the numerics
/// ask for more precision), off elsewhere.
pub fn on(client: &cubecl::client::Client) -> bool {
    use super::tensor_ops::{TopsSelect, has_tensor_ops, selected};
    let wanted = crate::knobs::plain::get().gemm_q8.unwrap_or_else(|| {
        !cfg!(test)
            && has_tensor_ops(client)
            && matches!(selected(), TopsSelect::Int8 | TopsSelect::Off)
            && !konyok_kernel::tune::exact()
    });
    wanted && !shapes(client).is_empty()
}

/// Does [`gemm`] take a weight of `group`-value groups and `cols` columns on `client`?
pub fn applies(client: &cubecl::client::Client, group: u32, cols: usize) -> bool {
    let planes = client.properties();
    planes.features.plane.contains(cubecl::features::Plane::Ops)
        && group.is_multiple_of(16)
        && group > 0
        && cols.is_multiple_of(group as usize)
        && (1..=MAX_COLS).contains(&cols)
        && tile(client, cols).is_some()
}

/// The tile of a launch: the forced one ([`with_tile`]) where it fits, else the client's default.
fn tile(client: &cubecl::client::Client, cols: usize) -> Option<Tile> {
    let default = if super::tensor_ops::has_tensor_ops(client) {
        TENSOR_OP_TILE
    } else {
        PORTABLE_TILE
    };
    Tile::of(client, FORCED.get().unwrap_or(default), cols)
}

thread_local! {
    static FORCED: std::cell::Cell<Option<GemmShape>> = const { std::cell::Cell::new(None) };
}

/// Runs `body` with this thread's tile fixed (tests, benches).
pub fn with_tile<R>(shape: Option<GemmShape>, body: impl FnOnce() -> R) -> R {
    let old = FORCED.replace(shape);
    let result = body();
    FORCED.set(old);
    result
}

/// The int8 activations of one input ([`quantize`]).
#[derive(Debug, Clone)]
pub struct TokenCodes {
    codes: CubeTensor,
    scales: CubeTensor,
    tokens: usize,
    cols: usize,
}

/// Quantises the contiguous f32 `x` (`[tokens, cols]`, `cols` a multiple of 4) for [`gemm`].
pub fn quantize(x: &CubeTensor, tokens: usize, cols: usize) -> Result<TokenCodes> {
    let client = x.client.clone();
    if tokens == 0
        || tokens > 65_535
        || cols == 0
        || !cols.is_multiple_of(4)
        || i32::try_from(tokens.next_multiple_of(256) * cols).is_err()
    {
        return Err(Error::InvalidInput(format!(
            "int8 GEMM input {tokens} x {cols}"
        )));
    }
    let hardware = &client.properties().hardware;
    let units = hardware
        .max_units_per_cube
        .min(hardware.max_cube_dim.0)
        .min(256) as usize;
    let max_planes = units.div_ceil(hardware.plane_size_min.max(1) as usize);
    let rows = tile(&client, cols).map_or(tokens, |tile| tokens.next_multiple_of(tile.tokens));
    let output = |shape: Vec<usize>, dtype| {
        kernel_output(client.clone(), x.device.clone(), shape.into(), dtype)
    };
    let codes = output(vec![rows, cols], DType::I8);
    let scales = output(vec![tokens], DType::F32);
    quantize_tokens::launch(
        &client,
        CubeCount::Static(u32_of(tokens, "tokens")?, 1, 1),
        CubeDim::new_1d(u32_of(units, "units")?),
        x.clone().into_tensor_arg(),
        codes.clone().into_tensor_arg(),
        scales.clone().into_tensor_arg(),
        u32_of(cols, "columns")?,
        units,
        max_planes,
    );
    Ok(TokenCodes {
        codes,
        scales,
        tokens,
        cols,
    })
}

/// [`gemm_int8`] of the weight words `words` (`rows` rows of `row_bytes` bytes, `group` values per
/// scale) against `input`: the `[tokens, rows]` f32 output.
pub fn gemm(
    words: &CubeTensor,
    input: &TokenCodes,
    rows: usize,
    row_bytes: usize,
    group: u32,
) -> Result<CubeTensor> {
    let client = input.codes.client.clone();
    let (tokens, cols) = (input.tokens, input.cols);
    let padded = input.codes.meta.shape()[0];
    let tile = tile(&client, cols)
        .filter(|tile| applies(&client, group, cols) && padded.is_multiple_of(tile.tokens))
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "int8 GEMM: {rows} x {cols} x {tokens}, group {group}"
            ))
        })?;
    let (token_tiles, row_tiles) = (tokens.div_ceil(tile.tokens), rows.div_ceil(tile.rows));
    if rows == 0 || token_tiles > 65_535 || row_tiles > 65_535 {
        return Err(Error::InvalidInput(format!(
            "int8 GEMM grid: {rows} rows x {tokens} tokens"
        )));
    }
    let out = kernel_output(
        client.clone(),
        input.codes.device.clone(),
        [tokens, rows].into(),
        DType::F32,
    );
    gemm_int8::launch(
        &client,
        CubeCount::Static(
            u32_of(token_tiles, "token tiles")?,
            u32_of(row_tiles, "row tiles")?,
            1,
        ),
        CubeDim::new_1d(u32_of(tile.units, "units")?),
        words.clone().into_tensor_arg(),
        input.codes.clone().into_tensor_arg(),
        input.scales.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
        u32_of(rows, "rows")?,
        u32_of(cols, "columns")?,
        u32_of(tokens, "tokens")?,
        u32_of(row_bytes, "row bytes")?,
        group,
        tile,
    );
    Ok(out)
}
