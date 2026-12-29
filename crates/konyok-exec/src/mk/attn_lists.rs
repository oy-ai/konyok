// SPDX-License-Identifier: Apache-2.0

//! Attention of many rows of one sequence to the key pools selected for them, as `#[cube]` kernels.
//! The keys are not masked but listed: a tile of consecutive tokens reads the union of its tokens'
//! pools ([`list_pools`]) and nothing else, so its cost follows the selection, not the depth.
//!
//! The query heads that share a K/V head share its selection too. A tile therefore holds all of
//! them for a few tokens instead of one head for many, which keeps the union short.
//! [`attend_lists`] multiplies on the matrix units or on `simdgroup_matrix`, by its [`Tile`].

use super::attn_rows::{self, HEAD_DIM, entries, float_word, index_word, sigmoid};
use super::q::{Cx, Hp, QEnc};
use super::q_attn::AttnK;
use super::q_attn_run::SPLIT_KEYS;
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::plan::cx::PlanLoad;
use half::f16;
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::cmma::{MatrixIdent, MatrixLayout};
use konyok_backend::cubecl::prelude::*;
use konyok_core::{Plugin, Result};
use konyok_quant::cube::kq_cube::unset_factor;

type HalfQuad = Vector<f16, Const<4>>;
type Sum = cmma::Matrix<f32>;
type Factor = cmma::Matrix<f16>;

/// Units of a plane.
const LANES: usize = 32;
/// Units of a cube of [`list_pools`].
pub(crate) const LIST_THREADS: u32 = 256;
const LIST_PLANES: usize = LIST_THREADS as usize / LANES;
/// Four-value vectors per head.
const HEAD_QUADS: usize = HEAD_DIM / 4;
/// Keys a cube takes per step.
const KEYS: usize = 32;
/// Fragments along the rows of a tile.
const BLOCKS: usize = 4;
/// How far a score may lie above a row's reference before the row is scaled down. `exp(8)` is well
/// inside half precision, and a row whose peak creeps up is not rescaled at every step.
const HEADROOM: f32 = 8.0;
/// The reference of a row that has seen no key.
const LEAST: f32 = -3.0e38;

/// How a cube cuts its products: fragments of `height` rows x `side` columns over `side` values,
/// and the planes that share a block of rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Tile {
    height: usize,
    side: usize,
    across: usize,
    pub(crate) entry: &'static str,
}

/// 8 x 8 x 8: `simdgroup_matrix`.
const PLAIN: Tile = Tile {
    height: 8,
    side: 8,
    across: 2,
    entry: "attn_lists_plain",
};

/// 16 x 32 x 32: the matrix units.
const UNITS: Tile = Tile {
    height: 16,
    side: 32,
    across: 1,
    entry: "attn_lists_units",
};

/// Known positions past which the lists pay on the matrix units. Measured on an M5 Ultra with 2,048
/// selected keys, in calls of 4,096 rows, two rounds: the whole-key kernel took 650 ms against 778
/// for the first call, 885 against 847 and 882 against 928 for the sixth, 1,959 against 1,832 and
/// 1,945 against 1,872 for the seventh and eighth together. Without matrix units the lists were at
/// most 1.3 % slower in the first call and faster in the others.
const UNITS_PAST: usize = 24_576;
const LIST_ENTRY: &str = "attn_list_pools";
/// The attention of one decode row to its own list, launched by [`emit_split`].
const SPLIT_ENTRY: &str = "attn_split_lists";

impl Tile {
    /// The tile for a GPU with matrix units (`tops`) or without.
    pub(crate) const fn on(tops: bool) -> Tile {
        if tops { UNITS } else { PLAIN }
    }

    const fn rows(self) -> usize {
        BLOCKS * self.height
    }

    const fn planes(self) -> usize {
        BLOCKS * self.across
    }

    pub(crate) const fn threads(self) -> usize {
        self.planes() * LANES
    }

    /// Fragments of a plane along the keys of a step, and along the values of a head.
    const fn key_fragments(self) -> usize {
        KEYS / self.side / self.across
    }

    const fn value_fragments(self) -> usize {
        HEAD_DIM / self.side / self.across
    }

    /// Tokens of a tile whose K/V head serves `sharing` query heads (`None`: they do not fill it).
    pub(crate) fn tokens(self, sharing: usize) -> Option<usize> {
        (sharing > 0 && self.rows().is_multiple_of(sharing)).then(|| self.rows() / sharing)
    }
}

/// Words of a list for `tokens` tokens of a sequence: its length, then the pools: at most
/// `selected` per token, and those from the first token's open pool to the last token's.
pub(crate) fn list_words(tokens: usize, selected: usize, pool: usize) -> usize {
    1 + tokens * selected + tokens / pool.max(1) + 2
}

/// Whether one of the `tokens` rows from `first` attends to keys of `pool`: a complete pool by its
/// `keep`, the open one from its first key on.
#[cube]
fn is_listed(
    keep: &[u8],
    first: usize,
    tokens: usize,
    pool: usize,
    position: usize,
    size: usize,
    pools: usize,
) -> bool {
    let mut listed = false;
    for row in first..first + tokens {
        let known = position + row + 1;
        if pool < known / size {
            listed = listed || keep[row * pools + pool] != 0u8;
        } else {
            listed = listed || pool * size < known;
        }
    }
    listed
}

/// The pools each group of tokens attends to, ascending: a cube per group. Words: rows, tokens per
/// group, first position, keys per pool, pools per row of `keep`, words per list.
#[cube(launch_unchecked)]
fn list_pools(keep: &[u8], lists: &mut [u32], info: &[u64]) {
    let mut totals = Shared::<[u32]>::new_slice(LIST_PLANES);
    let rows = index_word(info, 0);
    let group = index_word(info, 1);
    let position = index_word(info, 2);
    let size = index_word(info, 3);
    let pools = index_word(info, 4);
    let first = CUBE_POS_X as usize * group;
    let tokens = min(group, rows - first);
    let list = CUBE_POS_X as usize * index_word(info, 5);
    let reach = (position + first + tokens - 1) / size + 1;
    let share = (reach - 1) / LIST_THREADS as usize + 1;
    let start = min(UNIT_POS as usize * share, reach);
    let end = min(start + share, reach);
    let mut found = 0u32;
    for pool in start..end {
        if is_listed(keep, first, tokens, pool, position, size, pools) {
            found += 1u32;
        }
    }
    let before = plane_exclusive_sum(found);
    let total = plane_sum(found);
    if UNIT_POS_PLANE == 0 {
        totals[PLANE_POS as usize] = total;
    }
    sync_cube();
    let mut place = before;
    let mut length = 0u32;
    for plane in 0..LIST_PLANES {
        if plane < PLANE_POS as usize {
            place += totals[plane];
        }
        length += totals[plane];
    }
    if UNIT_POS == 0 {
        lists[list] = length;
    }
    for pool in start..end {
        if is_listed(keep, first, tokens, pool, position, size, pools) {
            lists[list + 1 + place as usize] = pool as u32;
            place += 1u32;
        }
    }
}

/// What a cube of [`attend_lists`] works on.
#[derive(CubeType, Clone, Copy)]
struct Place {
    /// Tokens of the launch, and the cube's first one.
    count: usize,
    first_token: usize,
    position: usize,
    heads: usize,
    kv_heads: usize,
    kv_head: usize,
    /// Query heads per K/V head.
    sharing: usize,
    /// Keys per pool.
    pool: usize,
    /// Where the list's pools start, and the keys they hold.
    list: usize,
    slots: usize,
}

#[cube]
fn token_of(place: &Place, row: usize) -> usize {
    place.first_token + row / place.sharing
}

#[cube]
fn head_of(place: &Place, row: usize) -> usize {
    place.kv_head * place.sharing + row % place.sharing
}

/// The position of key `slot` of the list.
#[cube]
fn key_of(lists: &[u32], place: &Place, slot: usize) -> usize {
    lists[place.list + slot / place.pool] as usize * place.pool + slot % place.pool
}

/// The cached rows of the [`KEYS`] listed keys from `first_slot` into `staged`, zeros for those past
/// the list or past the launch's last token.
#[cube]
fn stage_keys(
    cache: &[HalfQuad],
    lists: &[u32],
    staged: &mut Shared<[f16]>,
    place: &Place,
    first_slot: usize,
    #[comptime] threads: usize,
) {
    let mut quad = UNIT_POS as usize;
    while quad < comptime![KEYS * HEAD_QUADS] {
        let slot = first_slot + quad / HEAD_QUADS;
        let mut values = HalfQuad::new(f16::cast_from(0.0f32));
        if slot < place.slots {
            let key = key_of(lists, place, slot);
            if key < place.position + place.count {
                values =
                    cache[(key * place.kv_heads + place.kv_head) * HEAD_QUADS + quad % HEAD_QUADS];
            }
        }
        #[unroll]
        for lane in 0..4usize {
            staged[4 * quad + lane] = values.extract(lane);
        }
        quad += threads;
    }
}

/// The left factor stored by rows `stride` apart from `first` of `values`.
#[cube]
fn left_factor(
    values: &[f16],
    first: usize,
    stride: usize,
    #[comptime] tile: Tile,
) -> Factor {
    let mut factor = unset_factor(
        MatrixIdent::A,
        tile.height,
        tile.side,
        tile.side,
        MatrixLayout::RowMajor,
    );
    cmma::load(
        &mut factor,
        values.slice(first, first + comptime![tile.height - 1] * stride + comptime![tile.side]),
        stride as u32,
    );
    factor
}

/// The right factor from `first` of the staged rows: their transpose when `turned`.
#[cube]
fn right_factor(
    staged: &[f16],
    first: usize,
    #[comptime] tile: Tile,
    #[comptime] turned: bool,
) -> Factor {
    let mut factor = unset_factor(
        MatrixIdent::B,
        tile.height,
        tile.side,
        tile.side,
        comptime![if turned {
            MatrixLayout::ColMajor
        } else {
            MatrixLayout::RowMajor
        }],
    );
    cmma::load(
        &mut factor,
        staged.slice(first, first + comptime![(tile.side - 1) * HEAD_DIM + tile.side]),
        HEAD_DIM as u32,
    );
    factor
}

#[cube]
fn no_sum(#[comptime] tile: Tile) -> Sum {
    Sum::from_value(
        MatrixIdent::Accumulator,
        tile.height,
        tile.side,
        tile.side,
        MatrixLayout::Undefined,
        0.0f32,
    )
}

/// The queries of the plane's rows in half precision, staged [`KEYS`] rows at a time.
#[cube]
fn load_queries(
    queries: &[HalfQuad],
    staged: &mut Shared<[f16]>,
    place: &Place,
    block: usize,
    #[comptime] tile: Tile,
) -> Sequence<Factor> {
    let mut factors = Sequence::<Factor>::new();
    #[unroll]
    for _part in 0..comptime![HEAD_DIM / tile.side] {
        factors.push(unset_factor(
            MatrixIdent::A,
            tile.height,
            tile.side,
            tile.side,
            MatrixLayout::RowMajor,
        ));
    }
    #[unroll]
    for round in 0..comptime![tile.rows() / KEYS] {
        let mut quad = UNIT_POS as usize;
        while quad < comptime![KEYS * HEAD_QUADS] {
            let row = round * KEYS + quad / HEAD_QUADS;
            let token = token_of(place, row);
            let mut values = HalfQuad::new(f16::cast_from(0.0f32));
            if token < place.count {
                values = queries
                    [(token * place.heads + head_of(place, row)) * HEAD_QUADS + quad % HEAD_QUADS];
            }
            #[unroll]
            for lane in 0..4usize {
                staged[4 * quad + lane] = values.extract(lane);
            }
            quad += comptime![tile.threads()];
        }
        sync_cube();
        if block / comptime![KEYS / tile.height] == round {
            let first = block % comptime![KEYS / tile.height] * comptime![tile.height * HEAD_DIM];
            #[unroll]
            for part in 0..comptime![HEAD_DIM / tile.side] {
                let at = first + part * comptime![tile.side];
                cmma::load(
                    factors.index_mut(part),
                    staged.slice(
                        at,
                        at + comptime![(tile.height - 1) * HEAD_DIM + tile.side],
                    ),
                    HEAD_DIM as u32,
                );
            }
        }
        sync_cube();
    }
    factors
}

/// The values of a plane's sum, by rows from `scratch` of `scores`.
#[cube]
fn stage_sum(sum: &Sum, scores: &mut Shared<[f32]>, scratch: usize, #[comptime] tile: Tile) {
    cmma::store(
        scores.slice_mut(scratch, scratch + comptime![tile.height * tile.side]),
        sum,
        comptime![tile.side as u32],
        MatrixLayout::RowMajor,
    );
    sync_plane();
}

/// Multiplies every row of a plane's sums by its share.
#[cube]
fn scale_sums(
    sums: &mut Sequence<Sum>,
    scores: &mut Shared<[f32]>,
    shares: &Shared<[f32]>,
    first_row: usize,
    scratch: usize,
    #[comptime] tile: Tile,
) {
    #[unroll]
    for fragment in 0..comptime![tile.value_fragments()] {
        stage_sum(sums.index(fragment), scores, scratch, tile);
        let mut at = UNIT_POS_PLANE as usize;
        while at < comptime![tile.height * tile.side] {
            scores[scratch + at] *= shares[first_row + at / comptime![tile.side]];
            at += LANES;
        }
        sync_plane();
        cmma::load_with_layout(
            sums.index_mut(fragment),
            scores.slice(scratch, scratch + comptime![tile.height * tile.side]),
            comptime![tile.side as u32],
            MatrixLayout::RowMajor,
        );
        sync_plane();
    }
}

/// The attention of every row to the pools of its tile's list that `keep` selects for it, and to
/// its open pool: `out[token][head] = softmax(q k) v * sigmoid(gate)`. A cube per (group of tokens,
/// K/V head). Scores and sums are `f32`, the factors half. Words: rows, heads, K/V heads, first
/// position, scale, keys per pool, pools per row of `keep`, words per list.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn attend_lists(
    queries: &[HalfQuad],
    keys: &[HalfQuad],
    values: &[HalfQuad],
    gates: &[f32],
    out: &mut [f32],
    keep: &[u8],
    lists: &[u32],
    info: &[u64],
    #[comptime] tile: Tile,
) {
    let mut staged = Shared::<[f16]>::new_slice(comptime![KEYS * HEAD_DIM]);
    let mut scores = Shared::<[f32]>::new_slice(comptime![tile.rows() * KEYS]);
    let mut parts = Shared::<[f16]>::new_slice(comptime![tile.rows() * KEYS]);
    let mut shares = Shared::<[f32]>::new_slice(comptime![tile.rows()]);
    let heads = index_word(info, 1);
    let kv_heads = index_word(info, 2);
    let sharing = heads / kv_heads;
    let pool = index_word(info, 5);
    let pools = index_word(info, 6);
    let scale = float_word(info, 4);
    let list = CUBE_POS_X as usize * index_word(info, 7);
    let place = Place {
        count: index_word(info, 0),
        first_token: CUBE_POS_X as usize * (comptime![tile.rows()] / sharing),
        position: index_word(info, 3),
        heads,
        kv_heads,
        kv_head: CUBE_POS_Y as usize,
        sharing,
        pool,
        list: list + 1,
        slots: lists[list] as usize * pool,
    };
    let plane = PLANE_POS as usize;
    let block = plane / comptime![tile.across];
    let across = plane % comptime![tile.across];
    let first_row = block * comptime![tile.height];
    let first_value = across * comptime![tile.value_fragments() * tile.side];
    let row_units = comptime![tile.threads() / tile.rows()];
    let row = UNIT_POS as usize / row_units;
    let first_key = UNIT_POS as usize % row_units * comptime![KEYS * tile.rows() / tile.threads()];
    let token = token_of(&place, row);
    let last = place.position + token;
    let full = (last + 1) / pool;
    let scratch = plane * comptime![tile.height * tile.side];

    let factors = load_queries(queries, &mut staged, &place, block, tile);
    let mut sums = Sequence::<Sum>::new();
    #[unroll]
    for _fragment in 0..comptime![tile.value_fragments()] {
        sums.push(no_sum(tile));
    }
    let mut own = Array::<f32>::new(comptime![KEYS * tile.rows() / tile.threads()]);
    let mut reference = f32::new(LEAST);
    let mut weight = 0.0f32;
    let mut slot = 0usize;
    while slot < place.slots {
        stage_keys(keys, lists, &mut staged, &place, slot, comptime![tile.threads()]);
        sync_cube();
        #[unroll]
        for fragment in 0..comptime![tile.key_fragments()] {
            let key = (across * comptime![tile.key_fragments()] + fragment) * comptime![tile.side];
            let sum = no_sum(tile);
            #[unroll]
            for part in 0..comptime![HEAD_DIM / tile.side] {
                let turned =
                    right_factor(&staged, key * HEAD_DIM + part * comptime![tile.side], tile, true);
                cmma::execute::<f16, f16, f32, f32, cmma::Plane>(
                    factors.index(part),
                    &turned,
                    &sum,
                    &sum,
                );
            }
            let at = first_row * KEYS + key;
            cmma::store(
                scores.slice_mut(at, at + comptime![(tile.height - 1) * KEYS + tile.side]),
                &sum,
                KEYS as u32,
                MatrixLayout::RowMajor,
            );
        }
        sync_cube();

        stage_keys(values, lists, &mut staged, &place, slot, comptime![tile.threads()]);
        let mut peak = f32::new(LEAST);
        #[unroll]
        for lane in 0..comptime![KEYS * tile.rows() / tile.threads()] {
            let at = first_key + lane;
            let mut score = f32::new(LEAST);
            if token < place.count && slot + at < place.slots {
                let key = key_of(lists, &place, slot + at);
                let mut seen = key <= last;
                if key / pool < full {
                    seen = keep[token * pools + key / pool] != 0u8;
                }
                if seen {
                    score = scores[row * KEYS + at] * scale;
                }
            }
            own[lane] = score;
            peak = max(peak, score);
        }
        let mut reach = 1u32;
        while reach < row_units as u32 {
            peak = max(peak, plane_shuffle_xor(peak, reach));
            reach *= 2u32;
        }
        let mut share = 1.0f32;
        if peak > reference + HEADROOM {
            share = (reference - peak).exp();
            reference = peak;
        }
        let mut added = 0.0f32;
        #[unroll]
        for lane in 0..comptime![KEYS * tile.rows() / tile.threads()] {
            let mut part = f16::cast_from(0.0f32);
            if own[lane] > f32::new(LEAST) {
                part = f16::cast_from((own[lane] - reference).exp());
            }
            added += f32::cast_from(part);
            parts[row * KEYS + first_key + lane] = part;
        }
        let mut reach = 1u32;
        while reach < row_units as u32 {
            added += plane_shuffle_xor(added, reach);
            reach *= 2u32;
        }
        weight = weight * share + added;
        if first_key == 0 {
            shares[row] = share;
        }
        sync_cube();

        let mut kept = 1.0f32;
        if UNIT_POS_PLANE < comptime![tile.height as u32] {
            kept = shares[first_row + UNIT_POS_PLANE as usize];
        }
        if plane_any(kept != 1.0f32) {
            scale_sums(&mut sums, &mut scores, &shares, first_row, scratch, tile);
        }
        #[unroll]
        for step in 0..comptime![KEYS / tile.side] {
            let portion = left_factor(
                &parts,
                first_row * KEYS + step * comptime![tile.side],
                KEYS,
                tile,
            );
            #[unroll]
            for fragment in 0..comptime![tile.value_fragments()] {
                let first = step * comptime![tile.side * HEAD_DIM]
                    + first_value
                    + fragment * comptime![tile.side];
                let rows = right_factor(&staged, first, tile, false);
                let sum = sums.index(fragment);
                cmma::execute::<f16, f16, f32, f32, cmma::Plane>(&portion, &rows, sum, sum);
            }
        }
        sync_cube();
        slot += KEYS;
    }

    if first_key == 0 {
        shares[row] = 1.0f32 / weight;
    }
    sync_cube();
    #[unroll]
    for fragment in 0..comptime![tile.value_fragments()] {
        stage_sum(sums.index(fragment), &mut scores, scratch, tile);
        let mut at = UNIT_POS_PLANE as usize;
        while at < comptime![tile.height * tile.side] {
            let row = first_row + at / comptime![tile.side];
            let token = token_of(&place, row);
            if token < place.count {
                let value =
                    first_value + fragment * comptime![tile.side] + at % comptime![tile.side];
                let head = (token * heads + head_of(&place, row)) * HEAD_DIM;
                out[head + value] = scores[scratch + at]
                    * shares[row]
                    * sigmoid(gates[2 * head + HEAD_DIM + value]);
            }
            at += LANES;
        }
        sync_plane();
    }
}

/// The tile of the layer's heads and the tokens it holds (`None`: [`attend_lists`] cannot take them).
fn tile_of(hp: &Hp, tops: bool) -> Option<(Tile, usize)> {
    let tile = Tile::on(tops);
    let fits = hp.head_dim == HEAD_DIM && hp.n_head_kv > 0 && KEYS.is_multiple_of(hp.kpool.max(1));
    let sharing = hp.n_head / hp.n_head_kv.max(1);
    let tokens = tile.tokens(sharing).filter(|_| fits)?;
    Some((tile, tokens))
}

/// Bytes of the lists of `rows` rows.
pub(crate) fn scratch(hp: &Hp, rows: usize, tops: bool) -> usize {
    let pool = hp.kpool.max(1);
    tile_of(hp, tops).map_or(0, |(_, tokens)| {
        rows.div_ceil(tokens) * list_words(tokens, hp.idx_topk / pool, pool) * 4
    })
}

/// Has the kernels built while loading: a prompt of the server's warm-up is too short for them.
pub(crate) fn preload(load: &mut PlanLoad, hp: &Hp) {
    if let Some((tile, _)) = tile_of(hp, load.tops()) {
        load.kernel(LIST_ENTRY);
        load.kernel(tile.entry);
        load.kernel(SPLIT_ENTRY);
    }
}

/// Whether listing the pools of a sequence of `known` positions is worth its cost, on a GPU with
/// matrix units (`tops`) or without ([`UNITS_PAST`]).
const fn pays(tops: bool, known: usize) -> bool {
    !tops || known > UNITS_PAST
}

/// Lists the pools that `keep` selects for each group of `tokens` rows; the words per list.
fn list(c: &Cx<AttnK>, e: &mut QEnc<'_>, tokens: usize) -> Result<usize> {
    let (hp, rows) = (&c.hp, c.st.nt);
    let pool = hp.kpool.max(1);
    let words = list_words(tokens, hp.idx_topk / pool, pool);
    let pipeline = e.pso(LIST_ENTRY)?;
    e.dispatch(
        "list_pools",
        &pipeline,
        &[&c.a.keep, &c.a.lists],
        &[
            rows as u64,
            tokens as u64,
            c.st.pos0 as u64,
            pool as u64,
            (c.k.max_ctx / pool + 1) as u64,
            words as u64,
        ],
        (rows.div_ceil(tokens), 1, 1),
        LIST_THREADS as usize,
    );
    Ok(words)
}

/// The attention of the call's rows to the pools `keep` selects. `false`: the heads do not fill a
/// tile or the lists do not pay, nothing launched.
pub(crate) fn emit(c: &Cx<AttnK>, e: &mut QEnc<'_>) -> Result<bool> {
    let (hp, a, rows) = (&c.hp, &c.a, c.st.nt);
    let Some((tile, tokens)) = tile_of(hp, c.k.tops) else {
        return Ok(false);
    };
    if !pays(c.k.tops, c.st.pos0 + rows) {
        return Ok(false);
    }
    let pool = hp.kpool.max(1);
    let words = list(c, e, tokens)?;
    let pipeline = e.pso(tile.entry)?;
    e.dispatch(
        "list_attn",
        &pipeline,
        &[&a.qh, &c.s.kc, &c.s.vc, &a.qf, &a.ao, &a.keep, &a.lists],
        &[
            rows as u64,
            hp.n_head as u64,
            hp.n_head_kv as u64,
            c.st.pos0 as u64,
            scale_of(hp),
            pool as u64,
            (c.k.max_ctx / pool + 1) as u64,
            words as u64,
        ],
        (rows.div_ceil(tokens), hp.n_head_kv, 1),
        tile.threads(),
    );
    Ok(true)
}

fn scale_of(hp: &Hp) -> u64 {
    super::q::fb(1.0f32 / (hp.head_dim as f32).sqrt())
}

/// The attention of a few decode rows, each to its own list in splits of [`SPLIT_KEYS`] keys.
/// `false`: the scratch does not hold the lists or the splits, nothing launched.
pub(crate) fn emit_split(c: &Cx<AttnK>, e: &mut QEnc<'_>) -> Result<bool> {
    let (hp, a, rows) = (&c.hp, &c.a, c.st.nt);
    let pool = hp.kpool.max(1);
    let words = list_words(1, hp.idx_topk / pool, pool);
    let splits = ((words - 1) * pool).div_ceil(SPLIT_KEYS);
    let partials = hp.n_head * rows * splits * attn_rows::PARTIAL * 4;
    if hp.head_dim != HEAD_DIM
        || rows * words * 4 > a.lists.len()
        || partials > a.apart.len()
        || std::env::var("KONYOK_Q4X_NO_ASPLIT").is_ok_and(|v| v != "0")
    {
        return Ok(false);
    }
    list(c, e, 1)?;
    let constants = [
        hp.n_head as u64,
        hp.n_head_kv as u64,
        0,
        scale_of(hp),
        1,
        pool as u64,
        words as u64,
        SPLIT_KEYS as u64,
        splits as u64,
    ];
    let rows_of = |constants: &[u64]| {
        let mut info = constants.to_vec();
        info.resize(attn_rows::TABLE, 0);
        for position in c.st.pos0..c.st.pos0 + rows {
            info.extend([position as u64, 0, splits as u64, 0]);
        }
        info
    };
    let threads = attn_rows::THREADS as usize;
    let pipeline = e.pso(SPLIT_ENTRY)?;
    e.dispatch(
        "list_split",
        &pipeline,
        &[&a.q, &c.s.kc, &c.s.vc, &a.apart, &a.lists],
        &rows_of(&constants),
        (hp.n_head, rows, splits),
        threads,
    );
    let pipeline = e.pso("attn_combine_rows")?;
    e.dispatch(
        "list_combine",
        &pipeline,
        &[&a.apart, &a.qf, &a.ao],
        &rows_of(&[hp.n_head as u64, splits as u64]),
        (hp.n_head, rows, 1),
        threads,
    );
    Ok(true)
}

entries! {
    LIST_THREADS;
    ListPools = LIST_ENTRY, list_pools::ListPools, [buffer, buffer, buffer];
}

entries! {
    PLAIN.threads() as u32;
    AttendPlain = PLAIN.entry, attend_lists::AttendLists,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer], (PLAIN);
}

entries! {
    UNITS.threads() as u32;
    AttendUnits = UNITS.entry, attend_lists::AttendLists,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer], (UNITS);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_matrix_units_list_only_past_their_limit() {
        for (tops, known, want) in [
            (true, 2_052, false),
            (true, UNITS_PAST - 1, false),
            (true, UNITS_PAST, false),
            (true, UNITS_PAST + 1, true),
            (false, 2_052, true),
            (false, UNITS_PAST, true),
            (false, UNITS_PAST + 1, true),
        ] {
            assert_eq!(pays(tops, known), want, "{tops} {known}");
        }
    }
}
