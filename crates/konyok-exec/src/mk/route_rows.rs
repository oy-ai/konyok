// SPDX-License-Identifier: Apache-2.0

//! The expert choice of a row as `#[cube]` kernels under the names and launches of `q_route` (from
//! stored scores), `q_router_route` (with the router's product, one cube per weight row; the row's
//! last cube chooses) and `q_gemv2_f32ks` (that product alone).

use super::attn_rows::{entries, index_word, sigmoid};
use super::stream_mix::{NORM_THREADS, PLANES, cube_total};
use super::tile_dot::Quad;
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Scores a unit holds, and the most experts a row takes.
const HELD: usize = 4;
const MOST: usize = 16;
const NOWHERE: i32 = 0x7fff_ffff;
/// The least sum the chosen shares are divided by (the smallest normal half float).
const LEAST: f32 = 6.103_515_6e-5;

#[cube]
fn lowest() -> f32 {
    f32::new(f32::NEG_INFINITY)
}

/// The peak of the plane's `values` and the lowest place that has it; that value is taken out.
#[cube]
fn take_peak(values: &mut Array<f32>, places: &mut Array<i32>) -> (f32, i32) {
    let mut best = lowest();
    let mut place = NOWHERE.runtime();
    let mut held = HELD.runtime();
    #[unroll]
    for at in 0..HELD {
        if values[at] > best || (values[at] == best && places[at] < place) {
            best = values[at];
            place = places[at];
            held = at;
        }
    }
    let peak = plane_max(best);
    let first = plane_min(select(best == peak, place, NOWHERE));
    if place == first && held < HELD {
        values[held] = lowest();
    }
    (peak, first)
}

/// Softmax of the cube's `values` (a unit's are those at `places`, below `experts`), then the `count`
/// largest shares, scaled to sum to one, from `first` on in `chosen` and `shares`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn choose(
    values: &mut Array<f32>,
    places: &mut Array<i32>,
    parts: &mut Shared<[f32]>,
    chosen: &mut [i32],
    shares: &mut [f32],
    first: usize,
    experts: i32,
    count: usize,
) {
    let mut plane_values = Shared::<[f32]>::new_slice(PLANES * MOST);
    let mut plane_places = Shared::<[i32]>::new_slice(PLANES * MOST);
    let plane = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let mut peak = lowest();
    #[unroll]
    for at in 0..HELD {
        peak = max(peak, values[at]);
    }
    peak = plane_max(peak);
    if lane == 0 {
        parts[plane] = peak;
    }
    sync_cube();
    peak = parts[0];
    #[unroll]
    for other in 1..PLANES {
        peak = max(peak, parts[other]);
    }
    sync_cube();
    let mut sum = 0.0f32;
    #[unroll]
    for at in 0..HELD {
        let held = places[at] < experts;
        let mut share = 0.0f32;
        if held {
            share = (values[at] - peak).exp();
        }
        values[at] = select(held, share, lowest());
        sum += share;
    }
    sum = plane_sum(sum);
    if lane == 0 {
        parts[plane] = sum;
    }
    sync_cube();
    sum = 0.0f32;
    #[unroll]
    for other in 0..PLANES {
        sum += parts[other];
    }
    let scale = 1.0f32 / sum;
    #[unroll]
    for at in 0..HELD {
        if places[at] < experts {
            values[at] *= scale;
        }
    }
    for turn in 0..count {
        let (value, place) = take_peak(values, places);
        if lane == 0 {
            plane_values[plane * MOST + turn] = value;
            plane_places[plane * MOST + turn] = place;
        }
    }
    sync_cube();
    if plane == 0 {
        #[unroll]
        for at in 0..HELD {
            let candidate = lane + 32 * at;
            values[at] = lowest();
            places[at] = NOWHERE;
            if candidate < PLANES * count {
                let from = candidate / count * MOST + candidate % count;
                values[at] = plane_values[from];
                places[at] = plane_places[from];
            }
        }
        let mut total = 0.0f32;
        let mut picked = Array::<f32>::new(MOST);
        let mut picked_places = Array::<i32>::new(MOST);
        for turn in 0..count {
            let (value, place) = take_peak(values, places);
            picked[turn] = value;
            picked_places[turn] = place;
            total += value;
        }
        if lane == 0 {
            total = max(total, LEAST);
            for turn in 0..count {
                let valid = picked_places[turn] < experts;
                chosen[first + turn] = select(valid, picked_places[turn], 0i32);
                shares[first + turn] = select(valid, picked[turn] / total, 0.0f32);
            }
        }
    }
}

/// `q_route`. The words: experts, experts a row takes, values per row of `scores`, of `gate_scores`.
/// Grid: (rows, 1, 1).
#[cube(launch_unchecked)]
fn route_rows(
    scores: &[f32],
    gate_scores: &[f32],
    chosen: &mut [i32],
    shares: &mut [f32],
    shared_gate: &mut [f32],
    info: &[u64],
) {
    let experts = i32::cast_from(info[0]);
    let count = index_word(info, 1);
    let row = CUBE_POS_X as usize;
    let mut parts = Shared::<[f32]>::new_slice(PLANES);
    let mut values = Array::<f32>::new(HELD);
    let mut places = Array::<i32>::new(HELD);
    #[unroll]
    for at in 0..HELD {
        let place = UNIT_POS as usize + NORM_THREADS * at;
        places[at] = place as i32;
        values[at] = lowest();
        if (place as i32) < experts {
            values[at] = scores[row * index_word(info, 2) + place];
        }
    }
    choose(
        &mut values,
        &mut places,
        &mut parts,
        chosen,
        shares,
        row * count,
        experts,
        count,
    );
    if UNIT_POS == 0 {
        shared_gate[row] = sigmoid(gate_scores[row * index_word(info, 3)]);
    }
}

/// The product of the `quads` vectors from `first` in `weight` and from `from` in `input`.
#[cube]
fn row_product(
    weight: &[Quad],
    input: &[Quad],
    parts: &mut Shared<[f32]>,
    first: usize,
    from: usize,
    quads: usize,
) -> f32 {
    let mut sum = 0.0f32;
    let mut quad = UNIT_POS as usize;
    while quad < quads {
        sum += weight[first + quad].dot(input[from + quad]);
        quad += NORM_THREADS;
    }
    cube_total(sum, parts)
}

/// `q_router_route`: every cube stores the score of one weight row (the last one the shared gate)
/// and counts itself; the one that completes the count chooses. `scores` hold `f32` bits. The words:
/// columns, experts, experts a row takes, values per input row. Grid: (experts + 1, 1, rows).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn router_choice(
    router: &[Quad],
    gate_weight: &[Quad],
    input: &[Quad],
    scores: &[Atomic<u32>],
    chosen: &mut [i32],
    shares: &mut [f32],
    shared_gate: &mut [f32],
    finished: &[Atomic<u32>],
    info: &[u64],
) {
    let quads = index_word(info, 0) / 4;
    let experts = index_word(info, 1);
    let count = index_word(info, 2);
    let token = CUBE_POS_Z as usize;
    let row = CUBE_POS_X as usize;
    let from = token * (index_word(info, 3) / 4);
    let unit = UNIT_POS as usize;
    let mut parts = Shared::<[f32]>::new_slice(PLANES);
    let mut last = Shared::<[u32]>::new_slice(1usize);
    let score = if row < experts {
        row_product(router, input, &mut parts, row * quads, from, quads)
    } else {
        row_product(gate_weight, input, &mut parts, 0usize, from, quads)
    };
    if unit == 0 {
        if row < experts {
            scores[token * experts + row].store(u32::reinterpret(score));
        } else {
            shared_gate[token] = sigmoid(score);
        }
    }
    sync_storage();
    if unit == 0 {
        last[0] = u32::cast_from(finished[token].fetch_add(1u32) == experts as u32);
    }
    sync_cube();
    if last[0] == 1 {
        sync_storage();
        let mut values = Array::<f32>::new(HELD);
        let mut places = Array::<i32>::new(HELD);
        #[unroll]
        for at in 0..HELD {
            let place = unit + NORM_THREADS * at;
            places[at] = place as i32;
            values[at] = lowest();
            if place < experts {
                values[at] = f32::reinterpret(scores[token * experts + place].load());
            }
        }
        choose(
            &mut values,
            &mut places,
            &mut parts,
            chosen,
            shares,
            token * count,
            experts as i32,
            count,
        );
        if unit == 0 {
            finished[token].store(0u32);
        }
    }
}

/// `q_gemv2_f32ks`: two `f32` weights over one input, one cube per weight row. The words: columns,
/// rows of each weight, values per input row. Grid: (rows of both, 1, rows of the call).
#[cube(launch_unchecked)]
fn float_pair(
    first: &[Quad],
    second: &[Quad],
    input: &[Quad],
    first_out: &mut [f32],
    second_out: &mut [f32],
    info: &[u64],
) {
    let quads = index_word(info, 0) / 4;
    let first_rows = index_word(info, 1);
    let second_rows = index_word(info, 2);
    let token = CUBE_POS_Z as usize;
    let from = token * (index_word(info, 3) / 4);
    let cube = CUBE_POS_X as usize;
    let mut parts = Shared::<[f32]>::new_slice(PLANES);
    if cube < first_rows {
        let value = row_product(first, input, &mut parts, cube * quads, from, quads);
        if UNIT_POS == 0 {
            first_out[token * first_rows + cube] = value;
        }
    } else {
        let row = cube - first_rows;
        let value = row_product(second, input, &mut parts, row * quads, from, quads);
        if UNIT_POS == 0 {
            second_out[token * second_rows + row] = value;
        }
    }
}

entries! {
    NORM_THREADS as u32;
    RouteRows = "q_route", route_rows::RouteRows,
        [buffer, buffer, buffer, buffer, buffer, buffer];
    RouterChoice = "q_router_route", router_choice::RouterChoice,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer];
    FloatPair = "q_gemv2_f32ks", float_pair::FloatPair,
        [buffer, buffer, buffer, buffer, buffer, buffer];
}
