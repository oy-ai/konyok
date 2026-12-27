// SPDX-License-Identifier: Apache-2.0

//! `q_sample`: the picks of rows of one sampling chain, as a `#[cube]` kernel (top-k, top-p, min-p at
//! temperature 1, the draw after the temperature, the draft kept or drawn around). Each row is a
//! cube of its own, so its token does not depend on the other rows of the launch.

use super::argmax::THREADS;
use super::attn_rows::entries;
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Candidates of a row, lanes of an Apple simdgroup.
const CANDIDATES: usize = 1024;
const LANES: usize = 32;
/// Digits of one radix pass, and the copies of its histogram the simdgroups spread over.
const DIGITS: usize = 256;
const COPIES: usize = 8;
/// No candidate, no cut.
const NONE: i32 = 0x7fff_ffff;

/// `value` as an integer that orders as the floats do.
#[cube]
fn sort_key(value: f32) -> u32 {
    let bits = u32::reinterpret(value);
    select(bits & 0x8000_0000u32 != 0u32, !bits, bits | 0x8000_0000u32)
}

/// The sum of `value` over the cube's units up to this one; the whole sum goes to `total[0]`.
#[cube]
fn running_sum(value: f32, sums: &mut Shared<[f32]>, total: &mut Shared<[f32]>) -> f32 {
    let lane = UNIT_POS_PLANE as usize;
    let within = plane_inclusive_sum(value);
    if lane == LANES - 1 {
        sums[PLANE_POS as usize] = within;
    }
    sync_cube();
    if PLANE_POS == 0 {
        let part = sums[lane];
        let before = plane_exclusive_sum(part);
        let sum = plane_sum(part);
        sync_plane();
        sums[lane] = before;
        if lane == 0 {
            total[0] = sum;
        }
    }
    sync_cube();
    let result = within + sums[PLANE_POS as usize];
    sync_cube();
    result
}

/// The key of the `keep`-th largest of the row's `columns` logits from `first` on, and how many of
/// the logits equal to it are kept: a radix select from the highest digit in which the keys differ.
#[cube]
fn threshold(
    logits: &[f32],
    first: usize,
    columns: i32,
    keep: u32,
    counts: &mut Shared<[u32]>,
    found: &mut Shared<[u32]>,
) -> (u32, u32) {
    let lane = UNIT_POS_PLANE as usize;
    let plane = PLANE_POS as usize;
    let digits = Shared::<[Atomic<u32>]>::new_slice(COPIES * DIGITS);
    let mut high = u32::new(0);
    let mut low = u32::new(0xffff_ffff_i64);
    let mut column = UNIT_POS as i32;
    while column < columns {
        let key = sort_key(logits[first + column as usize]);
        high = max(high, key);
        low = min(low, key);
        column += THREADS as i32;
    }
    let high = plane_max(high);
    let low = plane_min(low);
    if lane == 0 {
        counts[plane] = high;
        counts[LANES + plane] = low;
    }
    sync_cube();
    if plane == 0 {
        let high = plane_max(counts[lane]);
        let low = plane_min(counts[LANES + lane]);
        if lane == 0 {
            found[0] = high;
            found[1] = low;
        }
    }
    sync_cube();
    let high = found[0];
    let differ = high ^ found[1];
    let mut top = select(differ == 0u32, -1i32, 31i32 - differ.leading_zeros() as i32);
    let mut mask = u32::new(0xffff_ffff_i64);
    if top >= 31i32 {
        mask = 0u32;
    } else if top >= 0i32 {
        mask = !((2u32 << top as u32) - 1u32);
    }
    let mut prefix = high & mask;
    let mut need = keep;
    sync_cube();
    while top >= 0i32 {
        let shift = max(top - 7i32, 0i32) as u32;
        digits[UNIT_POS as usize].store(0u32);
        digits[(UNIT_POS + THREADS) as usize].store(0u32);
        sync_cube();
        let copy = (plane % COPIES) * DIGITS;
        let mut column = UNIT_POS as i32;
        while column < columns {
            let key = sort_key(logits[first + column as usize]);
            if key & mask == prefix {
                digits[copy + ((key >> shift) & 255u32) as usize].fetch_add(1u32);
            }
            column += THREADS as i32;
        }
        sync_cube();
        if plane == 0 {
            let mut sums = Array::<u32>::new(COPIES);
            let mut sum = u32::new(0);
            for digit in 0..COPIES {
                let mut count = u32::new(0);
                for copy in 0..COPIES {
                    count += digits[copy * DIGITS + lane * COPIES + digit].load();
                }
                sums[digit] = count;
                sum += count;
            }
            let mut above = plane_sum(sum) - plane_inclusive_sum(sum);
            for back in 0..COPIES {
                let digit = COPIES - 1 - back;
                let count = sums[digit];
                if above < need && above + count >= need {
                    found[0] = (lane * COPIES + digit) as u32;
                    found[1] = need - above;
                }
                above += count;
            }
        }
        sync_cube();
        prefix |= found[0] << shift;
        mask |= 255u32 << shift;
        need = found[1];
        top = shift as i32 - 1i32;
        sync_cube();
    }
    (prefix, need)
}

/// The kept candidates of the row into `values` and `places`: those above the threshold in column
/// order, then the first `need` equal to it.
#[cube]
#[allow(clippy::too_many_arguments)]
fn gather(
    logits: &[f32],
    first: usize,
    columns: i32,
    bound: u32,
    need: u32,
    counts: &mut Shared<[u32]>,
    found: &mut Shared<[u32]>,
    values: &mut Shared<[f32]>,
    places: &mut Shared<[i32]>,
) {
    let lane = UNIT_POS_PLANE as usize;
    let plane = PLANE_POS as usize;
    let share = (columns + 1023i32) / 1024i32;
    let start = min(UNIT_POS as i32 * share, columns);
    let end = min(start + share, columns);
    let mut larger = u32::new(0);
    let mut equal = u32::new(0);
    let mut column = start;
    while column < end {
        let key = sort_key(logits[first + column as usize]);
        larger += select(key > bound, 1u32, 0u32);
        equal += select(key == bound, 1u32, 0u32);
        column += 1i32;
    }
    let larger_before = plane_exclusive_sum(larger);
    let equal_before = plane_exclusive_sum(equal);
    let larger = plane_sum(larger);
    let equal = plane_sum(equal);
    if lane == 0 {
        counts[plane] = larger;
        counts[LANES + plane] = equal;
    }
    sync_cube();
    if plane == 0 {
        let larger = counts[lane];
        let equal = counts[LANES + lane];
        let larger_before = plane_exclusive_sum(larger);
        let equal_before = plane_exclusive_sum(equal);
        let total = plane_sum(larger);
        sync_plane();
        counts[lane] = larger_before;
        counts[LANES + lane] = equal_before;
        if lane == 0 {
            found[0] = total;
        }
    }
    sync_cube();
    let total = found[0];
    let mut larger_at = counts[plane] + larger_before;
    let mut equal_at = total + counts[LANES + plane] + equal_before;
    let mut column = start;
    while column < end {
        let value = logits[first + column as usize];
        let key = sort_key(value);
        if key > bound {
            if larger_at < CANDIDATES as u32 {
                values[larger_at as usize] = value;
                places[larger_at as usize] = column;
            }
            larger_at += 1u32;
        } else if key == bound {
            if equal_at < total + need && equal_at < CANDIDATES as u32 {
                values[equal_at as usize] = value;
                places[equal_at as usize] = column;
            }
            equal_at += 1u32;
        }
        column += 1i32;
    }
    sync_cube();
}

/// Bitonic sort of the candidates: descending logit, the lower column first on ties.
#[cube]
fn sort_candidates(values: &mut Shared<[f32]>, places: &mut Shared<[i32]>) {
    let mut width = u32::new(2);
    while width <= CANDIDATES as u32 {
        let mut apart = width >> 1u32;
        while apart > 0u32 {
            let other = UNIT_POS ^ apart;
            if other > UNIT_POS {
                let value = values[UNIT_POS as usize];
                let other_value = values[other as usize];
                let place = places[UNIT_POS as usize];
                let other_place = places[other as usize];
                let tie = value == other_value;
                let swap = select(
                    UNIT_POS & width == 0u32,
                    other_value > value || (tie && other_place < place),
                    value > other_value || (tie && place < other_place),
                );
                if swap {
                    values[UNIT_POS as usize] = other_value;
                    values[other as usize] = value;
                    places[UNIT_POS as usize] = other_place;
                    places[other as usize] = place;
                }
            }
            sync_cube();
            apart >>= 1u32;
        }
        width <<= 1u32;
    }
}

/// The sampled pick of one row. `info`: columns, top-k, top-p, min-p, temperature (`f32` bits),
/// whether the rows check drafts.
#[cube]
#[allow(clippy::too_many_arguments)]
fn sample_row(
    logits: &[f32],
    chosen: &mut [i32],
    uniforms: &[f32],
    drafts: &[i32],
    kept: &mut [i32],
    info: &[u64],
    row: usize,
    columns: i32,
) {
    let unit = UNIT_POS as i32;
    let first = row * columns as usize;
    let keep = clamp(
        i32::cast_from(info[1]),
        1i32,
        min(CANDIDATES as i32, columns),
    );
    let mass = f32::reinterpret(u32::cast_from(info[2]));
    let floor = f32::reinterpret(u32::cast_from(info[3]));
    let temperature = f32::reinterpret(u32::cast_from(info[4]));
    let mut draft = i32::new(-1);
    if info[5] != 0u64 {
        draft = drafts[row];
    }
    let uniform = uniforms[2 * row];
    let residual = uniforms[2 * row + 1];

    let mut counts = Shared::<[u32]>::new_slice(2 * LANES);
    let mut found = Shared::<[u32]>::new_slice(2usize);
    let mut values = Shared::<[f32]>::new_slice(CANDIDATES);
    let mut places = Shared::<[i32]>::new_slice(CANDIDATES);
    let mut sums = Shared::<[f32]>::new_slice(LANES);
    let mut total = Shared::<[f32]>::new_slice(1usize);
    let cuts = Shared::<[Atomic<i32>]>::new_slice(3usize);
    values[UNIT_POS as usize] = f32::new(f32::NEG_INFINITY);
    places[UNIT_POS as usize] = NONE;
    if UNIT_POS < 3 {
        cuts[UNIT_POS as usize].store(NONE);
    }

    let (bound, need) = threshold(logits, first, columns, keep as u32, &mut counts, &mut found);
    gather(
        logits,
        first,
        columns,
        bound,
        need,
        &mut counts,
        &mut found,
        &mut values,
        &mut places,
    );
    sort_candidates(&mut values, &mut places);

    let best = values[0];
    let value = values[UNIT_POS as usize];
    if mass < 1.0f32 {
        let mut weight = f32::new(0.0_f32);
        if unit < keep {
            weight = (value - best).exp();
        }
        let reached = running_sum(weight, &mut sums, &mut total);
        let whole = total[0];
        if unit < keep && reached / whole >= mass {
            cuts[0].fetch_min(unit + 1i32);
        }
    }
    if floor > 0.0f32 {
        let lowest = best + floor.ln();
        if unit >= 1i32 && unit < keep && value < lowest {
            cuts[1].fetch_min(unit);
        }
    }
    sync_cube();
    let count = min(keep, min(cuts[0].load(), cuts[1].load()));

    let mut weight = f32::new(0.0_f32);
    if unit < count {
        weight = (value / temperature - best / temperature).exp();
    }
    let reached = running_sum(weight, &mut sums, &mut total);
    let whole = total[0];
    let mut draft_weight = Shared::<[f32]>::new_slice(1usize);
    let mut draft_unit = Shared::<[i32]>::new_slice(1usize);
    if unit == 0i32 {
        draft_weight[0] = 0.0f32;
        draft_unit[0] = NONE;
    }
    sync_cube();
    if draft >= 0i32 && unit < count && places[UNIT_POS as usize] == draft {
        draft_weight[0] = weight;
        draft_unit[0] = unit;
    }
    sync_cube();
    let drafted = draft_weight[0];
    let draft_at = draft_unit[0];
    if draft >= 0i32 && uniform * whole < drafted {
        if unit == 0i32 {
            chosen[row] = draft;
            kept[row] = 1i32;
        }
    } else {
        let mut target = uniform * whole;
        if draft >= 0i32 {
            target = residual * (whole - drafted);
        }
        let mut before = f32::new(0.0_f32);
        if unit >= draft_at {
            before = drafted;
        }
        if unit < count && unit != draft_at && reached - before >= target {
            cuts[2].fetch_min(unit);
        }
        sync_cube();
        if unit == 0i32 {
            let mut at = cuts[2].load();
            if at >= count {
                at = select(
                    count - 1i32 == draft_at && count > 1i32,
                    count - 2i32,
                    count - 1i32,
                );
            }
            let place = places[max(at, 0i32) as usize];
            let mut pick = select(place >= 0i32 && place < columns, place, 0i32);
            if draft >= 0i32 {
                if whole - drafted <= 0.0f32 {
                    pick = draft;
                }
                kept[row] = 0i32;
            }
            chosen[row] = pick;
        }
    }
}

/// One cube per row of `logits` (`[rows, columns]`, below 2^32 values): `chosen[row]` is the row's
/// token, `kept[row]` whether it is the row's draft (written for a row with a draft only).
/// `uniforms`: two per row (the draw or the keep test, the residual draw); `drafts`: the draft each row
/// checks (-1: none).
#[cube(launch_unchecked)]
fn sample_rows(
    logits: &[f32],
    chosen: &mut [i32],
    uniforms: &[f32],
    drafts: &[i32],
    kept: &mut [i32],
    info: &[u64],
) {
    let row = CUBE_POS_X as usize;
    let columns = i32::cast_from(info[0]);
    sample_row(logits, chosen, uniforms, drafts, kept, info, row, columns);
}

entries! {
    THREADS;
    SampleOne = "q_sample", sample_rows::SampleRows,
        [buffer, buffer, buffer, buffer, buffer, buffer];
}
