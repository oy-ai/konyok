// SPDX-License-Identifier: Apache-2.0

//! `q_argmax` as a `#[cube]` kernel: the greedy pick of the q family's head and of its draft layer.

use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Threads of a cube (what the launches pass) and lanes of an Apple simdgroup.
pub(crate) const THREADS: u32 = 1024;
const LANES: usize = 32;

/// The largest of the unit's logits of the row from `first` on (every [`THREADS`]-th column) and its
/// lowest column; `-inf` and no column when none is larger than that.
#[cube]
pub(crate) fn unit_best(logits: &[f32], first: usize, columns: i32) -> (f32, i32) {
    let mut best = f32::new(f32::NEG_INFINITY);
    let mut place = i32::new(0x7fff_ffff);
    let mut column = UNIT_POS as i32;
    while column < columns {
        let value = logits[first + column as usize];
        if value > best {
            best = value;
            place = column;
        }
        column += THREADS as i32;
    }
    (best, place)
}

/// The unit's best logit of the cube's row and its column ([`unit_best`]), then in the units of the
/// first plane the row's maximum and its lowest column. `peaks` and `places` hold a value per plane.
#[cube]
fn row_best(
    logits: &[f32],
    columns: i32,
    peaks: &mut Shared<[f32]>,
    places: &mut Shared<[i32]>,
) -> (f32, i32, f32, i32) {
    let none = 0x7fff_ffffi32;
    let first = CUBE_POS_X as usize * columns as usize;
    let (best, place) = unit_best(logits, first, columns);
    let mut peak = plane_max(best);
    let mut lowest = plane_min(select(best == peak, place, none));
    if UNIT_POS_PLANE == 0 {
        peaks[PLANE_POS as usize] = peak;
        places[PLANE_POS as usize] = lowest;
    }
    sync_cube();
    if PLANE_POS == 0 {
        let best = peaks[UNIT_POS_PLANE as usize];
        let place = places[UNIT_POS_PLANE as usize];
        peak = plane_max(best);
        lowest = plane_min(select(best == peak, place, none));
    }
    (best, place, peak, lowest)
}

/// One cube per row of `logits` (`[rows, columns]`, below 2^32 values): `chosen[row]` is the column
/// of the row's maximum, the lowest one on ties. NaN is never larger, and a row without a number
/// above `-inf` gives column 0, so the result is always a valid column.
#[cube(launch_unchecked)]
fn argmax_rows(logits: &[f32], chosen: &mut [i32], columns: u64) {
    let columns = i32::cast_from(columns);
    let mut peaks = Shared::<[f32]>::new_slice(LANES);
    let mut places = Shared::<[i32]>::new_slice(LANES);
    let (_, _, _, lowest) = row_best(logits, columns, &mut peaks, &mut places);
    if UNIT_POS == 0 {
        chosen[CUBE_POS_X as usize] = select(lowest < columns, lowest, 0i32);
    }
}

/// [`argmax_rows`] that also rates the pick: `sureness[row]` is `1 / sum(exp(value - peak))` over the
/// largest value of each unit's columns, which the search holds already. The other columns are left
/// out of the sum, so it is an upper bound of the pick's softmax probability over these logits. A row
/// without a number above `-inf` is rated 0.
#[cube(launch_unchecked)]
fn rated_argmax_rows(logits: &[f32], chosen: &mut [i32], sureness: &mut [f32], columns: u64) {
    let columns = i32::cast_from(columns);
    let mut peaks = Shared::<[f32]>::new_slice(LANES + 1);
    let mut places = Shared::<[i32]>::new_slice(LANES + 1);
    let (best, place, peak, lowest) = row_best(logits, columns, &mut peaks, &mut places);
    if UNIT_POS == 0 {
        peaks[LANES] = peak;
        places[LANES] = lowest;
    }
    sync_cube();
    let top = peaks[LANES];
    let share = plane_sum(select(place == 0x7fff_ffffi32, 0.0f32, (best - top).exp()));
    sync_cube();
    if UNIT_POS_PLANE == 0 {
        peaks[PLANE_POS as usize] = share;
    }
    sync_cube();
    if PLANE_POS == 0 {
        let total = plane_sum(peaks[UNIT_POS_PLANE as usize]);
        if UNIT_POS_PLANE == 0 {
            let found = places[LANES] < columns;
            chosen[CUBE_POS_X as usize] = select(found, places[LANES], 0i32);
            sureness[CUBE_POS_X as usize] = select(found, 1.0f32 / total, 0.0f32);
        }
    }
}

struct RatedArgmax;

impl Plugin for RatedArgmax {
    fn id(&self) -> &'static str {
        "rated_argmax"
    }
}

impl CubeEntry for RatedArgmax {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        Box::new(rated_argmax_rows::RatedArgmaxRows::new(
            Target::settings(THREADS),
            target.device,
            target.runtime,
            buffer(),
            buffer(),
            buffer(),
            (),
        ))
    }
}

konyok_core::register!(CubeEntryRegistry, RatedArgmax);

struct Argmax;

impl Plugin for Argmax {
    fn id(&self) -> &'static str {
        "q_argmax"
    }
}

impl CubeEntry for Argmax {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        Box::new(argmax_rows::ArgmaxRows::new(
            Target::settings(THREADS),
            target.device,
            target.runtime,
            buffer(),
            buffer(),
            (),
        ))
    }
}

konyok_core::register!(CubeEntryRegistry, Argmax);
