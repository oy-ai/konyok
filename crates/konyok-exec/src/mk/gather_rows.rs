// SPDX-License-Identifier: Apache-2.0

//! Copies the wanted rows of a call to the front of another buffer in one launch, as a `#[cube]`
//! kernel.

use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// The pipeline's name.
pub(crate) const ENTRY: &str = "gather_rows";
/// Threads of a cube, one value each.
pub(crate) const THREADS: usize = 256;
/// The most rows a launch's words name.
pub(crate) const MAX_ROWS: usize = 511;

/// `out[place] = input[info[1 + place]]` for rows of `info[0]` values, bit for bit. Grid: (tiles of
/// values, rows, 1).
#[cube(launch_unchecked)]
fn gather_rows(input: &[u32], out: &mut [u32], info: &[u64]) {
    let width = usize::cast_from(info[0]);
    let value = CUBE_POS_X as usize * THREADS + UNIT_POS as usize;
    if value < width {
        let place = CUBE_POS_Y as usize;
        let row = usize::cast_from(info[1 + place]);
        out[place * width + value] = input[row * width + value];
    }
}

struct GatherRows;

impl Plugin for GatherRows {
    fn id(&self) -> &'static str {
        ENTRY
    }
}

impl CubeEntry for GatherRows {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        Box::new(gather_rows::GatherRows::new(
            Target::settings(THREADS as u32),
            target.device,
            target.runtime,
            buffer(),
            buffer(),
            buffer(),
        ))
    }
}

konyok_core::register!(CubeEntryRegistry, GatherRows);
