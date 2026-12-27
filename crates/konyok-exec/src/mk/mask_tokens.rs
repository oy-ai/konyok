// SPDX-License-Identifier: Apache-2.0

//! `mask_tokens`: the tokens a request never takes, as a `#[cube]` kernel that runs before the pick.

use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Threads of a cube: the most tokens one launch masks.
pub(crate) const THREADS: u32 = 32;
const _: () = assert!(konyok_graph::BAN_MAX <= THREADS as usize);

/// One cube per row of `logits` (`[rows, columns]`): the row's logits of the tokens
/// `info[2..2 + info[1]]` become `-inf`; `info[0]` is the columns, a token past them is ignored.
#[cube(launch_unchecked)]
fn mask_rows(logits: &mut [f32], info: &[u64]) {
    if UNIT_POS < u32::cast_from(info[1]) {
        let columns = info[0];
        let token = info[2 + UNIT_POS as usize];
        if token < columns {
            let at = CUBE_POS_X as usize * usize::cast_from(columns) + usize::cast_from(token);
            logits[at] = f32::new(f32::NEG_INFINITY);
        }
    }
}

struct MaskTokens;

impl Plugin for MaskTokens {
    fn id(&self) -> &'static str {
        "mask_tokens"
    }
}

impl CubeEntry for MaskTokens {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        Box::new(mask_rows::MaskRows::new(
            Target::settings(THREADS),
            target.device,
            target.runtime,
            buffer(),
            buffer(),
        ))
    }
}

konyok_core::register!(CubeEntryRegistry, MaskTokens);
