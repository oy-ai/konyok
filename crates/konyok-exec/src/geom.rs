// SPDX-License-Identifier: Apache-2.0

//! Seam S6 (; written by V11b, moved out of the Apple-only `plan` module so
//! the eager vision encoder (V12-19, `encoder.rs`) reaches it on every target): a vision MDF's
//! `preprocess` geometry as konyok-media's host [`Preprocess`]. `plan::vision` re-exports it.

use konyok_core::{Error, Result};
use konyok_mdf::resolved::PreGeom;
use konyok_mdf::schema::{Filter as MdfFilter, PlanKind};
use konyok_media::{Filter, Pad, Plan, Preprocess};

/// Seam S6: a vision MDF's checked geometry as konyok-media's host [`Preprocess`]. `max_tokens`
/// (the attachment's opt) lowers `pad_grid`'s token cap; Pillow's bicubic is konyok-media's
/// [`Filter::Bicubic`] (V05), a `pad_grid` pastes centred on its colour ([`Pad::Nearest`], Pillow
/// `ImageOps.pad`), every other plan stretches; `smart_resize` keeps the MDF's tie rule.
pub fn geometry(g: &PreGeom, max_tokens: Option<u64>) -> Result<Preprocess> {
    let cap = max_tokens.map_or(g.max_tokens, |m| m.min(g.max_tokens));
    let plan = match g.plan {
        PlanKind::PadGrid => Plan::PadGrid {
            min_pixels: g.min_pixels,
            max_tokens: u32::try_from(cap)
                .map_err(|_| Error::Format(format!("preprocess: max_tokens {cap} past u32")))?,
        },
        PlanKind::SmartResize => Plan::SmartResize {
            min_pixels: g.min_pixels,
            max_pixels: g.max_pixels,
            round_half_even: g.half_even,
        },
        PlanKind::Fixed => Plan::Fixed { size: g.tile_size },
        PlanKind::Tiles => Plan::Tiles {
            size: g.tile_size,
            max: g.tile_max,
        },
    };
    let filter = match g.filter {
        MdfFilter::PillowBicubic | MdfFilter::Bicubic => Filter::Bicubic,
        MdfFilter::Bilinear => Filter::Bilinear,
    };
    let (pad, pad_color) = match (g.plan, g.pad) {
        (PlanKind::PadGrid, Some(c)) => (Pad::Nearest, c),
        (PlanKind::PadGrid, None) => (Pad::Nearest, [0, 0, 0]),
        _ => (Pad::None, [0, 0, 0]),
    };
    Ok(Preprocess {
        patch: g.patch,
        merge: g.merge.max(1),
        plan,
        filter,
        pad,
        pad_color,
        mean: g.mean,
        std: g.std,
        bf16: g.round_bf16,
    })
}
