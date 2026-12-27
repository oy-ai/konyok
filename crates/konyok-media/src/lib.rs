// SPDX-License-Identifier: Apache-2.0

#![doc = include_str!("../README.md")]
#![allow(missing_docs)]
#![deny(unsafe_code)]

mod decode;
mod plan;
mod pre;
mod resize;
mod stb;

pub use decode::{MAX_DECODE_PIXELS, decode};
pub use plan::plan;
pub use pre::preprocess;
pub use resize::resize;

use konyok_core::Result;

/// An RGB8 image (row-major, 3 bytes per pixel, alpha dropped).
#[derive(Clone, PartialEq, Eq)]
pub struct Rgb {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
}

impl std::fmt::Debug for Rgb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Rgb({}x{})", self.w, self.h)
    }
}

/// Resampling filter (mtmd `resize_algo`): Pillow-exact, or torchvision's antialiased uint8 resize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
    TorchBilinear,
    TorchBicubic,
}

/// How an aspect-preserving resize fills the target (mtmd `pad_style`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pad {
    /// Stretch to the target.
    None,
    /// Contain-resize, pad offsets rounded up.
    Ceil,
    /// Contain-resize, offsets rounded to nearest (Pillow `ImageOps.pad`; `pad_grid`'s paste).
    Nearest,
}

/// The grid plan (§2.9), in multiples of `patch · merge` unless stated.
#[derive(Debug, Clone, PartialEq)]
pub enum Plan {
    /// deepseek41v: min-pixel upscale, cap on the whole token block, contain-resize, centred pad.
    PadGrid { min_pixels: u64, max_tokens: u32 },
    /// Qwen / gemma4 (`calc_size_preserved_ratio`): both sides rounded, area inside the bounds.
    SmartResize {
        min_pixels: u64,
        max_pixels: u64,
        round_half_even: bool,
    },
    /// One `size` × `size` image.
    Fixed { size: u32 },
    /// llava-uhd slices: ≤ `max` tiles of about `size`, plus an overview (`max` ≤ 64).
    Tiles { size: u32, max: u32 },
}

/// Preprocessing parameters (from the mmproj metadata and the MDF `preprocess` block).
#[derive(Debug, Clone, PartialEq)]
pub struct Preprocess {
    pub patch: u32,
    pub merge: u32,
    pub plan: Plan,
    pub filter: Filter,
    pub pad: Pad,
    pub pad_color: [u8; 3],
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Round the normalized values to bf16 (deepseek41v).
    pub bf16: bool,
}

/// A planned grid: mtmd's `mtmd_image_preproc_out` shape, without the pixels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grid {
    /// Encoder images in order, `[w, h]` pixels each (one, except for tiles).
    pub entries: Vec<[u32; 2]>,
    /// Tile columns and rows; `[0, 0]` without tiles.
    pub tiles: [u32; 2],
    /// The tiles' overview image, `[w, h]`.
    pub overview: Option<[u32; 2]>,
}

/// One normalized encoder image: `w` × `h`, RGB-interleaved f32 rows (mtmd `clip_image_f32`).
#[derive(Clone, PartialEq)]
pub struct Img {
    pub w: u32,
    pub h: u32,
    pub data: Vec<f32>,
}

impl std::fmt::Debug for Img {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Img({}x{})", self.w, self.h)
    }
}

/// The preprocessed image: entries in [`Grid`] order, plus the overview of a tiled plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Pre {
    pub entries: Vec<Img>,
    pub tiles: [u32; 2],
    pub overview: Option<Img>,
}

/// An image prepared by [`VisionEncoder::prepare`], typed.
#[derive(Debug, Clone)]
pub struct Media {
    /// Content identity: a hash of the decoded pixels (encoder rows are cached by it).
    pub key: u64,
    /// Embedding rows it becomes in the language model (markers and newlines included).
    pub n_tokens: usize,
    pub pre: Pre,
    /// Token ids before and after the rows (mtmd `img_beg` / `img_end`).
    pub lead: Vec<u32>,
    pub tail: Vec<u32>,
    /// The id of a row's placeholder token (the language model's image token).
    pub pad: u32,
    /// Rows and columns of the injected grid.
    pub grid: [u32; 2],
}

/// Encoder output: `n` rows of `dim` f32, in the injected layout.
#[derive(Clone, PartialEq)]
pub struct Rows {
    pub n: usize,
    pub dim: usize,
    pub data: Vec<f32>,
    /// Rows and columns of the injected grid.
    pub grid: [u32; 2],
}

impl std::fmt::Debug for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Rows({}x{})", self.n, self.dim)
    }
}

/// A vision encoder behind `attach` (kind `vision`): host preparation on the request thread,
/// the encode on the model's executor.
pub trait VisionEncoder: Send + Sync {
    /// Decode and preprocess an image file.
    fn prepare(&self, bytes: &[u8]) -> Result<Media>;
    /// The embedding rows of a prepared image (`m.n_tokens` of them).
    fn encode(&self, m: &Media) -> Result<Rows>;
}
