// SPDX-License-Identifier: Apache-2.0

//! V01: image file → RGB8. stb_image through `csrc/stb_media.c` (`konyok_media_load`,
//! `konyok_media_stbi_image_free`, `konyok_media_stbi_failure_reason`) for PNG/JPEG/GIF/BMP/TGA/PSD/HDR/PNM,
//! as mtmd; WebP with `image-webp`. Source: deepseek41 `vision/mod.rs` 124–176 at 4c1df10.

use crate::{Rgb, stb::load_image};
use konyok_core::{Error, Result};

/// Largest image accepted (pixels). The size in the file's header is checked before anything is
/// decoded: a file of a few kilobytes can name an image of gigabytes.
pub const MAX_DECODE_PIXELS: usize = 1 << 27;

/// Decodes an image file to RGB8; more than [`MAX_DECODE_PIXELS`] or an empty image is an error.
pub fn decode(bytes: &[u8]) -> Result<Rgb> {
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return decode_webp(bytes);
    }
    let (w, h, px) = load_image(bytes)?;
    Ok(Rgb {
        w: w as u32,
        h: h as u32,
        px,
    })
}

/// The pixel count of a `width` x `height` image; none or more than [`MAX_DECODE_PIXELS`] is an
/// error.
pub(crate) fn in_range(width: usize, height: usize) -> Result<usize> {
    match width.saturating_mul(height) {
        pixels @ 1..=MAX_DECODE_PIXELS => Ok(pixels),
        _ => Err(Error::InvalidInput(format!(
            "image of {width}x{height} pixels is out of range"
        ))),
    }
}

fn decode_webp(bytes: &[u8]) -> Result<Rgb> {
    let mut d = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes))
        .map_err(|e| Error::InvalidInput(format!("webp: {e}")))?;
    let (w, h) = d.dimensions();
    let (w, h) = (w as usize, h as usize);
    in_range(w, h)?;
    let alpha = d.has_alpha();
    let mut buf = vec![
        0u8;
        d.output_buffer_size()
            .ok_or_else(|| Error::InvalidInput("webp: size".into()))?
    ];
    d.read_image(&mut buf)
        .map_err(|e| Error::InvalidInput(format!("webp: {e}")))?;
    let px = if alpha {
        buf.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect()
    } else {
        buf
    };
    Ok(Rgb {
        w: w as u32,
        h: h as u32,
        px,
    })
}
