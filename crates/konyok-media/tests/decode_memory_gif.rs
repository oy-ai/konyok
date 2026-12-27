// SPDX-License-Identifier: Apache-2.0

//! A GIF decoder keeps three canvases, so the pixel limit allows more than the picture itself.
#![allow(clippy::unwrap_used)]
mod peak;

#[test]
fn the_header_of_a_gif_does_not_take_a_gigabyte() {
    let side = 11_585u16.to_le_bytes();
    let mut file = b"GIF89a".to_vec();
    file.extend(side);
    file.extend(side);
    file.extend([0, 0, 0, 0x3b]);
    let before = peak::bytes();
    let decoded = konyok_media::decode(&file).map(|image| (image.w, image.h));
    let grown = peak::bytes() - before;
    assert!(
        grown < 1 << 30,
        "a file of {} bytes took {} MiB ({decoded:?})",
        file.len(),
        grown >> 20
    );
}
