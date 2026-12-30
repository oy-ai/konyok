// SPDX-License-Identifier: Apache-2.0

//! V01: decoded pixels bit-identical to mtmd's stb_image on the four images.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation
)]
use crate::golden;

use konyok_core::ErrorKind;
use konyok_media::decode;

#[test]
fn decodes_like_mtmd() {
    let g = golden::goldens();
    for (name, im) in g["images"].as_object().unwrap() {
        let rgb = decode(&golden::image_bytes(&g, name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            (u64::from(rgb.w), u64::from(rgb.h)),
            (im["w"].as_u64().unwrap(), im["h"].as_u64().unwrap()),
            "{name}"
        );
        assert_eq!(
            golden::sha_u8(&rgb.px),
            im["rgb_sha256"].as_str().unwrap(),
            "{name}: pixels"
        );
    }
}

#[test]
fn decodes_webp() {
    let rgb = decode(&std::fs::read(golden::dir().join("photo.webp")).unwrap()).unwrap();
    assert_eq!((rgb.w, rgb.h, rgb.px.len()), (1024, 768, 1024 * 768 * 3));
}

#[test]
fn rejects_garbage() {
    for bad in [&b""[..], b"not an image", b"RIFF\0\0\0\0WEBPVP8 "] {
        assert_eq!(decode(bad).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}

/// A file of 41 bytes that claims 16000 x 16000 pixels is refused by its header: nothing of that
/// size is allocated.
#[test]
fn the_header_of_an_image_bomb_is_enough_to_refuse_it() {
    let side = 16_000u32.to_be_bytes();
    let mut file = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR".to_vec();
    file.extend(side);
    file.extend(side);
    file.extend([8, 2, 0, 0, 0, 0, 0, 0, 0]);
    file.extend(b"\x00\x00\x00\x04IDAT");
    let error = decode(&file).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(error.to_string().contains("16000x16000"), "{error}");
}
