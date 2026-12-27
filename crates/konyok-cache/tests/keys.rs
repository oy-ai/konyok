// SPDX-License-Identifier: Apache-2.0

//! M3 W5-04: position keys over text and media spans, and their file encoding.
#![allow(clippy::unwrap_used)]

use konyok_cache::disk::{DiskKey, KEY_BYTES};
use konyok_cache::keys::{Key, prompt_keys};
use konyok_media::{Media, Pre};

fn img(key: u64, n_tokens: usize) -> Media {
    Media {
        key,
        n_tokens,
        pre: Pre {
            entries: Vec::new(),
            tiles: [1, 1],
            overview: None,
        },
        lead: Vec::new(),
        tail: Vec::new(),
        pad: 0,
        grid: [1, n_tokens as u32],
    }
}

#[test]
fn media_rows_replace_their_placeholders() {
    let (a, b) = (img(0xfeed, 3), img(0xbeef, 2));
    let k = prompt_keys(&[5, 0, 0, 0, 6, 0, 0, 7], &[(1, &a), (5, &b)]).unwrap();
    use Key::{Img, Tok};
    assert_eq!(
        k,
        [
            Tok(5),
            Img(0xfeed, 0),
            Img(0xfeed, 1),
            Img(0xfeed, 2),
            Tok(6),
            Img(0xbeef, 0),
            Img(0xbeef, 1),
            Tok(7)
        ]
    );
    let k2 = prompt_keys(&[5, 9, 0, 0, 0, 6], &[(2, &a)]).unwrap();
    assert_ne!(k2[2], Tok(0));
    assert_ne!(k[..3], k2[..3]);
}

#[test]
fn bad_spans_are_refused() {
    let a = img(1, 3);
    assert!(prompt_keys(&[0; 4], &[(2, &a)]).is_err(), "past the prompt");
    assert!(
        prompt_keys(&[0; 8], &[(0, &a), (2, &a)]).is_err(),
        "overlap"
    );
    assert!(
        prompt_keys(&[0; 8], &[(4, &a), (0, &a)]).is_err(),
        "out of order"
    );
}

#[test]
fn keys_round_trip_through_their_encoding() {
    for k in [
        Key::Tok(0),
        Key::Tok(u32::MAX),
        Key::Img(u64::MAX, 7),
        Key::Img(0, 0),
    ] {
        assert_eq!(Key::decode(&k.encode()), Some(k));
    }
    assert_ne!(Key::Tok(0).encode(), Key::Img(0, 0).encode());
    assert_eq!(Key::decode(&[9; KEY_BYTES]), None);
}
