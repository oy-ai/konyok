// SPDX-License-Identifier: Apache-2.0

//! V14-08: `MaskSpec::until`, non-causal spans: a causal query inside `[s, e)` sees keys up to `e`
//! (llama.cpp's gemma4v image chunk decoded with causal attention off: hh fork 1f6ad5da
//! `tools/mtmd/mtmd.cpp:2107–2119`, `src/llama-kv-cache.cpp:1846–1850`); the sliding window still
//! counts back from the query (`:1862–1866`); outside the spans nothing changes.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_attn::MaskSpec;

#[test]
fn until_spans_open_the_image() {
    let m = MaskSpec {
        until: vec![(4, 8), (10, 12)],
        ..MaskSpec::causal()
    };
    let c = MaskSpec::causal();
    for p in 0..14 {
        let want = match p {
            4..=7 => (0, 8),
            10..=11 => (0, 12),
            _ => c.key_range(0, p, 20),
        };
        assert_eq!(m.key_range(0, p, 20), want, "p {p}");
        assert_eq!(m.key_range(0, p, 6).1, want.1.min(6), "p {p} n 6");
    }
    let w = MaskSpec {
        sliding_window: Some(3),
        until: vec![(4, 8)],
        ..MaskSpec::causal()
    };
    assert_eq!(w.key_range(0, 5, 20), (3, 8));
    assert_eq!(w.key_range(0, 9, 20), (7, 10));
    let b = MaskSpec {
        until: vec![(4, 8)],
        ..MaskSpec::bidirectional()
    };
    assert_eq!(b.key_range(0, 5, 20), (0, 20));
    assert!(m.allows(0, 4, 7) && !m.allows(0, 4, 8) && !m.allows(0, 3, 4));
    assert_eq!(
        MaskSpec {
            until: vec![],
            ..MaskSpec::causal()
        },
        MaskSpec::causal()
    );
}
