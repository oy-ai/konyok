// SPDX-License-Identifier: Apache-2.0

//! Arbitrary bytes through the GGUF reader: parse, then read every tensor and touch both ends of its
//! slice, and check the invariants the rest of the engine relies on (docs/security.md): every shape
//! dimension >= 1 and the element count fits in an i64.
#![no_main]

use konyok_core::SharedBytes;
use konyok_loader::gguf::GgufFile;
use konyok_loader::source::WeightSource;
use libfuzzer_sys::fuzz_target;
use std::path::Path;

fuzz_target!(|data: &[u8]| {
    let Ok(g) = GgufFile::from_bytes(Path::new("fuzz.gguf"), SharedBytes::from_vec(data.to_vec()))
    else {
        return;
    };
    let _ = g.metadata();
    for (name, info) in g.tensor_infos() {
        assert!(!info.ne.is_empty() && info.ne.len() <= 4, "{name}");
        let n = info
            .ne
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d))
            .expect("element count overflows");
        assert!(n >= 1 && n <= i64::MAX as u64);
        if let Ok(t) = g.tensor(name) {
            let s = t.bytes.as_slice();
            if let (Some(a), Some(b)) = (s.first(), s.last()) {
                std::hint::black_box(a ^ b);
            }
            assert_eq!(t.shape.iter().product::<usize>() as u64, n);
        }
    }
    // tensors never overlap
    let mut spans: Vec<(u64, u64)> = g
        .tensor_infos()
        .values()
        .filter_map(|t| t.n_bytes.map(|n| (t.offset, t.offset + n)))
        .collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        assert!(w[0].1 <= w[1].0, "overlap {w:?}");
    }
});
