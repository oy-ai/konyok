// SPDX-License-Identifier: Apache-2.0

//! W1-03: write masks, the rows of the old `write_mask`; every kernel name of the N04 traces
//! (`fixtures/m3/*/dispatch.jsonl`) gets a mask inside its buffers or "all written" (`u32::MAX`).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

use konyok_exec::metal::wmask;
use std::path::Path;

#[test]
fn old_rows() {
    for f in [wmask::ds, wmask::q] {
        assert_eq!(
            f("router_route", 8),
            (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6)
        );
        assert_eq!(
            f("hc_post_dn", 13),
            (1 << 5) | (1 << 7) | (1 << 8) | (1 << 12)
        );
        assert_eq!(f("attn_fd", 8), (1 << 6) | (1 << 7));
        assert_eq!(f("gemv_q8_0", 4), 1 << 3);
        assert_eq!(f("gemm_id_q4_k", 8), (1 << 3) | (1 << 6));
        assert_eq!(f("no_such_kernel", 3), u32::MAX);
    }
    assert_eq!(wmask::ds("gemv2_q8_0", 5), (1 << 4) | (1 << 3));
    assert_eq!(wmask::ds("topk", 4), (1 << 1) | (1 << 2));
}

#[test]
fn every_traced_name() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/m3");
    let mut n = 0;
    for row in std::fs::read_dir(&dir).unwrap() {
        let row = row.unwrap().path();
        let q = row.file_name().unwrap().to_str().unwrap().starts_with('q');
        let Ok(text) = std::fs::read_to_string(row.join("dispatch.jsonl")) else {
            continue;
        };
        for l in text.lines() {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            let Some(name) = v["name"].as_str() else {
                continue;
            };
            let nb = v["buffers"].as_array().unwrap().len();
            let m = if q {
                wmask::q(name, nb)
            } else {
                wmask::ds(name, nb)
            };
            assert!(
                m == u32::MAX || m >> nb == 0,
                "{name}: mask {m:#x} past {nb} buffers"
            );
            n += 1;
        }
    }
    assert!(n > 0, "no traces under {}", dir.display());
}
