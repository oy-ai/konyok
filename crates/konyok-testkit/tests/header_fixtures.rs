// SPDX-License-Identifier: Apache-2.0

//! `fixtures/headers/{toy-flex,tiny-qwen35-flex,tiny-laya-flex}.json`: the headers of the tiny synthetic checkpoints
//! (seed 1), checked against a fresh `header::to_json`. `KONYOK_FIXTURES_UPDATE=1` rewrites them.
#![allow(clippy::expect_used, clippy::panic)]

use konyok_loader::header;
use konyok_testkit::tiny;
use std::path::Path;

fn check(row: &str, model: &Path) {
    let fx =
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../fixtures/headers/{row}.json"));
    let src = konyok_loader::open_weights(model).expect("open tiny checkpoint");
    let fresh = header::to_json(src.as_ref()).expect("to_json");
    if konyok_testkit::knobs::test::get().fixtures_update {
        std::fs::write(&fx, &fresh).expect("write fixture");
    }
    let want =
        std::fs::read_to_string(&fx).unwrap_or_else(|e| panic!("{row}: {}: {e}", fx.display()));
    assert_eq!(
        fresh, want,
        "{row}: fixture is stale (KONYOK_FIXTURES_UPDATE=1 to rewrite)"
    );
}

#[test]
fn tiny_headers_match_their_fixtures() {
    let d = tiny::scratch_dir("header-fixtures");
    let q = tiny::qwen35::write(&d, 1).expect("tiny qwen35");
    check("toy-flex", &q);
    check("tiny-qwen35-flex", &q);
    check(
        "tiny-laya-flex",
        &tiny::laya::write(&d, 1).expect("tiny laya"),
    );
    tiny::cleanup(&d);
}
