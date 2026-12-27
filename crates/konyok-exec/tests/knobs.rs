// SPDX-License-Identifier: Apache-2.0

//! 6Kx: every legacy name of konyok-exec gives the value of its site's rule
//! (`tools/gates/knobs/konyok-exec.fields.tsv`; the groups are private to the crate, the test
//! device group lives in `common`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

#[test]
fn legacy_vectors() {
    common::link();
    let _ = common::device_name;
    konyok_config::testing::check_tsv(include_str!(
        "../../../tools/gates/knobs/konyok-exec.fields.tsv"
    ))
    .unwrap();
}
