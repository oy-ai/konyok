// SPDX-License-Identifier: Apache-2.0

//! W2-18: attachments on the headers of `ds-t4-dsp` (DSpark) and `q4-t8` (in-file MTP): the
//! draft calls emit the recorded launches (oracle b).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn dspark() {
    m3::full_kinds("ds-t4-dsp", &["draft"]);
}

#[test]
fn mtp_in_file() {
    m3::full_kinds("q4-t8", &["draft"]);
}

#[test]
fn wrong_kind_is_refused() {
    let rw = m3::row("q4-t8");
    let mut m = rw.model();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/m3/q4-t8");
    let src = m3::header(&dir.join("header.json"));
    assert!(
        konyok_exec::plan::attach::open(&mut m, konyok_mdf::schema::AttachKind::Vision, src)
            .is_err()
    );
}
