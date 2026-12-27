// SPDX-License-Identifier: Apache-2.0

//! C4: every compiled-in MDF parses and validates, and its registered id and rev agree with the
//! document. Fails while M1-01..03 are stubs, as soon as a model file exists.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_mdf::{Limits, MdfRegistry};

#[test]
fn every_model_file_is_registered() {
    let _ = konyok_models::count();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let files = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".mdf.yaml"))
                .count()
        })
        .unwrap_or(0);
    assert_eq!(MdfRegistry::all().len(), files);
    MdfRegistry::validate().unwrap();
}

#[test]
fn every_model_validates() {
    for m in MdfRegistry::all() {
        let d = m.def();
        let doc = konyok_mdf::yaml::parse(d.yaml, &Limits::DEFAULT)
            .unwrap_or_else(|e| panic!("{}: {e}", d.id));
        let mdf = konyok_mdf::schema::from_node(&doc).unwrap_or_else(|e| panic!("{}: {e}", d.id));
        assert_eq!(mdf.id, d.id);
        assert_eq!(mdf.rev.unwrap_or(0), d.rev, "{}", d.id);
    }
}
