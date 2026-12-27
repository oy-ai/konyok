// SPDX-License-Identifier: Apache-2.0

//! M6 6P02: every `models/locks/<mdf id>.<device class>.lock` is registered in
//! `konyok_mdf::LockRegistry` under its file stem, names a compiled-in MDF, and its `mdf` / `device`
//! header lines agree with the name (format: `konyok_plan::lock`, 6P00).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_mdf::{LockRegistry, MdfRegistry};

#[test]
fn every_lock_file_is_registered() {
    let _ = konyok_models::lock_count();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/locks");
    let mut files: Vec<String> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .strip_suffix(".lock")
                        .map(String::from)
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    let mut ids: Vec<String> = LockRegistry::all()
        .iter()
        .map(|l| l.def().id.to_string())
        .collect();
    ids.sort();
    assert_eq!(ids, files);
    LockRegistry::validate().unwrap();
}

#[test]
fn every_lock_names_its_mdf_and_device() {
    for l in LockRegistry::all() {
        let d = l.def();
        let (mdf, device) =
            d.id.split_once('.')
                .unwrap_or_else(|| panic!("{}: want <mdf id>.<device class>", d.id));
        assert!(
            MdfRegistry::get(mdf).is_some(),
            "{}: no compiled-in MDF {mdf}",
            d.id
        );
        let line = |k: &str| {
            d.text
                .lines()
                .find_map(|x| x.strip_prefix(k).map(str::trim))
                .unwrap_or_else(|| panic!("{}: no `{k}` line", d.id))
        };
        assert_eq!(
            line("mdf ").split_whitespace().next(),
            Some(mdf),
            "{}",
            d.id
        );
        assert_eq!(line("device "), device, "{}", d.id);
    }
}
