// SPDX-License-Identifier: Apache-2.0

//! T-KC ( §3.2): every legacy name of konyok-model-laya gives the value of its site's rule
//! (`tools/gates/knobs/konyok-model-laya.fields.tsv`), and every group's defaults are an empty table's.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_config::Section;
use konyok_model_laya::knobs::laya::Laya;

const TSV: &str = include_str!("../../../tools/gates/knobs/konyok-model-laya.fields.tsv");

#[test]
fn legacy_vectors() {
    konyok_config::testing::check_tsv(TSV).unwrap();
}

#[test]
fn every_legacy_name_has_a_row() {
    for f in [Laya::fields()].concat() {
        if let Some((name, _)) = &f.legacy {
            let row = TSV.lines().any(|l| l.split('\t').nth(1) == Some(name));
            assert!(row, "no fields.tsv row for {name}");
        }
    }
}

#[test]
fn defaults_from_an_empty_table() {
    let t = konyok_config::toml::Table::new();
    assert_eq!(Laya::from_table(&t).unwrap(), Laya::default());
}
