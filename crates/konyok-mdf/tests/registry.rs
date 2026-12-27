// SPDX-License-Identifier: Apache-2.0

//! C4: `mdf_model!` registers a compiled-in MDF in `MdfRegistry` (contract code, no task).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_mdf::MdfRegistry;

konyok_mdf::mdf_model!("toy_registered", 2, "data/toy.mdf.yaml");

#[test]
fn the_macro_registers() {
    let m = MdfRegistry::get("toy_registered").unwrap();
    let d = m.def();
    assert_eq!((d.id, d.rev), ("toy_registered", 2));
    assert!(d.yaml.contains("id: toy"));
    MdfRegistry::validate().unwrap();
}
