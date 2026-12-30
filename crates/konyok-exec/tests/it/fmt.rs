// SPDX-License-Identifier: Apache-2.0

//! W1-08: [`Fmt`] equals the old engines' (the retired deepseek41 `metal/msl.rs:12–53`) on every
//! ggml type. The old values are frozen in `fixtures/msl/fmt.tsv` (one line per supported ggml type:
//! `ty tag nr ksplit threads tiles(rows = 1|7|4096|129280)`, after a `nsg NSG NSG_KS` line).

#![cfg(target_vendor = "apple")]

use konyok_exec::metal::fmt::{Fmt, NSG, NSG_KS};

#[test]
fn as_the_old_one() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/msl/fmt.tsv");
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    assert_eq!(
        lines.next().unwrap(),
        format!("nsg {NSG} {NSG_KS}"),
        "NSG, NSG_KS"
    );
    let mut seen = Vec::new();
    for l in lines {
        let f: Vec<&str> = l.split('\t').collect();
        let ty: u32 = f[0].parse().unwrap();
        let a = Fmt::of_ggml(ty).unwrap_or_else(|| panic!("ggml type {ty}: no Fmt"));
        seen.push(ty);
        assert_eq!(a.tag(), f[1]);
        assert_eq!(format!("{:?}", a.nr()), f[2], "{}", a.tag());
        assert_eq!(format!("{:?}", a.ksplit()), f[3], "{}", a.tag());
        assert_eq!(format!("{:?}", a.threads()), f[4], "{}", a.tag());
        let tiles: Vec<String> = [1, 7, 4096, 129_280]
            .iter()
            .map(|r| format!("{:?}", a.tiles(*r)))
            .collect();
        assert_eq!(tiles.join("|"), f[5], "{}", a.tag());
    }
    for ty in 0..64 {
        assert_eq!(
            Fmt::of_ggml(ty).is_some(),
            seen.contains(&ty),
            "ggml type {ty}"
        );
    }
    assert_eq!(Fmt::of_ggml(30), Some(Fmt::Bf16));
    assert!(seen.len() > 3);
}
