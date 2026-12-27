// SPDX-License-Identifier: Apache-2.0

//! T-KC ( §3.2): every legacy name of konyok-quant gives the value of its site's
//! rule (`tools/gates/knobs/konyok-quant.fields.tsv`), and every group's defaults are its sites'.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_config::Section;
use konyok_quant::knobs::{bench::Bench, gemm::Gemm, gemv::Gemv, kq::Kq, moe::Moe, plain::Plain};

#[test]
fn legacy_vectors() {
    konyok_config::testing::check_tsv(include_str!(
        "../../../tools/gates/knobs/konyok-quant.fields.tsv"
    ))
    .unwrap();
}

#[test]
fn every_legacy_name_has_a_row() {
    let tsv = include_str!("../../../tools/gates/knobs/konyok-quant.fields.tsv");
    let fields = [
        Gemv::fields(),
        Gemm::fields(),
        Kq::fields(),
        Moe::fields(),
        Plain::fields(),
    ]
    .concat();
    for f in fields {
        if let Some((name, _)) = &f.legacy {
            assert!(
                tsv.lines().any(|l| l.split('\t').nth(1) == Some(name)),
                "no fields.tsv row for {name}"
            );
        }
    }
}

#[test]
fn defaults_from_an_empty_table() {
    let t = konyok_config::toml::Table::new();
    assert_eq!(Gemv::from_table(&t).unwrap(), Gemv::default());
    assert_eq!(Gemm::from_table(&t).unwrap(), Gemm::default());
    assert_eq!(Kq::from_table(&t).unwrap(), Kq::default());
    assert_eq!(Moe::from_table(&t).unwrap(), Moe::default());
    assert_eq!(Plain::from_table(&t).unwrap(), Plain::default());
    assert_eq!(Bench::from_table(&t).unwrap(), Bench::default());
    assert!(
        Bench::fields().iter().all(|f| f.env_only),
        "quant.bench is env only"
    );
    assert_eq!(Bench::default().tokens, 512);
    let g = Gemv::default();
    assert!(g.lv && g.pf_s && !g.pf_m && g.seg32 && g.force.is_none());
    assert_eq!(g.rpw4_from, 32_768);
    let m = Gemm::default();
    assert!(!m.mma && m.sg && m.half_xt && m.tops_group && !m.tops_v1);
    assert_eq!(m.q8_depth, 0);
    let k = Kq::default();
    assert_eq!(
        (k.nr_q8, k.nr_q4k, k.nsg, k.nsg_ks, k.stage),
        (1, 2, 2, 4, 4)
    );
    assert!(k.q8v && k.sg_xt && k.dsk_const && !k.cube_db && k.cube.is_none());
    let e = Moe::default();
    assert!(e.q8vec && e.q8_direct && !e.portable && !e.q8s_bps && e.int8.is_none());
    let p = Plain::default();
    assert!(p.many && p.skinny && p.uni_f16 && p.uni_tune);
    assert!(p.gemm_q8.is_none());
}
