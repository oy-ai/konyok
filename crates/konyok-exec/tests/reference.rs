// SPDX-License-Identifier: Apache-2.0

//! E08: the host interpreter over `Brick::eval` agrees with the graph model (F32 profile) on the
//! last row's logits (was: with the plugins, deleted after tag `plugin-ref-v0`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::NumericsProfile;

fn agrees(arch: &'static str) {
    let path = tiny(arch, false);
    let (src, r) = resolved(arch, &path);
    let mut g = konyok_ir::build::types(&r).unwrap();
    konyok_ir::build::weights(&mut g, &r).unwrap();
    konyok_ir::build::states(&mut g).unwrap();
    let model = load_graph(arch, &path, &tiny_opts(NumericsProfile::F32));
    let lm = model.as_causal_lm().unwrap();
    let ids = prompt(9, 277);
    let want = forward(lm, &[(&ids, false)], &mut [&mut new_cache(lm)]).remove(0);
    let got = konyok_exec::reference::eval_graph(&g, &r, src.as_ref(), &ids).unwrap();
    assert_eq!(got.len(), want.len(), "{arch}: one row of logits");
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(worst <= 1e-3, "{arch}: |Δ| {worst}");
}

#[test]
fn reference_toyllama() {
    agrees("toyllama");
}

#[test]
fn reference_qwen3() {
    agrees("qwen3");
}

#[test]
fn reference_qwen35() {
    agrees("qwen35");
}

#[test]
fn reference_qwen35moe() {
    agrees("qwen35moe");
}
