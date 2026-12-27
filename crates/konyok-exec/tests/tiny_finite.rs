// SPDX-License-Identifier: Apache-2.0

//! Row TINY-A (plans konyok-modeldef, 2026-12-09): the tiny qwen35 / qwen35moe checkpoints of
//! `konyok_mdf::tiny` stay finite on long prompts. Today a prefill of ~58+ tokens turns NaN in the
//! plugin, the graph model and the host reference alike (first non-finite tap: `final_output` of
//! layer 1, the GDN): the generator writes the GDN's `ssm_a` like any vector (1 ± 0.1), but a
//! real file stores `-exp(A_log)` (negative), so the decay `exp(a · softplus(..))` exceeds 1 and
//! the state grows every token. Accept: `cargo test -p konyok-exec --test tiny_finite`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_graph::LoadOptions;
use konyok_ops::NumericsProfile;

const VOCAB: usize = 277;

fn finite(arch: &'static str) {
    let path = tiny(arch, false);
    let o = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    let ids = prompt(128, VOCAB);
    let g = load_graph(arch, &path, &o);
    let lm = g.as_causal_lm().unwrap();
    let mut c = new_cache(lm);
    let out = forward(lm, &[(&ids, false)], &mut [&mut c]).remove(0);
    assert!(out.iter().all(|x| x.is_finite()), "{arch}: graph logits");
    let (src, r) = resolved(arch, &path);
    let mut gr = konyok_ir::build::types(&r).unwrap();
    konyok_ir::build::weights(&mut gr, &r).unwrap();
    konyok_ir::build::states(&mut gr).unwrap();
    let want = konyok_exec::reference::eval_graph(&gr, &r, src.as_ref(), &ids).unwrap();
    assert!(
        want.iter().all(|x| x.is_finite()),
        "{arch}: reference logits"
    );
}

#[test]
fn qwen35_long_prompt() {
    finite("qwen35");
}

#[test]
fn qwen35moe_long_prompt() {
    finite("qwen35moe");
}
