// SPDX-License-Identifier: Apache-2.0

//! R01–R03: with the defaults (`exec.graph_replay` = `on`: CUDA devices only) decode replays on
//! CUDA and never elsewhere, and the logits are those of the eager path. The strict test (replay on, bits equal to
//! eager on CUDA) is `replay_cuda.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_graph::CausalLm;
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;

fn decode(lm: &dyn CausalLm, graph: bool) -> Vec<Vec<u32>> {
    hg::set_mode(Some(graph));
    let mut c = new_cache(lm);
    let mut out = forward(lm, &[(&prompt(9, 277), false)], &mut [&mut c]);
    for j in 0..12u32 {
        out.extend(forward(lm, &[(&[j * 7 % 277], false)], &mut [&mut c]));
    }
    hg::set_mode(None);
    out.iter()
        .map(|v| v.iter().map(|x| x.to_bits()).collect())
        .collect()
}

#[test]
fn default_replays_on_cuda_only_and_equals_eager() {
    let over = [
        ("qwen35.ssm.state_size", 32),
        ("qwen35.ssm.inner_size", 128),
    ];
    let g = load_graph(
        "qwen35",
        &tiny_with("qwen35", true, "-d32", &over),
        &tiny_opts(NumericsProfile::F32),
    );
    let lm = g.as_causal_lm().unwrap();
    let on = decode(lm, true);
    assert_eq!(on, decode(lm, false));
    let (device, _) = dev();
    if hg::is_cuda(&device) {
        assert!(
            hg::replays() > 0,
            "no step was replayed on {} with the default knobs",
            device_name()
        );
    } else {
        assert_eq!(
            hg::replays(),
            0,
            "a step was replayed on {} with the default knobs",
            device_name()
        );
    }
}
