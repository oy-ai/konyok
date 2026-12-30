// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The half-activation prefill GEMM (`TopsSelect::Half`) on a tiny 2-bit hybrid checkpoint, with
//! FFN activations inside and far above the range of a half. It runs the GEMM on a
//! Mac with matrix units; elsewhere the selection has no effect and both sides are the same kernel.

konyok_backend::with_cube! {
    use crate::common;
    use common::*;
    use konyok_ops::NumericsProfile;
    use konyok_ops::tensor::PROLOGUE_BLOCK;
    use konyok_quant::cube::tensor_ops::{TopsSelect, with_selected};
    use konyok_testkit::tiny::qwen35::{Qwen35Dims, gguf, tensors};
    use std::path::PathBuf;

    const VOCAB: usize = 277;
    const PROMPT: usize = 48;
    const SEED: u64 = 11;

    /// Every matmul input a multiple of the fused producers' block.
    fn widen(dims: &mut Qwen35Dims) {
        dims.n_embd = PROLOGUE_BLOCK;
        dims.n_ff = 2 * PROLOGUE_BLOCK;
        dims.n_head = 4;
        dims.head_dim = PROLOGUE_BLOCK / 4;
        dims.n_k = 2;
        dims.n_v = 8;
        dims.d_state = PROLOGUE_BLOCK / 8;
        dims.head_v = PROLOGUE_BLOCK / 8;
        dims.hadamard_block = PROLOGUE_BLOCK;
    }

    /// A [`widen`]ed model file with a negative state decay and the FFN input norm times `gain` (the gated product grows with its square).
    fn checkpoint(gain: f32) -> PathBuf {
        let mut dims = Qwen35Dims::default();
        widen(&mut dims);
        let mut image = gguf(&dims, SEED).unwrap();
        for (name, _, _, bytes) in tensors(&dims, SEED) {
            let decay = name.ends_with("ssm_a");
            if !decay && !name.ends_with("post_attention_norm.weight") {
                continue;
            }
            let start = image
                .windows(bytes.len())
                .position(|window| window == bytes)
                .unwrap();
            for value in image[start..start + bytes.len()].chunks_exact_mut(4) {
                let old = f32::from_le_bytes(value.try_into().unwrap());
                let new = if decay { -old.abs() - 0.1 } else { old * gain };
                value.copy_from_slice(&new.to_le_bytes());
            }
        }
        let dir = konyok_testkit::tiny::scratch_dir("konyok-exec-half-prefill");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("gain-{gain}.gguf"));
        std::fs::write(&path, image).unwrap();
        path
    }

    /// The largest difference of `got` from `want` relative to the largest `want`.
    fn relative_gap(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        assert!(want.iter().all(|value| value.is_finite()), "reference");
        let scale = want.iter().fold(0f32, |peak, value| peak.max(value.abs()));
        got.iter()
            .zip(want)
            .map(|(got, want)| {
                if got.is_finite() {
                    (got - want).abs() / scale
                } else {
                    f32::INFINITY
                }
            })
            .fold(0f32, f32::max)
    }

    #[test]
    fn half_prefill_is_finite_and_close_to_the_accurate_gemm() {
        common::region::on_cube(check_half_prefill);
    }

    fn check_half_prefill() {
        for gain in [1.0, 300.0] {
            let model = load_graph(
                "qwen35",
                &checkpoint(gain),
                &tiny_opts(NumericsProfile::F32),
            );
            let lm = model.as_causal_lm().unwrap();
            let ids = prompt(PROMPT, VOCAB);
            let prefill = |select: TopsSelect| {
                with_selected(select, || {
                    let mut cache = new_cache(lm);
                    forward(lm, &[(&ids, true)], &mut [&mut cache]).remove(0)
                })
            };
            let accurate = prefill(TopsSelect::HiLo);
            for case in 0..2 {
                let gap = relative_gap(&prefill(TopsSelect::Half), &accurate);
                eprintln!("gain {gain} case {case}: {gap:e} of the largest logit");
                assert!(gap <= 1e-2, "gain {gain} case {case}: {gap}");
            }
        }
    }
}
