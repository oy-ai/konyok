// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `konyok_exec::cube::CubeBatch`: one Cube step advances every live sequence. On the tiny
//! checkpoints, 1, 2 and 4 sequences with prompts of different lengths decode together through
//! one kept plan per call class; each sequence's greedy tokens equal the tokens it produces alone
//! (one `cube_logits` call per step, a fresh plan each), and a sequence that joins or leaves the
//! batch mid-run leaves the others unchanged. The aggregate decode speed of the batched steps and
//! of the same sequences stepped one call each is printed (informative; equality is the gate).
//!
//! Runs on a CubeCL device (`KONYOK_EXEC_DEVICE=cpu --features konyok-backend/cube-cpu
//! --test-threads=1`); on a device that is not a CubeCL device (the default `flex`) the tests
//! report that and pass.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

konyok_backend::with_cube! {
    use crate::common;
    use common::region::CubeSide;
    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_cache::contiguous::ContiguousSequenceCache;
    use konyok_exec::cube::{self, CubeBatch};
    use konyok_graph::{CausalLm, LoadOptions, SequenceCache};
    use konyok_ir::kernel::Numerics;
    use std::time::Instant;

    /// Greedy decode steps after each prompt.
    const STEPS: usize = 4;

    /// The index of the largest entry of `logits` (the first on ties).
    fn greedy(logits: &[f32]) -> u32 {
        let mut best = 0;
        for (index, value) in logits.iter().enumerate() {
            if *value > logits[best] {
                best = index;
            }
        }
        best as u32
    }

    /// The rows of `logits` on the host, `count` rows of equal width.
    fn host_rows(logits: &CubeTensor, count: usize) -> Vec<Vec<f32>> {
        let bytes = logits.client.read_one(logits.handle.clone()).unwrap();
        let all: &[f32] = bytemuck::cast_slice(&bytes);
        let shape = logits.meta.shape();
        let width = shape[shape.num_dims() - 1];
        assert_eq!(
            shape.num_elements() / width,
            count,
            "one logits row per sequence"
        );
        (0..count)
            .map(|row| all[row * width..(row + 1) * width].to_vec())
            .collect()
    }

    /// Prompt `index`: `5 + 2·index` ids, shifted per sequence so no prompt is another's prefix.
    fn prompt_of(index: usize) -> Vec<u32> {
        let shift = 3 * index;
        common::prompt(5 + 2 * index + shift, 200)[shift..].to_vec()
    }

    /// The greedy tokens of `prompt` alone: the first after the prompt, then `STEPS` more.
    fn solo(side: &mut CubeSide, lm: &dyn CausalLm, prompt: &[u32]) -> Vec<u32> {
        let mut cache = common::new_cache(lm);
        let mut tokens = vec![greedy(&common::region::cube_logits(side, prompt, &mut cache))];
        for _ in 0..STEPS {
            let last = tokens[tokens.len() - 1];
            tokens.push(greedy(&common::region::cube_logits(side, &[last], &mut cache)));
        }
        tokens
    }

    /// The batch side: a `CubeBatch` over the kernels of `side`, its caches and greedy tokens.
    struct Live {
        batch: CubeBatch,
        caches: Vec<ContiguousSequenceCache>,
        tokens: Vec<Vec<u32>>,
    }

    impl Live {
        fn new(side: &CubeSide, lm: &dyn CausalLm, count: usize) -> Live {
            Live {
                batch: CubeBatch::new(side.ks.clone(), side.off.clone(), Numerics::Exact, 64, 256),
                caches: (0..count).map(|_| common::new_cache(lm)).collect(),
                tokens: vec![Vec::new(); count],
            }
        }

        /// One step over `chunks` (slot, tokens); each slot's greedy token is appended.
        fn step(&mut self, side: &mut CubeSide, chunks: &[(usize, Vec<u32>)]) {
            let refs: Vec<(usize, &[u32])> = chunks
                .iter()
                .map(|(slot, chunk)| (*slot, chunk.as_slice()))
                .collect();
            let mut caches: Vec<&mut dyn SequenceCache> = self
                .caches
                .iter_mut()
                .map(|cache| cache as &mut dyn SequenceCache)
                .collect();
            let logits = self
                .batch
                .step(&side.g, &mut side.ld, &refs, &mut caches)
                .unwrap();
            for ((slot, _), row) in chunks.iter().zip(host_rows(&logits, chunks.len())) {
                self.tokens[*slot].push(greedy(&row));
            }
        }

        /// The prompt of `slot` alone (a prefill chunk runs alone).
        fn prefill(&mut self, side: &mut CubeSide, slot: usize, prompt: &[u32]) {
            self.step(side, &[(slot, prompt.to_vec())]);
        }

        /// One decode step of `slots` together, each on its last token.
        fn decode(&mut self, side: &mut CubeSide, slots: &[usize]) {
            let chunks: Vec<(usize, Vec<u32>)> = slots
                .iter()
                .map(|&slot| (slot, vec![self.tokens[slot][self.tokens[slot].len() - 1]]))
                .collect();
            self.step(side, &chunks);
        }
    }

    /// Whether the test device is a CubeCL device; prints why not otherwise.
    fn cube_device() -> bool {
        let (device, _) = common::dev();
        let cube = matches!(device.as_dispatch(), burn::backend::DispatchDevice::Cube(_));
        if !cube {
            println!(
                "cube_batch_step: {} is not a CubeCL device (KONYOK_EXEC_DEVICE=cpu with \
                 --features konyok-backend/cube-cpu runs it): nothing to check",
                common::device_name()
            );
        }
        cube
    }

    /// Aggregate decode tokens per second of `count` sequences over `rounds` steps: batched (one
    /// call per step) and serial (one call per sequence per step), after the same prefills.
    fn speed(side: &mut CubeSide, lm: &dyn CausalLm, count: usize, rounds: usize) -> (f64, f64) {
        let slots: Vec<usize> = (0..count).collect();
        let mut batched = Live::new(side, lm, count);
        let mut serial = Live::new(side, lm, count);
        for &slot in &slots {
            batched.prefill(side, slot, &prompt_of(slot));
            serial.prefill(side, slot, &prompt_of(slot));
        }
        batched.decode(side, &slots);
        for &slot in &slots {
            serial.decode(side, &[slot]);
        }
        let start = Instant::now();
        for _ in 0..rounds {
            batched.decode(side, &slots);
        }
        let batched_rate = (count * rounds) as f64 / start.elapsed().as_secs_f64();
        let start = Instant::now();
        for _ in 0..rounds {
            for &slot in &slots {
                serial.decode(side, &[slot]);
            }
        }
        let serial_rate = (count * rounds) as f64 / start.elapsed().as_secs_f64();
        assert_eq!(batched.tokens, serial.tokens, "batched and serial steps differ");
        (batched_rate, serial_rate)
    }

    fn check(arch: &'static str) {
        if !cube_device() {
            return;
        }
        let path = common::tiny(arch, false);
        let model = common::load_graph(
            arch,
            &path,
            &LoadOptions {
                n_ctx: 256,
                ..Default::default()
            },
        );
        let lm = model.as_causal_lm().expect("a causal lm");
        let mut side = common::region::cube_side(arch, &path, cube::kernels(false));
        let prompts: Vec<Vec<u32>> = (0..4).map(prompt_of).collect();
        let want: Vec<Vec<u32>> = prompts
            .iter()
            .map(|prompt| solo(&mut side, lm, prompt))
            .collect();

        for count in [1, 2, 4] {
            let mut live = Live::new(&side, lm, count);
            let slots: Vec<usize> = (0..count).collect();
            for &slot in &slots {
                live.prefill(&mut side, slot, &prompts[slot]);
            }
            for _ in 0..STEPS {
                live.decode(&mut side, &slots);
            }
            for &slot in &slots {
                assert_eq!(
                    live.tokens[slot], want[slot],
                    "{arch}: sequence {slot} of {count} differs from its solo run"
                );
            }
            assert!(
                live.batch.plans() <= 3,
                "{arch}: {} plans for {count} sequences (one per call class)",
                live.batch.plans()
            );
        }

        let mut live = Live::new(&side, lm, 3);
        live.prefill(&mut side, 0, &prompts[0]);
        live.prefill(&mut side, 1, &prompts[1]);
        live.decode(&mut side, &[0, 1]);
        live.prefill(&mut side, 2, &prompts[2]);
        live.decode(&mut side, &[0, 1, 2]);
        live.decode(&mut side, &[0, 1, 2]);
        live.decode(&mut side, &[1, 2]);
        live.decode(&mut side, &[0, 2]);
        for (slot, (got, expected)) in live.tokens.iter().zip(&want).enumerate() {
            assert_eq!(
                got, expected,
                "{arch}: sequence {slot} changed when sequences joined or left the batch"
            );
        }
        let plans = live.batch.plans();
        assert!(plans <= 4, "{arch}: {plans} plans for one run (one per call class)");

        for count in [1, 2, 4] {
            let (batched, serial) = speed(&mut side, lm, count, 8);
            println!(
                "{arch} on {}: {count} sequences: batched {batched:.1} tokens/s, one call per \
                 sequence {serial:.1} tokens/s",
                common::device_name()
            );
        }
    }

    #[test]
    fn qwen_moe_batch_step() {
        check("qwen35moe");
    }

    #[test]
    fn qwen_dense_batch_step() {
        check("qwen3");
    }
}
