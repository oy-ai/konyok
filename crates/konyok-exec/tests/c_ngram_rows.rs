// SPDX-License-Identifier: Apache-2.0

//! The `ngram_rows` island of the Cube executor: its rows of the tiny qwen4exp (PLE) and
//! deepseek41 (Engram) graphs equal `Brick::eval` bit for bit, its `prepare` uploads nothing
//! (0 device bytes); the device-dependent tests skip on a non-CubeCL device.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    use konyok_exec::cube::island;
    use konyok_exec::cube::CubeLoader;
    use konyok_exec::eager::cx::Eager;
    use konyok_exec::eager::lightops::LightOps;
    use konyok_exec::Dyn;
    use konyok_graph::SequenceCache;
    use konyok_ir::kernel::{LoadCx, Prep, RunCx};
    use konyok_ir::ty::{HostState, HostVal, HostW, SeqRows};
    use konyok_ir::{BrickRegistry, Graph, Kernel, KernelRegistry};
    use konyok_loader::source::{RawTensor, WeightSource};
    use konyok_mdf::Resolved;
    use konyok_ops::{KernelCtx, NumericsProfile};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn tiny_graph(arch: &str) -> (Arc<dyn WeightSource>, Arc<Resolved>, Graph) {
        common::link();
        let path = common::tiny(arch, false);
        let (src, resolved) = common::resolved(arch, &path);
        let resolved = Arc::new(resolved);
        let graph = common::region::graph(&resolved, src.as_ref());
        (src, resolved, graph)
    }

    fn cube_loader(
        src: &Arc<dyn WeightSource>,
        resolved: &Arc<Resolved>,
    ) -> Option<CubeLoader> {
        let (device, caps) = common::dev();
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(cube) => cube.client(),
            _ => {
                common::skipped("no CubeCL device");
                return None;
            }
        };
        let dev_caps = konyok_backend::devcaps::dev_caps(&client, &caps);
        let transforms = konyok_loader::transform::plan_all(src.as_ref()).unwrap();
        Some(
            CubeLoader::new(
                &device,
                dev_caps,
                src.clone(),
                resolved.clone(),
                transforms,
                common::region::tuner("none"),
                None,
            )
            .unwrap(),
        )
    }

    fn ngram_index(graph: &Graph) -> usize {
        graph.nodes.iter().position(|node| node.op == "ngram_rows").expect("no ngram_rows node")
    }

    /// The registered `ngram_rows` island.
    fn island_kernel() -> &'static dyn Kernel {
        common::link();
        KernelRegistry::all()
            .into_iter()
            .find(|kernel| kernel.id() == island::NGRAM_ROWS)
            .expect("the ngram_rows island is not registered")
    }

    /// One island step of `graph`'s `ngram_rows` node over `tokens` (one sequence at position 0)
    /// through `run_step`: the rows, and the wall time of the step alone.
    fn island_step(graph: &Graph, prep: &Prep, tokens: &[u32]) -> (Dyn, Duration) {
        let node_id = ngram_index(graph);
        let node = &graph.nodes[node_id];
        let matched = common::single_match(graph, node_id);
        let (device, caps) = common::dev();
        let mut eager = Eager::new(
            LightOps::new(NumericsProfile::F32),
            KernelCtx { caps, numerics: NumericsProfile::F32 },
            device,
            graph.vals.len(),
        );
        eager.vals[node.ins[0] as usize] = Some(Dyn::Ids(tokens.to_vec()));
        let seqs = [SeqRows { rows: 0..tokens.len(), pos0: 0, slot: 0, shift: 0 }];
        let mut caches: Vec<&mut dyn SequenceCache> = Vec::new();
        let start = Instant::now();
        let ran = island::run_step(
            island_kernel(),
            &matched,
            prep,
            &mut RunCx { g: graph, seqs: &seqs, caches: &mut caches, tap: None, x: &mut eager },
        )
        .unwrap();
        let took = start.elapsed();
        assert!(ran, "the step did not run the island");
        let rows = eager.vals[node.outs[0] as usize].take().expect("no rows");
        (rows, took)
    }

    /// The island's `Prep` of `graph`'s `ngram_rows` node, read through `loader`.
    fn island_prep(graph: &Graph, loader: &mut CubeLoader) -> Prep {
        let matched = common::single_match(graph, ngram_index(graph));
        island_kernel().prepare(&matched, &mut LoadCx { g: graph, x: loader }).unwrap()
    }

    /// The island's rows of `arch`'s `ngram_rows` node equal `Brick::eval` bit for bit.
    fn rows_bit_identical(arch: &str) {
        let (src, resolved, graph) = tiny_graph(arch);
        let node = &graph.nodes[ngram_index(&graph)];
        let Some(mut loader) = cube_loader(&src, &resolved) else {
            return;
        };
        let prep = island_prep(&graph, &mut loader);
        let tokens = [1u32, 2, 3, 4];
        let got = island_step(&graph, &prep, &tokens).0.to_host().unwrap();
        let seqs = [SeqRows { rows: 0..tokens.len(), pos0: 0, slot: 0, shift: 0 }];
        let raws: Vec<Option<RawTensor>> = node
            .w
            .iter()
            .map(|weight| {
                weight.map(|index| {
                    let file = resolved.weights[index as usize].file.as_deref().expect("no file");
                    src.tensor(file).expect("the weight tensor is missing")
                })
            })
            .collect();
        let weights: Vec<Option<HostW<'_>>> = raws
            .iter()
            .zip(&node.sig.weights)
            .map(|(raw, sig)| {
                raw.as_ref().map(|raw| HostW {
                    shape: &sig.shape,
                    ggml: raw.ggml_type.expect("the weight has no ggml type"),
                    bytes: raw.bytes.as_slice(),
                })
            })
            .collect();
        let ins = [HostVal::U32 { shape: vec![tokens.len()], data: tokens.to_vec() }];
        let mut state = HostState { per_seq: vec![Vec::new()] };
        let want = BrickRegistry::require("ngram_rows")
            .unwrap()
            .eval(&node.attrs, &ins, &weights, Some(&mut state), &seqs)
            .unwrap();
        assert_eq!(got, want[0], "the island's rows differ from the brick's");
    }

    /// tiny qwen4exp: the PLE rows (`hash = ple`).
    #[test]
    fn tiny_qwen_rows_equal_the_brick() {
        rows_bit_identical("qwen4exp");
    }

    /// tiny deepseek41: the Engram rows (`hash = engram`, with the token map and pad).
    #[test]
    fn tiny_deepseek_rows_equal_the_brick() {
        rows_bit_identical("deepseek41");
    }

    /// The island's `prepare` reads the table through the loader: the device estimate stays 0.
    #[test]
    fn ngram_table_device_bytes_zero() {
        let (src, resolved, graph) = tiny_graph("qwen4exp");
        let Some(mut loader) = cube_loader(&src, &resolved) else {
            return;
        };
        island_prep(&graph, &mut loader);
        assert_eq!(loader.bytes, 0, "reading the ngram table must not upload it");
    }

    /// Host time of one island step on a real checkpoint (`KONYOK_NGRAM_GGUF`, MDF
    /// `KONYOK_NGRAM_ARCH`, default `qwen4exp`): seven steps each at T = 1 and T = 512, printed
    /// with their median; the device bytes of the table stay 0.
    #[test]
    #[ignore = "needs a real checkpoint: KONYOK_NGRAM_GGUF"]
    fn island_step_host_time() {
        let Some(path) = std::env::var_os("KONYOK_NGRAM_GGUF") else {
            return;
        };
        let arch = std::env::var("KONYOK_NGRAM_ARCH").unwrap_or_else(|_| "qwen4exp".into());
        common::link();
        let (src, resolved) = common::resolved(&arch, std::path::Path::new(&path));
        let resolved = Arc::new(resolved);
        let graph = common::region::graph(&resolved, src.as_ref());
        let Some(mut loader) = cube_loader(&src, &resolved) else {
            return;
        };
        let prep = island_prep(&graph, &mut loader);
        for count in [1u32, 512] {
            let tokens: Vec<u32> = (0..count).map(|pos| (pos * 7919 + 13) % 150_000).collect();
            let mut times: Vec<Duration> =
                (0..7).map(|_| island_step(&graph, &prep, &tokens).1).collect();
            println!("ngram_rows island {arch} T={count}: steps {times:?}");
            times.sort();
            println!("ngram_rows island {arch} T={count}: median {:?}", times[times.len() / 2]);
        }
        assert_eq!(loader.bytes, 0, "reading the ngram table must not upload it");
    }
}
