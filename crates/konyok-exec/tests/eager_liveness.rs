// SPDX-License-Identifier: Apache-2.0

//! A forward frees each value after its last reader, so it never holds more than the graph's
//! max-live set, and a step that a recording may capture frees nothing. The pools of the device
//! are `eager_pools`'; that the outputs keep their bits is what `tiny_golden`, `replay` and
//! `mdf_taps` check.
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_exec::LivePeak;
use konyok_exec::eager::liveness::Liveness;
use konyok_exec::model::GraphModel;
use konyok_graph::{HadamardExec, LinearFactory, LinearParts, MemoKey};
use konyok_ir::ty::{Dim, Graph, VKind};
use konyok_loader::transform::InputTransform;
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::{QWeight, QuantRegistry};

const VOCAB: usize = 277;
const ROWS: usize = 48;
const ARCHS: [&str; 6] = ["toyllama", "qwen3", "qwen35", "qwen35moe", "gemma4", "dory"];

/// The model with the kernels that serve (`train::open` would pin the training matmul).
fn model(arch: &'static str) -> GraphModel {
    open_graph(arch, &tiny(arch, true), &tiny_opts(NumericsProfile::F32))
}

/// Turns the replay off for a test and gives the setting back.
struct ReplayOff;

impl ReplayOff {
    fn new() -> ReplayOff {
        konyok_ops::graph::set_mode(Some(false));
        ReplayOff
    }
}

impl Drop for ReplayOff {
    fn drop(&mut self) {
        konyok_ops::graph::set_mode(None);
    }
}

/// The device bytes of every value of `graph` at `rows` rows (f32; ids live on the host).
fn value_bytes(graph: &Graph, rows: usize) -> Vec<u64> {
    let size = |dim: &Dim| match dim {
        Dim::T => rows as u64,
        Dim::C(width) => u64::from(*width),
    };
    let bytes = |value: &konyok_ir::ty::Value| match value.ty.kind {
        VKind::Act | VKind::Pix | VKind::Sel => 4 * value.ty.dims.iter().map(size).product::<u64>(),
        _ => 0,
    };
    graph.vals.iter().map(bytes).collect()
}

/// The most `graph` needs at once when its nodes run in order: at each node its inputs, its
/// outputs and what a later node reads. A value that a linear reads counts twice: the memo may
/// hold its input transform beside it.
fn max_live(graph: &Graph, rows: usize) -> LivePeak {
    let bytes = value_bytes(graph, rows);
    let mut last = vec![0; graph.vals.len()];
    let mut first = vec![usize::MAX; graph.vals.len()];
    let mut copies = vec![1; graph.vals.len()];
    for (at, node) in graph.nodes.iter().enumerate() {
        for &value in node.ins.iter().chain(&node.outs) {
            first[value as usize] = first[value as usize].min(at);
            last[value as usize] = at;
        }
        if node.op.starts_with("linear") {
            copies[node.ins[0] as usize] = 2;
        }
    }
    let mut most = LivePeak::default();
    for at in 0..graph.nodes.len() {
        let live = (0..bytes.len())
            .filter(|&value| bytes[value] > 0 && first[value] <= at && at <= last[value]);
        let (values, held) = live.fold((0, 0), |(values, held), value| {
            (values + 1, held + copies[value] * bytes[value])
        });
        most.values = most.values.max(values);
        most.bytes = most.bytes.max(held);
    }
    most
}

/// Replay is off: a one-token step that a recording may capture holds every value on purpose
/// ([`Liveness::hold_all`]), so the bound is that of the eager forwards.
#[test]
fn a_forward_holds_at_most_the_max_live_set() {
    let _replay = ReplayOff::new();
    for arch in ARCHS {
        let graph = model(arch);
        let mut cache = new_cache(&graph);
        for rows in [ROWS, 1] {
            forward(&graph, &[(&prompt(rows, VOCAB), true)], &mut [&mut cache]);
            let (peak, bound) = (graph.live_peak(), max_live(&graph.g, rows));
            let all: u64 = value_bytes(&graph.g, rows).iter().sum();
            println!("{arch} {rows} rows: held {peak:?}, max live {bound:?}, all values {all} B");
            assert!(peak.values > 0, "{arch}: nothing was counted");
            assert!(peak.values <= bound.values, "{arch}: {peak:?} > {bound:?}");
            assert!(peak.bytes <= bound.bytes, "{arch}: {peak:?} > {bound:?}");
        }
    }
}

#[test]
fn a_value_lives_until_its_last_reader_in_any_order() {
    let read = |value: u32| n("id", a(&[]), &[value]);
    let mut built = build(&Case::new(
        vec![act(&[3, 8], 1)],
        vec![read(1), read(2), read(2), read(3)],
    ));
    let input = built.e.vals[1].clone();
    built.e.vals[2..=5].fill(input);
    let mut live = Liveness::new(&built.g, &[5]);
    let mut settled = |node: u32, built: &mut Built| {
        live.settle(&built.g, &[node], &mut built.e).unwrap();
        let held = built.e.vals.iter().enumerate();
        held.filter(|(_, value)| value.is_some())
            .map(|(id, _)| id)
            .collect::<Vec<_>>()
    };
    assert_eq!(settled(0, &mut built), [0, 2, 3, 4, 5]);
    assert_eq!(
        settled(2, &mut built),
        [0, 2, 3, 5],
        "4 has no reader, 2 has one left"
    );
    assert_eq!(settled(2, &mut built), [0, 2, 3, 5], "a node counts once");
    assert_eq!(settled(1, &mut built), [0, 3, 5]);
    assert_eq!(settled(3, &mut built), [0, 5], "the caller reads 5");
}

#[test]
fn the_model_under_test_runs_the_serving_kernels() {
    let pinned = model("qwen35").ld.lock().unwrap().kernel_force.clone();
    assert_eq!(pinned.get("qmatmul"), None, "{}", device_name());
}

/// The width of [`transformed_linear`]: a whole number of blocks for every kernel.
const WIDE: usize = 256;

/// A linear of an f32 weight `[4, WIDE]` whose input goes through a Hadamard transform first.
fn transformed_linear() -> konyok_graph::Linear {
    let (device, caps) = dev();
    let context = KernelCtx {
        caps,
        numerics: NumericsProfile::F32,
    };
    let bytes = 0.5f32.to_le_bytes().repeat(4 * WIDE);
    let weight = QWeight {
        name: "l".into(),
        format: QuantRegistry::require("f32").unwrap(),
        rows: 4,
        cols: WIDE,
        host: konyok_core::SharedBytes::from_vec(bytes),
        device: None,
        ternary: false,
    };
    LinearFactory::new(context, &device)
        .with_hadamard_exec(HadamardExec::Dense)
        .build(LinearParts {
            site: "l".into(),
            weight,
            bias: None,
            input_transform: Some(InputTransform::Hadamard {
                block: WIDE,
                signs: None,
                grouped_perm: None,
            }),
        })
        .unwrap()
}

/// A step that a recording may capture holds everything to its end, the transforms a kernel
/// memoises under its own name included; any other step frees both.
#[test]
fn a_held_step_keeps_its_values_and_transforms() {
    let linear = transformed_linear();
    for holds in [true, false] {
        let mut built = build(&Case::new(
            vec![act(&[3, WIDE], 1)],
            vec![n("id", a(&[]), &[1]), n("id", a(&[]), &[2])],
        ));
        let input = built.e.vals[1].clone().unwrap().a2().unwrap();
        let key = MemoKey::new(0, "ssm_out_in");
        linear.forward(input, &[], &mut built.e.memo, key).unwrap();
        assert_eq!(built.e.memo.len(), 1);
        let mut live = if holds {
            Liveness::hold_all(&built.g)
        } else {
            Liveness::new(&built.g, &[3])
        };
        live.settle(&built.g, &[0], &mut built.e).unwrap();
        assert_eq!(built.e.vals[1].is_some(), holds, "the value");
        assert_eq!(built.e.memo.len(), usize::from(holds), "the transform");
    }
}
