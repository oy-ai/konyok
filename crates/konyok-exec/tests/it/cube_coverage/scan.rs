// SPDX-License-Identifier: Apache-2.0

//! The Cube plan coverage of a model's tiny graph: the nodes that no Cube rule and no island
//! takes, per call class (`One`, `Many`) and per hand-built [`DevCaps`], compared against the
//! snapshots in `tests/data/cube_coverage/<model>-<caps>.txt` (bless: `KONYOK_M3_BLESS=1`); the
//! report is `docs/perf/cube-coverage.md`. The scan is `konyok_plan::fuse::tile` minus its early
//! exit: a kernel takes a node when its pattern matches, the match is closed, the guard holds.

use crate::common::{self, region};
use burn::tensor::Device;
use konyok_backend::devcaps::DevCaps;
use konyok_backend::{BackendCaps, DeviceKind};
use konyok_exec::cube;
use konyok_ir::graph::readers;
use konyok_ir::kernel::{Backend, Numerics, SelectCx};
use konyok_ir::pat::find;
use konyok_ir::ty::{BitSet, Graph, Node};
use konyok_ir::{CallClass, Kernel, Match, SeqBucket, TBucket};
use konyok_mdf::resolved::AttrVal;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

/// The tiny models on which every accepted node is tried.
const MODELS: [&str; 8] = [
    "qwen4exp",
    "qwen35moe",
    "deepseek41",
    "hy_v4",
    "qwen3",
    "qwen35",
    "gemma4",
    "dory",
];

/// Rules whose guard cannot see the weight format, so `prepare` refuses it, with the issue that
/// changes that. Launching nothing is not excused by this list.
const REFUSES_IN_PREPARE: [(&str, &str); 1] = [("c_linear_rows", "not supported yet")];

/// The three hand-built device profiles: the CubeCL CPU runtime as it probes (planes of 1, no
/// tensor cores), CUDA sm_86 and a Vulkan RADV device (wave32..64, one cmma shape).
fn caps_list() -> Vec<(&'static str, DevCaps)> {
    vec![
        (
            "cube-cpu",
            DevCaps {
                runtime: "cpu".to_string(),
                plane: [1, 1],
                max_units: 8,
                max_cube_dim: [8, 8, 1],
                f16: true,
                f64: true,
                unified_memory: true,
                ..DevCaps::default()
            },
        ),
        (
            "cuda-sm86",
            DevCaps {
                kind: DeviceKind::Cuda,
                runtime: "cuda".to_string(),
                plane: [32, 32],
                plane_ops: true,
                max_units: 1024,
                max_cube_dim: [1024, 1024, 64],
                f16: true,
                f64: true,
                dp4a: true,
                cmma: vec![[16, 16, 16]],
                mma_i8: true,
                ..DevCaps::default()
            },
        ),
        (
            "vulkan-radv",
            DevCaps {
                kind: DeviceKind::Vulkan,
                runtime: "wgpu<spirv>".to_string(),
                plane: [32, 64],
                plane_ops: true,
                max_units: 1024,
                max_cube_dim: [1024, 1024, 1024],
                f16: true,
                f64: true,
                cmma: vec![[16, 16, 16]],
                ..DevCaps::default()
            },
        ),
    ]
}

/// No inner (non-root, non-exported) value of the match is read outside it (the tiler's `closed`).
fn closed(graph: &Graph, rd: &[impl AsRef<[u32]>], hit: &Match) -> bool {
    let inside = |node: u32| hit.nodes.iter().any(|mn| mn.id == node);
    let outer = |value: &u32| {
        rd[*value as usize]
            .as_ref()
            .iter()
            .all(|reader| inside(*reader))
    };
    hit.nodes
        .iter()
        .filter(|mn| mn.id != hit.root && !mn.export)
        .flat_map(|mn| &graph.nodes[mn.id as usize].outs)
        .all(outer)
}

/// `op[/kind] node-id`: the brick op, its `kind` attr when it has one, its graph name.
fn label(node: &Node) -> String {
    let kind = match node.attrs.get("kind") {
        Some(AttrVal::Lit(s)) => format!("/{s}"),
        _ => String::new(),
    };
    format!("{}{} {}", node.op, kind, node.name)
}

/// The match of `kernel` at node `root` when the tiler may take it: the pattern fits, the match is
/// closed and the guard holds.
fn taken(
    kernel: &'static dyn Kernel,
    rd: &[impl AsRef<[u32]>],
    root: usize,
    used: &BitSet,
    ctx: &SelectCx<'_>,
) -> Option<Match> {
    find(ctx.g, kernel.decl().pat, root as u32, used)
        .filter(|hit| closed(ctx.g, rd, hit) && kernel.guard(hit, ctx))
}

/// The nodes of `graph` that no kernel of `ks` takes under `caps` for `class`, in reverse order.
fn uncovered(
    graph: &Graph,
    ks: &[&'static dyn Kernel],
    class: CallClass,
    caps: &DevCaps,
) -> Vec<String> {
    let rd = readers(graph);
    let ctx = SelectCx {
        g: graph,
        class,
        numerics: Numerics::Exact,
        backend: Backend::Cube,
        caps: Some(caps),
    };
    let mut used = vec![false; graph.nodes.len()];
    let mut out = Vec::new();
    for root in (0..graph.nodes.len()).rev() {
        if used[root] {
            continue;
        }
        let mut best: Option<(Reverse<i32>, &str, Match)> = None;
        for kernel in ks {
            let Some(hit) = taken(*kernel, &rd, root, &used, &ctx) else {
                continue;
            };
            let key = (Reverse(kernel.decl().rank), kernel.id());
            if best.as_ref().is_none_or(|won| key < (won.0, won.1)) {
                best = Some((key.0, key.1, hit));
            }
        }
        match best {
            Some((_, _, hit)) => {
                for mn in &hit.nodes {
                    used[mn.id as usize] = true;
                }
            }
            None => out.push(label(&graph.nodes[root])),
        }
    }
    out
}

/// The two call classes of the snapshots, with the rows of a call.
fn classes() -> [(&'static str, CallClass, usize); 2] {
    [("one", TBucket::One, 1), ("many", TBucket::Many, 9)].map(|(name, bucket, rows)| {
        let class = CallClass {
            t: bucket,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        };
        (name, class, rows)
    })
}

/// Why `step` alone does not run on `caps`: the error of `prepare` or of the dry `emit`, or that it
/// records no launch.
fn dry_failure(
    graph: &Graph,
    loader: &mut cube::CubeLoader,
    step: konyok_plan::Step,
    caps: &DevCaps,
    rows: usize,
) -> Option<String> {
    let mut load = konyok_ir::kernel::LoadCx {
        g: graph,
        x: loader,
    };
    let launches = konyok_plan::plan::build(graph, vec![step], &mut load, rows, 256)
        .and_then(|plan| cube::dry_rows(&plan, caps, rows));
    match launches {
        Ok(records) if records.is_empty() => Some("records no launch".to_string()),
        Ok(_) => None,
        Err(error) => Some(error.to_string()),
    }
}

/// The CubeCL device the loaders put weights on: `KONYOK_EXEC_DEVICE` when it is one, else cube-cpu,
/// else Metal. The device profile of the plan is a separate choice, so any of them checks the same.
/// `None` and a skip line in a build without a CubeCL backend.
fn loader_device() -> Option<(Device, BackendCaps)> {
    let chosen = common::dev();
    if chosen.1.cubecl_kernels {
        return Some(chosen);
    }
    let found = ["cpu", "metal"]
        .into_iter()
        .find(|name| konyok_backend::BackendRegistry::get(name).is_some());
    if found.is_none() {
        common::skipped("no CubeCL device");
    }
    found.map(|name| konyok_backend::open_with_caps(&name.parse().unwrap()).unwrap())
}

/// Every Cube rule whose guard accepts a node of a tiny graph really launches there: a rule that
/// accepts and then fails, or launches nothing, hides a gap from the coverage lists and outranks
/// the island that would have run the node.
#[test]
fn accepted_rules_launch() {
    common::link();
    let Some((device, _)) = loader_device() else {
        return;
    };
    let mut failures: BTreeMap<(&str, String), String> = BTreeMap::new();
    let mut refused = BTreeSet::new();
    let mut launched = 0;
    for model in MODELS {
        let path = common::tiny(model, false);
        let (src, resolved) = common::resolved(model, &path);
        let graph = region::graph(&resolved, src.as_ref());
        let resolved = Arc::new(resolved);
        let rd = readers(&graph);
        let used = vec![false; graph.nodes.len()];
        for (stem, caps) in caps_list() {
            let mut loader = cube::CubeLoader::new(
                &device,
                caps.clone(),
                src.clone(),
                resolved.clone(),
                konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
                region::tuner("none"),
                None,
            )
            .unwrap();
            let rules: Vec<_> = cube::kernels(caps.kind == DeviceKind::Cuda)
                .into_iter()
                .filter(|kernel| cube::CubeRuleRegistry::get(kernel.id()).is_some())
                .collect();
            for (name, class, rows) in classes() {
                let ctx = SelectCx {
                    g: &graph,
                    class,
                    numerics: Numerics::Exact,
                    backend: Backend::Cube,
                    caps: Some(&caps),
                };
                for root in 0..graph.nodes.len() {
                    for kernel in &rules {
                        let Some(hit) = taken(*kernel, &rd, root, &used, &ctx) else {
                            continue;
                        };
                        let step = konyok_plan::Step {
                            kernel: *kernel,
                            m: hit,
                        };
                        match dry_failure(&graph, &mut loader, step, &caps, rows) {
                            None => launched += 1,
                            Some(why)
                                if why.contains(" is not the ")
                                    && REFUSES_IN_PREPARE
                                        .iter()
                                        .any(|(id, _)| *id == kernel.id()) =>
                            {
                                refused.insert(kernel.id());
                            }
                            Some(why) => {
                                failures.entry((kernel.id(), why)).or_insert_with(|| {
                                    let node = label(&graph.nodes[root]);
                                    format!("{model} {stem} {name}: {node}")
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    let lines: Vec<String> = failures
        .iter()
        .map(|((rule, why), place)| format!("{rule}: {why} (first at {place})"))
        .collect();
    assert!(
        lines.is_empty(),
        "rules accept a node and do not launch:\n{}",
        lines.join("\n")
    );
    for (id, issue) in REFUSES_IN_PREPARE {
        assert!(
            refused.contains(id),
            "{id} refuses no format in prepare any more ({issue}): drop its entry"
        );
    }
    assert!(launched > 0, "no rule took a node: nothing checked");
}

/// An island that takes a node can also prepare it. `prepare` does not depend on the device
/// profile, so one is enough.
#[test]
fn accepted_islands_prepare() {
    common::link();
    let Some((device, device_caps)) = loader_device() else {
        return;
    };
    let (_, caps) = caps_list().swap_remove(0);
    let mut failures = BTreeSet::new();
    let mut prepared = 0;
    for model in MODELS {
        let path = common::tiny(model, false);
        let (src, resolved) = common::resolved(model, &path);
        let graph = region::graph(&resolved, src.as_ref());
        let numerics = konyok_graph::LoadOptions::default().numerics;
        let on = (device.clone(), device_caps);
        let eager = common::loader_on(src.clone(), resolved.clone(), numerics, on);
        let mut loader = cube::CubeLoader::new(
            &device,
            caps.clone(),
            src.clone(),
            Arc::new(resolved),
            konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
            region::tuner("none"),
            Some(eager),
        )
        .unwrap();
        let rd = readers(&graph);
        let used = vec![false; graph.nodes.len()];
        for (name, class, rows) in classes() {
            let ctx = SelectCx {
                g: &graph,
                class,
                numerics: Numerics::Exact,
                backend: Backend::Cube,
                caps: Some(&caps),
            };
            for root in 0..graph.nodes.len() {
                for kernel in cube::island::islands() {
                    let Some(hit) = taken(kernel, &rd, root, &used, &ctx) else {
                        continue;
                    };
                    let step = konyok_plan::Step { kernel, m: hit };
                    let mut load = konyok_ir::kernel::LoadCx {
                        g: &graph,
                        x: &mut loader,
                    };
                    match konyok_plan::plan::build(&graph, vec![step], &mut load, rows, 256) {
                        Ok(_) => prepared += 1,
                        Err(why) => {
                            let node = label(&graph.nodes[root]);
                            failures
                                .insert(format!("{} at {model} {name} {node}: {why}", kernel.id()));
                        }
                    }
                }
            }
        }
    }
    let lines: Vec<String> = failures.into_iter().collect();
    assert!(
        lines.is_empty(),
        "islands accept a node and refuse it later:\n{}",
        lines.join("\n")
    );
    assert!(prepared > 0, "no island took a node: nothing checked");
}

/// The softmax router kernels take a plain softmax router on every profile, Metal included, and
/// never one with another `fn` or a selection bias: they would compute a softmax without it.
#[test]
fn softmax_routers_only() {
    common::link();
    let mut profiles = caps_list();
    profiles.push((
        "metal",
        DevCaps {
            kind: DeviceKind::Metal,
            runtime: "wgpu<msl>".to_string(),
            plane: [32, 32],
            plane_ops: true,
            max_units: 1024,
            max_cube_dim: [1024, 1024, 1024],
            msl: true,
            tensor_ops: true,
            ..DevCaps::default()
        },
    ));
    let mut takers = BTreeSet::new();
    for (model, plain) in [("qwen35moe", true), ("hy_v4", false)] {
        let path = common::tiny(model, false);
        let (src, resolved) = common::resolved(model, &path);
        let graph = region::graph(&resolved, src.as_ref());
        let rd = readers(&graph);
        let used = vec![false; graph.nodes.len()];
        let routers: Vec<usize> = (0..graph.nodes.len())
            .filter(|root| graph.nodes[*root].op == "route")
            .collect();
        assert!(!routers.is_empty(), "{model} has no router");
        for (stem, caps) in &profiles {
            for (name, class, _) in classes() {
                let ctx = SelectCx {
                    g: &graph,
                    class,
                    numerics: Numerics::Exact,
                    backend: Backend::Cube,
                    caps: Some(caps),
                };
                for root in &routers {
                    for kernel in cube::kernels(caps.kind == DeviceKind::Cuda) {
                        if taken(kernel, &rd, *root, &used, &ctx).is_none() {
                            continue;
                        }
                        assert!(
                            plain,
                            "{} takes the router of {model} ({stem} {name})",
                            kernel.id()
                        );
                        takers.insert(kernel.id());
                    }
                }
            }
        }
    }
    let want = BTreeSet::from(["c_route", "c_route_cube", "island.k_route"]);
    assert_eq!(takers, want, "the kernels that take a plain softmax router");
}

/// One model: every (caps, class) list against its snapshot.
fn check(model: &str) {
    common::link();
    let path = common::tiny(model, false);
    let (src, resolved) = common::resolved(model, &path);
    let graph = region::graph(&resolved, src.as_ref());
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/cube_coverage");
    let mut missing = Vec::new();
    for (stem, caps) in caps_list() {
        let ks = cube::kernels(caps.kind == DeviceKind::Cuda);
        let mut text = String::new();
        for (name, class, _) in classes() {
            let mut rows = uncovered(&graph, &ks, class, &caps);
            rows.sort();
            rows.insert(0, name.to_string());
            text.push_str(&rows.join("\n"));
            text.push('\n');
        }
        let snap = dir.join(format!("{model}-{stem}.txt"));
        match std::fs::read_to_string(&snap) {
            Ok(want) => assert_eq!(text, want, "{model}-{stem}: coverage differs"),
            Err(_) => {
                if std::env::var_os("KONYOK_M3_BLESS").is_some() {
                    std::fs::create_dir_all(&dir).unwrap();
                    std::fs::write(&snap, &text).unwrap();
                }
                missing.push(snap.display().to_string());
            }
        }
    }
    assert!(
        missing.is_empty(),
        "no snapshot {} (bless: KONYOK_M3_BLESS=1)",
        missing.join(", ")
    );
}

#[test]
fn coverage() {
    for model in ["qwen4exp", "qwen35moe", "deepseek41", "hy_v4"] {
        check(model);
    }
}
