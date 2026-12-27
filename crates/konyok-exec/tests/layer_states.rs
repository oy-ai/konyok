// SPDX-License-Identifier: Apache-2.0

//! A layer with several states has a cache slot for each (`konyok_ir::build::state_slots`): the
//! layouts of the shipped models, the refusals, and a `GraphModel` whose layers hold K/V and two
//! recurrent states through chunked prefill, speculative rewinds, a prompt-cache hit and a failed
//! step, bit for bit against a sequence that never took the discarded tokens.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{PagedConfig, PagedKvStore, PagedSequenceCache, Unlimited};
use konyok_core::{DType, Error, Plugin};
use konyok_exec::eager::cx::{cache_slot, parts};
use konyok_exec::model::GraphModel;
use konyok_graph::cache::{CacheLayout, RowsData, RowsPlace};
use konyok_graph::model::rewind_verify;
use konyok_graph::{
    CausalLm, ForwardBatch, ForwardCtx, LayerCacheKind, LayerSchedule, ScheduleRun, SeqChunk,
    SequenceCache, VerifyOutput,
};
use konyok_ir::build::{cache_layout, rows_per_position};
use konyok_ir::kernel::RunCx;
use konyok_ir::ty::{Graph, StateKind};
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::StateTy;
use konyok_mdf::schema::{Round, RowsElem};
use konyok_ops::NumericsProfile;
use std::path::PathBuf;
use std::sync::Arc;

const CONTEXT: usize = 64;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn model_yaml(model: &str) -> String {
    std::fs::read_to_string(root().join(format!("models/{model}.mdf.yaml"))).unwrap()
}

fn header(name: &str) -> konyok_loader::header::HeaderSource {
    let path = root().join(format!("fixtures/headers/{name}.json"));
    konyok_loader::header::from_json(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `models/<model>.mdf.yaml` typed on the header `fixtures/headers/<name>.json`: no weights.
fn on_header(model: &str, name: &str) -> Graph {
    link();
    let src = header(name);
    typed(&resolved_yaml(&model_yaml(model), &src, &src))
}

/// The kinds a cache got before a layer could have several slots: the first state of a layer
/// decides, rows have no storage.
fn first_state_kinds(graph: &Graph, float: DType) -> Vec<LayerCacheKind> {
    let layers = graph.states.iter().filter_map(|state| state.layer).max();
    let mut kinds = vec![LayerCacheKind::None; layers.map_or(0, |layer| layer as usize + 1)];
    for state in graph.states.iter().rev() {
        let Some(layer) = state.layer else { continue };
        kinds[layer as usize] = match state.ty {
            StateTy::Kv { heads, dim, round } => LayerCacheKind::Kv {
                n_head_kv: heads as usize,
                head_dim: dim as usize,
                dtype: match round {
                    Some(Round::Q8_0) => DType::quant("q8_0").unwrap_or(float),
                    None => float,
                },
                rotation: None,
            },
            StateTy::Recurrent { window, cells } => LayerCacheKind::Recurrent {
                conv_elems: window as usize,
                state_elems: cells as usize,
            },
            StateTy::Rows { .. } => LayerCacheKind::None,
        };
    }
    kinds
}

fn states_per_layer(graph: &Graph) -> Vec<usize> {
    let mut counts = Vec::new();
    for layer in graph.states.iter().filter_map(|state| state.layer) {
        counts.resize(counts.len().max(layer as usize + 1), 0);
        counts[layer as usize] += 1;
    }
    counts
}

/// Every shipped language model with at most one state per layer keeps its layout.
#[test]
fn one_state_models_keep_their_layout() {
    for (model, header) in [
        ("qwen3", "qwen3-4b-metal"),
        ("qwen35", "tiny-qwen35-flex"),
        ("qwen35", "bonsai-metal"),
        ("qwen35", "qwen38-metal"),
        ("qwen35moe", "qwen36-metal"),
        ("gemma4", "gemma4-metal"),
        ("dory", "dory-metal"),
        ("deepseek41v", "mmproj-deepseek-metal"),
        ("gemma4v", "mmproj-gemma4"),
        ("qwen35v", "mmproj-qwen38"),
    ] {
        same_layout(model, header, &on_header(model, header));
    }
    let (part, host) = (header("dspark-metal"), header("deepseek-metal"));
    let draft = typed(&resolved_yaml(&model_yaml("dflash"), &part, &host));
    same_layout("dflash", "dspark-metal", &draft);
    let (_, tiny_model) = resolved("toyllama", &tiny("toyllama", false));
    same_layout("toyllama", "tiny", &typed(&tiny_model));
}

fn same_layout(model: &str, header: &str, graph: &Graph) {
    assert!(
        states_per_layer(graph).iter().all(|&count| count <= 1),
        "{model} has several states in a layer"
    );
    let slots = graph.states.iter().map(|state| state.layer);
    assert_eq!(graph.state_slots, slots.collect::<Vec<_>>(), "{model}");
    for float in [DType::F16, DType::F32] {
        let mut kinds = first_state_kinds(graph, float);
        let layout = cache_layout(graph, float).unwrap();
        kinds.resize(kinds.len().max(layout.n_slots()), LayerCacheKind::None);
        assert_eq!(layout, CacheLayout::sequential(kinds), "{model} {header}");
    }
}

/// Every other shipped model is one of the multi-state models or has no layer states at all, so
/// the list above is complete.
#[test]
fn every_shipped_model_is_checked() {
    let checked = [
        "toyllama",
        "qwen3",
        "qwen35",
        "qwen35moe",
        "gemma4",
        "dory",
        "dflash",
        "deepseek41v",
        "gemma4v",
        "qwen35v",
    ];
    let several = ["qwen4exp", "qwen4exp_mtp", "hy_v4", "deepseek41"];
    let mut stateful = Vec::new();
    for entry in std::fs::read_dir(root().join("models")).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        let Some(model) = name.strip_suffix(".mdf.yaml") else {
            continue;
        };
        if std::fs::read_to_string(&path).unwrap().contains("kind: kv") {
            stateful.push(model.to_string());
        }
    }
    for model in stateful {
        assert!(
            checked.contains(&model.as_str()) || several.contains(&model.as_str()),
            "{model} has states and is in neither list"
        );
    }
}

/// Slots per kind of a layout: K/V, recurrent, rows.
fn census(layout: &CacheLayout) -> [usize; 3] {
    let count = |wanted: fn(&LayerCacheKind) -> bool| {
        layout.layers.iter().filter(|kind| wanted(kind)).count()
    };
    [
        count(|kind| matches!(kind, LayerCacheKind::Kv { .. })),
        count(|kind| matches!(kind, LayerCacheKind::Recurrent { .. })),
        count(|kind| matches!(kind, LayerCacheKind::Rows { .. })),
    ]
}

/// The multi-state models get one slot per state, in the kind the state declares, without a
/// weight loaded.
#[test]
fn several_states_have_a_slot_each() {
    for (model, header) in [
        ("qwen4exp", "q4-t8-trace"),
        ("qwen4exp", "q38-t8-trace"),
        ("qwen4exp", "qwen38fn-metal"),
        ("qwen4exp_mtp", "q4-t8-trace"),
        ("hy_v4", "hy-t4-trace"),
        ("hy_v4", "hy4-metal"),
        ("deepseek41", "ds-t4-trace"),
        ("deepseek41", "deepseek-metal"),
    ] {
        let graph = on_header(model, header);
        let per_layer = states_per_layer(&graph);
        assert!(per_layer.iter().any(|&count| count > 1), "{model}");
        let layout = cache_layout(&graph, DType::F16).unwrap();
        let layers = graph.nodes.iter().filter_map(|node| node.layer).max();
        let layers = layers.unwrap() as usize + 1;
        let extra: usize = per_layer.iter().map(|&count| count.saturating_sub(1)).sum();
        assert_eq!(layout.n_slots(), layers + extra, "{model} {header}");
        let mut slots: Vec<u32> = graph.state_slots.iter().flatten().copied().collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), graph.states.len(), "{model}: a slot is shared");
        let mut want = [0; 3];
        for (index, state) in graph.states.iter().enumerate() {
            let slot = graph.state_slots[index].unwrap() as usize;
            assert_eq!(layout.slot_layer[slot], state.layer.unwrap() as usize);
            let used = graph
                .nodes
                .iter()
                .any(|node| node.state == Some(index as u32));
            let kind = &layout.layers[slot];
            match &state.ty {
                StateTy::Kv { heads, dim, .. } => {
                    want[0] += 1;
                    assert!(
                        matches!(kind, LayerCacheKind::Kv { n_head_kv, head_dim, .. }
                        if (*n_head_kv as u64, *head_dim as u64) == (*heads, *dim))
                    );
                }
                StateTy::Recurrent { window, cells } => {
                    want[1] += 1;
                    assert!(
                        matches!(kind, LayerCacheKind::Recurrent { conv_elems, state_elems }
                        if (*conv_elems as u64, *state_elems as u64) == (*window, *cells))
                    );
                }
                StateTy::Rows { width, .. } if used => {
                    want[2] += 1;
                    assert!(matches!(kind, LayerCacheKind::Rows { width: held, .. }
                        if *held as u64 == *width));
                }
                StateTy::Rows { .. } => assert_eq!(kind, &LayerCacheKind::None),
            }
        }
        assert_eq!(census(&layout), want, "{model} {header}");
        assert!(want[2] > 0, "{model} {header}: no rows");
    }
}

/// The token history of the n-gram layers lives on the host, index keys on the device.
#[test]
fn rows_live_where_their_brick_reads_them() {
    let graph = on_header("qwen4exp", "q4-t8-trace");
    let layout = cache_layout(&graph, DType::F16).unwrap();
    let mut seen = [false; 2];
    for node in &graph.nodes {
        let (Some(StateKind::Rows(_)), Some(state)) = (node.sig.state, node.state) else {
            continue;
        };
        let slot = graph.state_slots[state as usize].unwrap() as usize;
        let LayerCacheKind::Rows { place, .. } = layout.layers[slot] else {
            panic!("{}: slot {slot} holds no rows", node.name);
        };
        let host = node.op == "ngram_rows";
        assert_eq!(place == RowsPlace::Host, host, "{}", node.name);
        seen[usize::from(host)] = true;
    }
    assert_eq!(seen, [true, true]);
}

#[test]
fn bricks_that_disagree_on_the_place_are_refused() {
    let mut graph = on_header("qwen4exp", "q4-t8-trace");
    let shared = graph.nodes.iter().position(|node| node.op == "ngram_rows");
    let mut other = graph.nodes[shared.unwrap()].clone();
    other.name = "second_user".into();
    if let Some(StateKind::Rows(used)) = &mut other.sig.state {
        used.place = RowsPlace::Device;
    }
    graph.nodes.push(other);
    let error = cache_layout(&graph, DType::F16).unwrap_err().to_string();
    assert!(error.contains("second_user"), "{error}");
}

/// Rows that cover several positions cannot be cut at one: refused by node name.
#[test]
fn compressed_rows_are_refused() {
    let graph = on_header("deepseek41", "ds-t4-trace");
    let error = rows_per_position(&graph).unwrap_err().to_string();
    let named = graph
        .nodes
        .iter()
        .any(|node| node.op == "kv_compress" && error.contains(&node.name));
    assert!(named, "{error}");
    rows_per_position(&on_header("qwen4exp", "q4-t8-trace")).unwrap();
}

/// Toyllama with two short convolutions beside each attention: K/V and two recurrent states in
/// every layer, the recurrent ones without cells.
fn conv_model() -> (Arc<dyn WeightSource>, Resolved) {
    link();
    let mut yaml = model_yaml("toyllama");
    for (from, to) in [
        (
            "      kv: {kind: kv, heads: n_head_kv, dim: head_dim}\n",
            "      kv: {kind: kv, heads: n_head_kv, dim: head_dim}\n      \
             near: {kind: recurrent, window: \"3*n_embd\", cells: 0}\n      \
             far: {kind: recurrent, window: \"2*n_embd\", cells: 0}\n",
        ),
        (
            "      {op: add, in: [x, ao], out: h},\n",
            "      {op: short_conv, id: near, in: hn, out: cn, \
             w: {k: \"blk.{i}.near.weight\"}, attrs: {taps: 4, act: silu}, state: near},\n      \
             {op: short_conv, id: far, in: ao, out: cf, \
             w: {k: \"blk.{i}.far.weight\"}, attrs: {taps: 3}, state: far},\n      \
             {op: add, in: [x, cf], out: hf},\n      {op: add, in: [hf, cn], out: h},\n",
        ),
    ] {
        assert!(yaml.contains(from), "toyllama changed: {from}");
        yaml = yaml.replace(from, to);
    }
    let dims = konyok_mdf::tiny::tiny_dims("toyllama").unwrap();
    tiny_of_yaml(&yaml, dims, "toyllama")
}

/// The models of the runs: three states per layer, and the tiny qwen35 whose split kernels
/// (convolution, then delta rule) write one state in two steps.
fn models(numerics: NumericsProfile) -> Vec<(&'static str, GraphModel)> {
    let load = |src: &Arc<dyn WeightSource>, resolved: &Resolved, lifts: bool| {
        graph_model(src, resolved, lifts, tiny_opts(numerics)).unwrap()
    };
    let (src, conv) = conv_model();
    let (hybrid_src, hybrid) = resolved("qwen35", &tiny("qwen35", false));
    vec![
        ("conv", load(&src, &conv, true)),
        ("qwen35 split", load(&hybrid_src, &hybrid, false)),
        ("qwen35", load(&hybrid_src, &hybrid, true)),
    ]
}

/// The numerics of the runs: F32; on cube-cpu `GgmlCpu`, because F32 runs of the tiny models do not
/// finish there (`tiny_golden::qwen35_steps_f32` neither within 25 minutes). F32 on cube-cpu is
/// therefore not checked here.
fn numerics() -> NumericsProfile {
    match device_name().as_str() {
        "cpu" => NumericsProfile::GgmlCpu,
        _ => NumericsProfile::F32,
    }
}

fn sequential() -> &'static dyn LayerSchedule {
    konyok_graph::ScheduleRegistry::require("sequential").unwrap()
}

/// The bits of the logits after `tokens`, one forward.
fn advance(model: &GraphModel, cache: &mut dyn SequenceCache, tokens: &[u32]) -> Vec<u32> {
    let batch = ForwardBatch {
        seqs: vec![SeqChunk {
            tokens: tokens.to_vec(),
            pos0: cache.n_past(),
            all_logits: false,
            adapter: None,
            media: Vec::new(),
        }],
    };
    let mut context = ForwardCtx {
        schedule: sequential(),
        tap: None,
    };
    let output = model.forward(&batch, &mut [cache], &mut context).unwrap();
    rows_bits(
        &output
            .logits
            .into_iter()
            .map(|logits| konyok_ops::tensor::to_host(logits).unwrap())
            .collect::<Vec<_>>(),
    )
}

/// One forward per token: the bits after each.
fn steps(model: &GraphModel, cache: &mut dyn SequenceCache, tokens: &[u32]) -> Vec<Vec<u32>> {
    tokens
        .iter()
        .map(|&token| advance(model, cache, &[token]))
        .collect()
}

fn verify(model: &GraphModel, cache: &mut dyn SequenceCache, tokens: &[u32]) -> VerifyOutput {
    let mut context = ForwardCtx {
        schedule: sequential(),
        tap: None,
    };
    model.forward_verify(tokens, cache, &mut context).unwrap()
}

const PROMPT: [u32; 7] = [3, 14, 15, 92, 65, 35, 89];
const DRAFT: [u32; 4] = [79, 32, 38, 46];
const REST: [u32; 3] = [26, 43, 38];

fn paged(model: &GraphModel) -> (PagedKvStore, CacheLayout) {
    let layout = model.cache_layout(sequential()).unwrap();
    let plan = PagedConfig::for_sequences(4, 3, CONTEXT, 0).unwrap();
    let store = PagedKvStore::new(&layout, plan, &model.device, &Unlimited, "test").unwrap();
    (store, layout)
}

#[test]
fn layers_with_three_states_get_three_slots() {
    let (_, model) = models(numerics()).remove(0);
    let layout = model.cache_layout(sequential()).unwrap();
    let layers = layout.n_slots() / 3;
    assert_eq!(census(&layout), [layers, 2 * layers, 0]);
    let slot = |layer: usize| [layer, layers + 2 * layer, layers + 2 * layer + 1];
    for layer in 0..layers {
        for slot in slot(layer) {
            assert_eq!(layout.slot_layer[slot], layer);
        }
    }
}

/// A verify of a draft, cut after every possible accepted length, continues like a sequence that
/// decoded the accepted tokens one by one, on both caches. In the numerics whose kernels give a
/// row the same bits alone and among others.
#[test]
fn a_rewound_verify_continues_like_decode() {
    for (name, model) in models(NumericsProfile::GgmlCpu) {
        let (store, layout) = paged(&model);
        for keep in 1..=DRAFT.len() {
            let mut plain = ContiguousSequenceCache::new(&layout, CONTEXT);
            advance(&model, &mut plain, &PROMPT);
            steps(&model, &mut plain, &DRAFT[..keep]);
            let want = steps(&model, &mut plain, &REST);
            let mut single = ContiguousSequenceCache::new(&layout, CONTEXT);
            let mut pages = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
            for cache in [&mut single as &mut dyn SequenceCache, &mut pages] {
                let got = after_verify(&model, cache, &DRAFT, keep);
                assert!(got == want, "{name}: keep {keep}");
            }
        }
    }
}

/// The refused tokens leave no trace: two drafts that differ only in them continue bit for bit
/// alike, whatever bits the kernels give a row among others.
#[test]
fn refused_tokens_leave_no_trace() {
    for (name, model) in models(numerics()) {
        let (store, layout) = paged(&model);
        for keep in 1..DRAFT.len() {
            let mut other = DRAFT;
            for token in &mut other[keep..] {
                *token += 100;
            }
            let mut first = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
            let mut second = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
            let want = after_verify(&model, &mut first, &DRAFT, keep);
            let got = after_verify(&model, &mut second, &other, keep);
            assert!(got == want, "{name}: keep {keep}");
        }
    }
}

/// The prompt, a verify of `draft` cut to `keep` tokens, then the rest token by token.
fn after_verify(
    model: &GraphModel,
    cache: &mut dyn SequenceCache,
    draft: &[u32],
    keep: usize,
) -> Vec<Vec<u32>> {
    advance(model, cache, &PROMPT);
    let output = verify(model, cache, draft);
    assert_eq!(output.states.len(), draft.len());
    rewind_verify(cache, PROMPT.len(), &output, keep).unwrap();
    assert_eq!(cache.n_past(), PROMPT.len() + keep);
    steps(model, cache, &REST)
}

/// Each position of a verify lists each recurrent slot once; without one of them the rewind is
/// refused and the cache keeps its state.
#[test]
fn a_verify_without_a_recurrent_slot_is_refused() {
    for (name, model) in models(numerics()) {
        let (store, layout) = paged(&model);
        let mut cache = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
        advance(&model, &mut cache, &PROMPT);
        let mut output = verify(&model, &mut cache, &DRAFT);
        let recurrent = cache.recurrent_slots().unwrap();
        for states in &output.states {
            let mut slots: Vec<usize> = states.iter().map(|state| state.0).collect();
            slots.sort_unstable();
            assert_eq!(slots, recurrent, "{name}");
        }
        let missing = output.states[1].remove(0).0;
        let error = rewind_verify(&mut cache, PROMPT.len(), &output, 2).unwrap_err();
        assert!(error.to_string().contains(&format!("slot {missing}")));
        assert_eq!(cache.n_past(), PROMPT.len() + DRAFT.len());
        rewind_verify(&mut cache, PROMPT.len(), &output, 3).unwrap();
    }
}

/// A step whose bookkeeping is undone (`rollback`) leaves no trace in any slot.
#[test]
fn a_rolled_back_step_leaves_no_trace() {
    for (name, model) in models(numerics()) {
        let (store, layout) = paged(&model);
        let mut plain = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
        advance(&model, &mut plain, &PROMPT);
        let want = steps(&model, &mut plain, &REST);
        let mut cache = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
        advance(&model, &mut cache, &PROMPT);
        let before = cache.snapshot();
        advance(&model, &mut cache, &DRAFT);
        cache.rollback(&before);
        assert!(steps(&model, &mut cache, &REST) == want, "{name}");
    }
}

/// A sequence restored from shared pages and a state checkpoint continues like the one that wrote
/// them, and the two do not disturb each other.
#[test]
fn a_shared_prefix_diverges_cleanly() {
    for (name, model) in models(numerics()) {
        let (store, layout) = paged(&model);
        let mut first = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
        advance(&model, &mut first, &PROMPT);
        let state = first.checkpoint(&Unlimited, "test").unwrap();
        let shared = first.share_kv(PROMPT.len()).unwrap();
        let mut second = PagedSequenceCache::restore(
            &store,
            &layout,
            CONTEXT,
            &shared,
            Some(&state),
            PROMPT.len(),
        )
        .unwrap();
        let mixed: Vec<_> = DRAFT
            .iter()
            .zip(&REST)
            .map(|(&left, &right)| {
                (
                    advance(&model, &mut first, &[left]),
                    advance(&model, &mut second, &[right]),
                )
            })
            .collect();
        let alone = |tokens: &[u32]| {
            let mut cache = ContiguousSequenceCache::new(&layout, CONTEXT);
            advance(&model, &mut cache, &PROMPT);
            steps(&model, &mut cache, tokens)
        };
        let (left, right): (Vec<_>, Vec<_>) = mixed.into_iter().unzip();
        assert!(left == alone(&DRAFT[..REST.len()]), "{name}");
        assert!(right == alone(&REST), "{name}");
    }
}

#[derive(Debug)]
struct Reversed;

impl Plugin for Reversed {
    fn id(&self) -> &'static str {
        "test_reversed"
    }
}

impl LayerSchedule for Reversed {
    fn slot_layers(&self, layers: usize) -> Vec<usize> {
        (0..layers).rev().collect()
    }

    fn start(&self, _layers: usize) -> konyok_core::Result<Box<dyn ScheduleRun>> {
        Err(Error::Unsupported("only its slots are read".into()))
    }
}

/// Another schedule maps slots to layers itself: fine with one state per layer, refused with
/// several.
#[test]
fn another_schedule_needs_one_state_per_layer() {
    let mut models = models(numerics());
    let (_, hybrid) = models.pop().unwrap();
    let layout = hybrid.cache_layout(&Reversed).unwrap();
    let mut layers = hybrid.cache_layout(sequential()).unwrap().layers;
    layers.reverse();
    assert_eq!(layout.layers, layers);
    let (_, several) = models.remove(0);
    let error = several.cache_layout(&Reversed).unwrap_err();
    assert!(error.to_string().contains("test_reversed"), "{error}");
}

/// A kernel reaches the rows and the recurrent states of one layer through `Pass`, each in its
/// own slot; a slot of another kind is refused by number.
#[test]
fn a_pass_reaches_every_state_of_a_layer() {
    let rows = |width: u64, elem: RowsElem| StateTy::Rows { width, elem };
    let conv = |state: u32, seed: u64| {
        let mut node = n("short_conv", a(&[("taps", i(3))]), &[1]);
        node.w = vec![("k", vec![4, 3], seeded(12, seed, 0.5))];
        node.state = Some(state);
        node
    };
    let window = |cells: u64| StateTy::Recurrent { window: 8, cells };
    let mut case = Case::new(vec![act(&[2, 4], 5)], vec![conv(0, 6), conv(2, 7)]);
    case.states = vec![window(0), rows(1, RowsElem::U32), window(6)];
    let mut built = build(&case);
    let slots: Vec<usize> = built
        .g
        .nodes
        .iter()
        .map(|node| cache_slot(&built.g, node).unwrap())
        .collect();
    assert_eq!(slots, [0, 2]);
    let layout = CacheLayout {
        layers: vec![
            LayerCacheKind::Recurrent {
                conv_elems: 8,
                state_elems: 0,
            },
            LayerCacheKind::Rows {
                width: 1,
                elem: DType::U32,
                place: RowsPlace::Host,
            },
            LayerCacheKind::Recurrent {
                conv_elems: 8,
                state_elems: 6,
            },
        ],
        slot_layer: vec![0; 3],
    };
    let mut cache = ContiguousSequenceCache::new(&layout, CONTEXT);
    let mut caches: Vec<&mut dyn SequenceCache> = vec![&mut cache];
    let mut run = RunCx {
        g: &built.g,
        seqs: &case.seqs,
        caches: &mut caches,
        tap: None,
        x: &mut built.e,
    };
    let mut px = parts(&mut run).unwrap();
    let ids = RowsData::from_ids(&[7, 9], DType::U32).unwrap();
    px.pass.rows(0, 1).unwrap().append(ids).unwrap();
    let held = px.pass.rows(0, 1).unwrap().view(1..2).unwrap();
    assert_eq!(held.into_ids().unwrap(), [9]);
    let error = px.pass.rows(0, 2).err().unwrap().to_string();
    assert!(error.contains("slot 2"), "{error}");
    assert!(px.pass.recurrent(0, 1).is_err());
    assert!(px.pass.recurrent(0, 0).unwrap().is_none());
    assert!(px.pass.cache(1).is_err());
}
