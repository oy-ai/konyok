// SPDX-License-Identifier: Apache-2.0

//! MDF-only (2026-12-14), was `train_diff_b` (graph vs the dory plugin, bit for bit): LoRA
//! training through the graph model (`konyok_exec::train::open`) on dory's MDF tiny checkpoint, F32
//! numerics and F32 KV, against goldens recorded while it still equalled the plugin
//! (`common::golden`): the trainable sites, the loss and per-site gradients (B = 0 at init, then
//! after 3 steps), the loss / |g| trajectory, the trained parameters and the adapter served
//! through the forward. The plugin is frozen at tag `plugin-ref-v0`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_graph::{
    ForwardBatch, ForwardCtx, LoadOptions, ScheduleRegistry, SeqChunk, SequenceCache,
};
use konyok_ops::NumericsProfile;
use konyok_train::lora::LoraTrainer;
use konyok_train::{Adapter, TrainBatch, TrainConfig, Trainable};
use serde_json::json;

fn corpus() -> Vec<TrainBatch> {
    let seq = |a: u32, b: u32| -> Vec<u32> { (0..12).map(|j| (a * j + b) % 90 + 3).collect() };
    vec![
        TrainBatch::new(json!({"tokens": [seq(5, 1), seq(9, 30)]})),
        TrainBatch::new(json!({"tokens": [seq(13, 7)]})),
    ]
}

fn cfg() -> TrainConfig {
    TrainConfig {
        name: "dory-tiny".into(),
        steps: 12,
        learning_rate: 3e-2,
        batch_size: 2,
        seed: 1,
        targets: vec!["layers.*".into()],
        method: json!({"rank": 8, "alpha": 32.0}),
        ..TrainConfig::default()
    }
}

fn opts() -> LoadOptions {
    LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        kv_dtype: konyok_core::DType::F32,
        ..LoadOptions::default()
    }
}

fn site_names(m: &dyn Trainable) -> Vec<(String, usize, usize)> {
    m.linear_sites()
        .into_iter()
        .map(|s| (s.site, s.in_features, s.out_features))
        .collect()
}

fn text(s: &str) -> Part {
    Part::Exact(s.bytes().map(u32::from).collect())
}

/// Loss and per-site gradients (site name, dA, dB) as a golden.
fn grads_golden(when: &str, t: &LoraTrainer<'_>, batches: &[&TrainBatch]) {
    let (loss, grads) = t.gradients(batches).unwrap();
    let mut w = vec![
        Part::Losses(vec![loss]),
        Part::Exact(vec![grads.len() as u32]),
    ];
    for s in grads {
        w.extend([text(&s.site), Part::Train(s.a), Part::Train(s.b)]);
    }
    golden(&format!("dory train grads {when}"), &w);
}

/// The last row's logits of `ids` with `adapter` applied (the serving forward, KV cache).
fn served(lm: &dyn konyok_graph::CausalLm, ids: &[u32], adapter: &dyn Adapter) -> Vec<f32> {
    let s = ScheduleRegistry::require("sequential").unwrap();
    let mut cache = new_cache(lm);
    let batch = ForwardBatch {
        seqs: vec![SeqChunk {
            tokens: ids.to_vec(),
            pos0: 0,
            all_logits: true,
            adapter: Some(adapter.hook()),
            media: Vec::new(),
        }],
    };
    let mut caches: Vec<&mut dyn SequenceCache> = vec![&mut cache];
    let out = lm
        .forward(
            &batch,
            &mut caches,
            &mut ForwardCtx {
                schedule: s,
                tap: None,
            },
        )
        .unwrap();
    out.logits
        .into_iter()
        .flat_map(|t| konyok_ops::tensor::to_host(t).unwrap())
        .collect()
}

#[test]
fn dory_lora_training_golden() {
    let path = tiny("dory", false);
    let (device, caps) = dev();
    let graph = konyok_exec::train::open("dory", &path, device, caps, &opts()).unwrap();
    let mut sites = site_names(&graph);
    sites.sort();
    let names: Vec<String> = sites
        .iter()
        .map(|(s, i, o)| format!("{s}:{i}x{o}"))
        .collect();
    golden("dory train sites", &[text(&names.join(","))]);

    let data = corpus();
    let batches: Vec<&TrainBatch> = data.iter().collect();
    let c = cfg();
    let mut g = LoraTrainer::new(&graph, &c).unwrap();
    grads_golden("init", &g, &batches);
    let mut losses = Vec::new();
    let mut traj = Vec::new();
    for step in 0..c.steps {
        let b = [batches[step % batches.len()]];
        let r = g.step(&b).unwrap();
        losses.push(r.loss);
        traj.extend([r.loss, r.grad_norm]);
        if step == 2 {
            grads_golden("step 3", &g, &batches);
        }
    }
    golden("dory train trajectory", &[Part::Losses(traj)]);
    let (first, last) = (losses[0], *losses.last().unwrap());
    assert!(last < first, "the loss falls: {losses:?}");
    let mut w = Vec::new();
    for s in g.host_sites().unwrap() {
        w.extend([text(&s.site), Part::Train(s.a), Part::Train(s.b)]);
    }
    golden("dory train trained", &w);
    let ag = g.adapter().unwrap();
    let ids: Vec<u32> = (3..15).collect();
    golden(
        "dory train served",
        &[Part::Train(served(&graph, &ids, &ag))],
    );
}
