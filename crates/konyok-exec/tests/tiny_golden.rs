// SPDX-License-Identifier: Apache-2.0

//! MDF-only (2026-12-14): the graph model on the tiny checkpoints of toyllama, qwen3, qwen35,
//! qwen35moe, gemma4 and dory against goldens. These were `tiny_diff` / `tiny_diff_b` (graph vs
//! plugin, bit for bit); the plugins are deleted (frozen at tag `plugin-ref-v0`), so the logits of
//! every step (F32, `GgmlCpu`, Q8_0, dory loops 1 and 3), a batch of two, a verify chain, the
//! linear sites and the taps are digests recorded from the graph while it still equalled the
//! plugin (`common::golden`, `tests/data/tiny_golden.tsv`). The graph's verify chain also equals
//! its own one-token steps. Filter by model: `cargo test -p konyok-exec --test tiny_golden -- qwen35`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_graph::{CausalLm, ForwardCtx, LoadOptions, Model, ScheduleRegistry, SequenceCache};
use konyok_ops::NumericsProfile;
use serde_json::json;

const VOCAB: usize = 277;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn str_words(s: &str) -> Vec<u32> {
    s.bytes().map(u32::from).collect()
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// The graph model of `arch`'s tiny checkpoint (dory with `loops`), with the options the plugin
/// comparison used (gemma4 off `GgmlCpu` on a CPU: `qmatmul_decoded_dense`, the plugin's kernel).
fn model(
    arch: &'static str,
    q8: bool,
    numerics: NumericsProfile,
    loops: Option<u64>,
) -> Box<dyn Model> {
    let path = tiny(arch, q8);
    let mut g = LoadOptions {
        n_ctx: 256,
        numerics,
        ..LoadOptions::default()
    };
    if let Some(l) = loops {
        g.extra = json!({"mdf": {"set": {"hparams.n_loops": {"value": l}}}});
    }
    if arch == "gemma4"
        && numerics != NumericsProfile::GgmlCpu
        && !konyok_ops::graph::is_cuda(&dev().0)
    {
        g.kernel_force
            .insert("qmatmul".into(), "qmatmul_decoded_dense".into());
    }
    load_graph(arch, &path, &g)
}

fn lm(m: &dyn Model) -> &dyn CausalLm {
    m.as_causal_lm().unwrap()
}

/// Prefill (every row's logits), then greedy decode steps: the logits of each step.
fn steps(lm: &dyn CausalLm, n_prompt: usize, n_steps: usize) -> Vec<Vec<f32>> {
    let mut c = new_cache(lm);
    let ids = prompt(n_prompt, VOCAB);
    let mut out = forward(lm, &[(&ids, true)], &mut [&mut c]);
    for _ in 0..n_steps {
        let last = out.last().unwrap();
        let next = argmax(&last[last.len() - VOCAB..]);
        out.extend(forward(lm, &[(&[next], false)], &mut [&mut c]));
    }
    out
}

fn golden_steps(arch: &'static str, q8: bool, numerics: NumericsProfile, loops: Option<u64>) {
    let g = model(arch, q8, numerics, loops);
    let out = steps(lm(g.as_ref()), 13, 6);
    let l = loops.map(|l| format!(" loops={l}")).unwrap_or_default();
    golden(
        &format!("{arch} steps q8={q8} {numerics:?}{l}"),
        &rows_parts(&out, VOCAB),
    );
}

fn golden_batch(arch: &'static str, numerics: NumericsProfile) {
    let g = model(arch, false, numerics, None);
    let lm = lm(g.as_ref());
    let (mut c1, mut c2) = (new_cache(lm), new_cache(lm));
    let (a, b) = (prompt(7, VOCAB), prompt(4, 211));
    let mut out = forward(lm, &[(&a, false), (&b, true)], &mut [&mut c1, &mut c2]);
    out.extend(forward(
        lm,
        &[(&[5], false), (&[6], false)],
        &mut [&mut c1, &mut c2],
    ));
    golden(
        &format!("{arch} batch {numerics:?}"),
        &rows_parts(&out, VOCAB),
    );
}

/// The verify chain's logits (golden); with `as_steps` also = the model's own one-token steps
/// (gemma4, dory: their plugins had no verify path, so `tiny_diff_b` checked that).
fn golden_verify(arch: &'static str, numerics: NumericsProfile, as_steps: bool) {
    let g = model(arch, false, numerics, None);
    let lm = lm(g.as_ref());
    let s = ScheduleRegistry::require("sequential").unwrap();
    let draft = [3, 1, 4, 1];
    let mut c = new_cache(lm);
    forward(lm, &[(&prompt(6, VOCAB), false)], &mut [&mut c]);
    let v = lm
        .forward_verify(
            &draft,
            &mut c,
            &mut ForwardCtx {
                schedule: s,
                tap: None,
            },
        )
        .unwrap();
    assert_eq!(c.n_past(), 10);
    let n_states = v.states.len() as u32;
    let got = konyok_ops::tensor::to_host(v.logits).unwrap();
    golden(
        &format!("{arch} verify {numerics:?}"),
        &[
            Part::Exact(vec![n_states]),
            Part::Logits(got.clone(), VOCAB),
        ],
    );
    if !as_steps {
        return;
    }
    let mut c = new_cache(lm);
    forward(lm, &[(&prompt(6, VOCAB), false)], &mut [&mut c]);
    let mut want = Vec::new();
    for t in draft {
        want.extend(forward(lm, &[(&[t], false)], &mut [&mut c]).remove(0));
    }
    assert_eq!(
        bits(&got),
        bits(&want),
        "{arch}: verify logits = one-token steps"
    );
}

fn golden_sites(arch: &'static str) {
    let g = model(arch, false, NumericsProfile::F32, None);
    let sites: Vec<String> = g
        .as_linear_sites()
        .unwrap()
        .linear_sites()
        .into_iter()
        .map(|s| s.site)
        .collect();
    let text = format!(
        "{:?} {:?} {}",
        g.info().n_layers,
        g.info().vocab_size,
        sites.join(",")
    );
    golden(&format!("{arch} sites"), &[Part::Exact(str_words(&text))]);
}

/// The taps, a row per token; the one after the last layer holds only the token whose logits are asked for.
fn golden_taps(arch: &'static str, numerics: NumericsProfile) {
    const TOKENS: usize = 5;
    let g = model(arch, false, numerics, None);
    let lm = lm(g.as_ref());
    let s = ScheduleRegistry::require("sequential").unwrap();
    let mut c = new_cache(lm);
    let mut rec = Rec::default();
    let batch = konyok_graph::ForwardBatch {
        seqs: vec![konyok_graph::SeqChunk {
            tokens: prompt(TOKENS, VOCAB),
            pos0: 0,
            all_logits: false,
            adapter: None,
            media: Vec::new(),
        }],
    };
    let mut refs: Vec<&mut dyn SequenceCache> = vec![&mut c];
    lm.forward(
        &batch,
        &mut refs,
        &mut ForwardCtx {
            schedule: s,
            tap: Some(&mut rec),
        },
    )
    .unwrap();
    let mut parts = Vec::new();
    for (n, l, v) in &rec.0 {
        let mut head = str_words(&format!("{n}@{l:?}"));
        head.push(v.len() as u32);
        parts.push(Part::Exact(head));
        let rows = if v.len() % TOKENS == 0 { TOKENS } else { 1 };
        parts.push(Part::Inner(v.clone(), (v.len() / rows).max(1)));
    }
    golden(&format!("{arch} taps {numerics:?}"), &parts);
}

use NumericsProfile::{F32, GgmlCpu};

#[test]
fn toyllama_steps_f32() {
    golden_steps("toyllama", false, F32, None);
}

#[test]
fn toyllama_steps_ggml() {
    golden_steps("toyllama", false, GgmlCpu, None);
}

#[test]
fn toyllama_batch() {
    golden_batch("toyllama", F32);
}

#[test]
fn toyllama_sites() {
    golden_sites("toyllama");
}

#[test]
fn qwen3_steps_f32() {
    golden_steps("qwen3", false, F32, None);
}

#[test]
fn qwen3_steps_ggml() {
    golden_steps("qwen3", false, GgmlCpu, None);
}

#[test]
fn qwen3_steps_q8() {
    golden_steps("qwen3", true, GgmlCpu, None);
}

#[test]
fn qwen3_batch() {
    golden_batch("qwen3", GgmlCpu);
}

#[test]
fn qwen3_sites() {
    golden_sites("qwen3");
}

#[test]
fn qwen35_steps_f32() {
    golden_steps("qwen35", false, F32, None);
}

#[test]
fn qwen35_steps_ggml() {
    golden_steps("qwen35", false, GgmlCpu, None);
}

#[test]
fn qwen35_steps_q8() {
    golden_steps("qwen35", true, GgmlCpu, None);
}

#[test]
fn qwen35_batch() {
    golden_batch("qwen35", GgmlCpu);
}

#[test]
fn qwen35_verify() {
    golden_verify("qwen35", GgmlCpu, false);
}

#[test]
fn qwen35_sites() {
    golden_sites("qwen35");
}

#[test]
fn qwen35_taps() {
    golden_taps("qwen35", GgmlCpu);
}

#[test]
fn qwen35moe_steps_f32() {
    golden_steps("qwen35moe", false, F32, None);
}

#[test]
fn qwen35moe_steps_ggml() {
    golden_steps("qwen35moe", false, GgmlCpu, None);
}

#[test]
fn qwen35moe_steps_q8() {
    golden_steps("qwen35moe", true, GgmlCpu, None);
}

#[test]
fn qwen35moe_batch() {
    golden_batch("qwen35moe", GgmlCpu);
}

#[test]
fn qwen35moe_verify() {
    golden_verify("qwen35moe", GgmlCpu, false);
}

#[test]
fn qwen35moe_sites() {
    golden_sites("qwen35moe");
}

#[test]
fn qwen35moe_taps() {
    golden_taps("qwen35moe", GgmlCpu);
}

#[test]
fn gemma4_steps_f32() {
    golden_steps("gemma4", false, F32, None);
}

#[test]
fn gemma4_steps_ggml() {
    golden_steps("gemma4", false, GgmlCpu, None);
}

#[test]
fn gemma4_steps_q8() {
    golden_steps("gemma4", true, F32, None);
}

#[test]
fn gemma4_batch() {
    golden_batch("gemma4", F32);
}

#[test]
fn gemma4_verify() {
    golden_verify("gemma4", F32, true);
}

#[test]
fn gemma4_sites() {
    golden_sites("gemma4");
}

#[test]
fn gemma4_taps() {
    golden_taps("gemma4", F32);
}

#[test]
fn dory_steps_f32() {
    golden_steps("dory", false, F32, None);
}

#[test]
fn dory_steps_ggml() {
    golden_steps("dory", false, GgmlCpu, None);
}

#[test]
fn dory_steps_q8() {
    golden_steps("dory", true, F32, None);
}

#[test]
fn dory_steps_loops() {
    for l in [1, 3] {
        golden_steps("dory", false, F32, Some(l));
        golden_steps("dory", false, GgmlCpu, Some(l));
    }
}

#[test]
fn dory_batch() {
    golden_batch("dory", GgmlCpu);
}

#[test]
fn dory_verify() {
    golden_verify("dory", F32, true);
}

#[test]
fn dory_sites() {
    golden_sites("dory");
}

#[test]
fn dory_taps() {
    golden_taps("dory", F32);
}
