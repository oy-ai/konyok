// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The dory2 scores in plain f64 loops: the small checkpoint at 1, 2 and 4 loops, computed from
//! the equations with no brick, kernel or `konyok-gdn` function, against `eval_graph`; plus a
//! check that every conditioned part changes the scores, and the loaded model against the same
//! loops at every token of a prompt, run at once and token by token.

use crate::common;
use common::*;

use konyok_loader::MetaValue;
use konyok_loader::source::WeightSource;
use std::sync::Arc;

type Rows = Vec<Vec<f64>>;

/// The small file's sizes, from its metadata header.
struct Sizes {
    layer_count: usize,
    hidden: usize,
    head_count: usize,
    kv_head_count: usize,
    head_dim: usize,
    epsilon: f64,
    input_layers: usize,
    recurrent_layers: usize,
    pattern: Vec<char>,
    cond_dim: usize,
    loop_budget: usize,
    conv_taps: usize,
    inner: usize,
    state_dim: usize,
    value_heads: usize,
    key_heads: usize,
    steps: usize,
}

fn read_sizes(source: &dyn WeightSource) -> Sizes {
    let meta = source.metadata();
    let number = |key: &str| -> usize {
        match meta.get(&format!("dory2.{key}")) {
            Some(MetaValue::UInt(value)) => *value as usize,
            _ => panic!("metadata: dory2.{key}"),
        }
    };
    let epsilon = match meta.get("dory2.attention.layer_norm_rms_epsilon") {
        Some(MetaValue::Float(value)) => *value,
        _ => panic!("metadata: epsilon"),
    };
    let pattern = match meta.get("dory2.layer_pattern") {
        Some(MetaValue::Str(text)) => text.chars().collect(),
        _ => panic!("metadata: layer_pattern"),
    };
    Sizes {
        layer_count: number("block_count"),
        hidden: number("embedding_length"),
        head_count: number("attention.head_count"),
        kv_head_count: number("attention.head_count_kv"),
        head_dim: number("attention.key_length"),
        epsilon,
        input_layers: number("input_layer_count"),
        recurrent_layers: number("recurrent_layer_count"),
        pattern,
        cond_dim: number("loop_conditioning.hidden_size"),
        loop_budget: number("loop_conditioning.max_loops"),
        conv_taps: number("ssm.conv_kernel"),
        inner: number("ssm.inner_size"),
        state_dim: number("ssm.state_size"),
        value_heads: number("ssm.time_step_rank"),
        key_heads: number("ssm.group_count"),
        steps: number("ssm.householder_count"),
    }
}

/// One tensor of the small file as f64 values (the file stores F32, row-major).
fn read(source: &dyn WeightSource, name: &str) -> Vec<f64> {
    let tensor = source.tensor(name).unwrap();
    assert!(
        matches!(tensor.dtype, konyok_core::DType::F32),
        "{name}: F32"
    );
    tensor
        .bytes
        .as_ref()
        .chunks_exact(4)
        .map(|block| f64::from(f32::from_le_bytes([block[0], block[1], block[2], block[3]])))
        .collect()
}

/// `row @ w^T + b` for the `{stem}.weight` matrix and the `{stem}.bias` vector.
fn linear_bias(source: &dyn WeightSource, stem: &str, row: &[f64]) -> Vec<f64> {
    let weight = read(source, &format!("{stem}.weight"));
    let bias = read(source, &format!("{stem}.bias"));
    matmul_row(&weight, row, Some(&bias))
}

/// One row of a matmul: `y[o] = sum(x[i] * w[o * columns + i]) + bias[o]`; the columns of the
/// `[out, columns]` matrix `w` follow from the row width.
fn matmul_row(weight: &[f64], row: &[f64], bias: Option<&[f64]>) -> Vec<f64> {
    let columns = row.len();
    (0..weight.len() / columns)
        .map(|out| {
            let total: f64 = (0..columns)
                .map(|col| row[col] * weight[out * columns + col])
                .sum();
            total + bias.map_or(0.0, |bias| bias[out])
        })
        .collect()
}

fn dot(first: &[f64], second: &[f64]) -> f64 {
    first.iter().zip(second).map(|(a, b)| a * b).sum()
}

fn pair(first: &[f64], second: &[f64], f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    first.iter().zip(second).map(|(a, b)| f(*a, *b)).collect()
}

fn triple(
    first: &[f64],
    second: &[f64],
    third: &[f64],
    f: impl Fn(f64, f64, f64) -> f64,
) -> Vec<f64> {
    first
        .iter()
        .zip(second)
        .zip(third)
        .map(|((a, b), c)| f(*a, *b, *c))
        .collect()
}

fn add_into(target: &mut [f64], other: &[f64]) {
    target
        .iter_mut()
        .zip(other)
        .for_each(|(value, add)| *value += add);
}

/// `row / sqrt(mean(row^2) + epsilon)`.
fn rms(row: &[f64], epsilon: f64) -> Vec<f64> {
    let scale = 1.0 / (dot(row, row) / row.len() as f64 + epsilon).sqrt();
    row.iter().map(|value| value * scale).collect()
}

fn rms_weighted(row: &[f64], weight: &[f64], epsilon: f64) -> Vec<f64> {
    pair(&rms(row, epsilon), weight, |value, gain| value * gain)
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f64) -> f64 {
    value * sigmoid(value)
}

fn soft_plus(value: f64) -> f64 {
    if value > 20.0 {
        value
    } else {
        (1.0 + value.exp()).ln()
    }
}

/// The conditioning wave row: `cos` of the first half, `sin` of the second, the angle of column
/// `col` being `100 * position * exp(-ln(100) * col / half)`.
fn wave_row(position: f64, width: usize) -> Vec<f64> {
    let half = width / 2;
    let angles: Vec<f64> = (0..half)
        .map(|col| 100.0 * position * (-100.0f64.ln() * col as f64 / half as f64).exp())
        .collect();
    angles
        .iter()
        .map(|angle| angle.cos())
        .chain(angles.iter().map(|angle| angle.sin()))
        .collect()
}

/// `row / sqrt(sum(row^2) + epsilon)` (the GDP key and query normalization).
fn unit_row(row: &[f64], epsilon: f64) -> Vec<f64> {
    let scale = 1.0 / (dot(row, row) + epsilon).sqrt();
    row.iter().map(|value| value * scale).collect()
}

enum LayerState {
    Attention {
        keys: Vec<Vec<f64>>,
        values: Vec<Vec<f64>>,
    },
    Delta {
        window: Vec<Vec<f64>>,
        cells: Vec<f64>,
    },
}

/// The parts the `each_part_matters` test leaves out, one at a time; `half_cache` rounds the
/// attention keys and values to F16, as the engine's default cache stores them.
#[derive(Clone, Copy, Debug, Default)]
struct Skip {
    input_mix: bool,
    exit_gate: bool,
    adapters: bool,
    key_head_remainder: bool,
    half_cache: bool,
}

/// The state a layer instance starts from: zeros, as the reference interpreter's states are.
fn fresh_state(sizes: &Sizes, layer: usize) -> Option<LayerState> {
    let value_dim = sizes.inner / sizes.value_heads;
    let conv_width = sizes.steps * sizes.value_heads * value_dim
        + (sizes.steps + 1) * sizes.key_heads * sizes.state_dim;
    match sizes.pattern[layer] {
        'M' => Some(LayerState::Delta {
            window: vec![vec![0.0; conv_width]; sizes.conv_taps - 1],
            cells: vec![0.0; sizes.value_heads * value_dim * sizes.state_dim],
        }),
        '*' => Some(LayerState::Attention {
            keys: Vec::new(),
            values: Vec::new(),
        }),
        _ => None,
    }
}

fn key_head(sizes: &Sizes, skip: &Skip, value_head: usize) -> usize {
    if skip.key_head_remainder {
        value_head % sizes.key_heads
    } else {
        value_head / (sizes.value_heads / sizes.key_heads)
    }
}

/// The attention block: no positions, the causal softmax of `q k / sqrt(head_dim)` over the
/// tokens up to the current one; the keys and values of every loop are their own.
fn attention_block(
    source: &dyn WeightSource,
    sizes: &Sizes,
    layer: usize,
    rows: &Rows,
    skip: &Skip,
    state: &mut LayerState,
) -> Rows {
    let LayerState::Attention { keys, values } = state else {
        panic!("attention state");
    };
    let weight = |suffix: &str| read(source, &format!("blk.{layer}.{suffix}"));
    let query = weight("attn_q.weight");
    let key = weight("attn_k.weight");
    let value = weight("attn_v.weight");
    let output = weight("attn_output.weight");
    let group = sizes.head_count / sizes.kv_head_count;
    let scale = 1.0 / (sizes.head_dim as f64).sqrt();
    let mut result = Vec::with_capacity(rows.len());
    for row in rows {
        let query_row = matmul_row(&query, row, None);
        let key_row = matmul_row(&key, row, None);
        let value_row = matmul_row(&value, row, None);
        let stored = |row: Vec<f64>| -> Vec<f64> {
            if !skip.half_cache {
                return row;
            }
            row.iter()
                .map(|value| f64::from(half::f16::from_f32(*value as f32).to_f32()))
                .collect()
        };
        keys.push(stored(key_row));
        values.push(stored(value_row));
        let mut mixed = vec![0.0; sizes.head_count * sizes.head_dim];
        for head in 0..sizes.head_count {
            let kv = (head / group) * sizes.head_dim;
            let start = head * sizes.head_dim;
            let query_part = &query_row[start..start + sizes.head_dim];
            let mut scores: Vec<f64> = (0..keys.len())
                .map(|past| dot(query_part, &keys[past][kv..kv + sizes.head_dim]) * scale)
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            scores
                .iter_mut()
                .for_each(|score| *score = (*score - peak).exp());
            let total: f64 = scores.iter().sum();
            for (past, weight) in scores.iter().enumerate() {
                for col in 0..sizes.head_dim {
                    mixed[start + col] += weight / total * values[past][kv + col];
                }
            }
        }
        result.push(matmul_row(&output, &mixed, None));
    }
    result
}

/// The GDP block: the conv input `[v, k, q]` once per token, the causal convolution with silu
/// (the last tap the current token), the delta-rule state with its own decay per token, the silu
/// gate, the group norm, `ssm_norm` and `ssm_out`.
fn delta_block(
    source: &dyn WeightSource,
    sizes: &Sizes,
    layer: usize,
    rows: &Rows,
    skip: &Skip,
    state: &mut LayerState,
) -> Rows {
    let LayerState::Delta { window, cells } = state else {
        panic!("GDP state");
    };
    let value_dim = sizes.inner / sizes.value_heads;
    let head_span = sizes.value_heads * value_dim;
    let key_span = sizes.key_heads * sizes.state_dim;
    let conv_width = sizes.steps * head_span + sizes.steps * key_span + key_span;
    let weight = |suffix: &str| read(source, &format!("blk.{layer}.{suffix}"));
    let query = weight("attn_q.weight");
    let key = weight("attn_k.weight");
    let value = weight("attn_v.weight");
    let gate = weight("attn_gate.weight");
    let alpha = weight("ssm_alpha.weight");
    let beta = weight("ssm_beta.weight");
    let conv = weight("ssm_conv1d.weight");
    let decay = weight("ssm_a");
    let dt_bias = weight("ssm_dt.bias");
    let ssm_norm = weight("ssm_norm.weight");
    let out_weight = weight("ssm_out.weight");
    let group = sizes.inner / sizes.key_heads;
    let read_scale = 1.0 / (sizes.state_dim as f64).sqrt();
    let cell_span = value_dim * sizes.state_dim;
    let mut result = Vec::with_capacity(rows.len());
    for row in rows {
        let query_row = matmul_row(&query, row, None);
        let key_row = matmul_row(&key, row, None);
        let value_row = matmul_row(&value, row, None);
        let gate_row = matmul_row(&gate, row, None);
        let alpha_row = matmul_row(&alpha, row, None);
        let beta_row = matmul_row(&beta, row, None);
        let mut conv_row = value_row.clone();
        conv_row.extend_from_slice(&key_row);
        conv_row.extend_from_slice(&query_row);
        let mut input_rows: Vec<&[f64]> = window.iter().map(Vec::as_slice).collect();
        input_rows.push(&conv_row);
        let convolved: Vec<f64> = (0..conv_width)
            .map(|col| {
                let total: f64 = (0..sizes.conv_taps)
                    .map(|tap| input_rows[tap][col] * conv[col * sizes.conv_taps + tap])
                    .sum();
                silu(total)
            })
            .collect();
        window.push(conv_row);
        if window.len() >= sizes.conv_taps {
            window.remove(0);
        }
        let value_span = sizes.steps * head_span;
        let key_span_total = sizes.steps * key_span;
        let conv_values = &convolved[0..value_span];
        let conv_keys = &convolved[value_span..value_span + key_span_total];
        let conv_queries = &convolved[value_span + key_span_total..];
        let mut read_out = vec![0.0; sizes.value_heads * value_dim];
        for value_head in 0..sizes.value_heads {
            let head_base = value_head * cell_span;
            let factor =
                (decay[value_head] * soft_plus(alpha_row[value_head] + dt_bias[value_head])).exp();
            cells[head_base..head_base + cell_span]
                .iter_mut()
                .for_each(|value| *value *= factor);
            for step in 0..sizes.steps {
                let head = key_head(sizes, skip, value_head);
                let key_start = step * key_span + head * sizes.state_dim;
                let key_part = unit_row(&conv_keys[key_start..key_start + sizes.state_dim], 1e-6);
                let value_start = step * head_span + value_head * value_dim;
                let beta_step = sigmoid(beta_row[step * sizes.value_heads + value_head]);
                for index in 0..value_dim {
                    let start = head_base + index * sizes.state_dim;
                    let state_row = &mut cells[start..start + sizes.state_dim];
                    let delta =
                        (conv_values[value_start + index] - dot(state_row, &key_part)) * beta_step;
                    state_row
                        .iter_mut()
                        .zip(&key_part)
                        .for_each(|(state, key)| *state += delta * key);
                }
            }
            let head = key_head(sizes, skip, value_head);
            let query_part = unit_row(
                &conv_queries[head * sizes.state_dim..(head + 1) * sizes.state_dim],
                1e-6,
            );
            for index in 0..value_dim {
                let start = head_base + index * sizes.state_dim;
                let total = dot(&cells[start..start + sizes.state_dim], &query_part);
                read_out[value_head * value_dim + index] = total * read_scale;
            }
        }
        let gated: Vec<f64> = pair(&read_out, &gate_row, |value, part| value * silu(part));
        let grouped: Vec<f64> = gated
            .chunks(group)
            .flat_map(|part| rms(part, sizes.epsilon))
            .collect();
        let weighted: Vec<f64> = pair(&grouped, &ssm_norm, |value, gain| value * gain);
        result.push(matmul_row(&out_weight, &weighted, None));
    }
    result
}

fn block_forward(
    source: &dyn WeightSource,
    sizes: &Sizes,
    layer: usize,
    rows: &Rows,
    skip: &Skip,
    state: Option<&mut LayerState>,
) -> Rows {
    match sizes.pattern[layer] {
        '-' => {
            let up = read(source, &format!("blk.{layer}.ffn_up.weight"));
            let down = read(source, &format!("blk.{layer}.ffn_down.weight"));
            rows.iter()
                .map(|row| {
                    let activated: Vec<f64> = matmul_row(&up, row, None)
                        .iter()
                        .map(|value| value.max(0.0).powi(2))
                        .collect();
                    matmul_row(&down, &activated, None)
                })
                .collect()
        }
        '*' => attention_block(
            source,
            sizes,
            layer,
            rows,
            skip,
            state.expect("attention state"),
        ),
        'M' => delta_block(source, sizes, layer, rows, skip, state.expect("GDP state")),
        kind => panic!("layer {layer}: unknown kind {kind:?}"),
    }
}

/// One layer: the norm, the conditioning (when `cond` is given), the block and the residual.
fn layer_forward(
    source: &dyn WeightSource,
    sizes: &Sizes,
    layer: usize,
    rows: &Rows,
    cond: Option<&[f64]>,
    skip: &Skip,
    state: Option<&mut LayerState>,
) -> Rows {
    let weight = |suffix: &str| read(source, &format!("blk.{layer}.{suffix}"));
    let norm = weight("attn_norm.weight");
    let block_input: Rows = match cond {
        None => rows
            .iter()
            .map(|row| rms_weighted(row, &norm, sizes.epsilon))
            .collect(),
        Some(cond) => {
            let linear = |stem: &str| linear_bias(source, &format!("blk.{layer}.{stem}"), cond);
            let gamma_value = linear("loop_gamma");
            let beta_value = linear("loop_beta");
            let adapter_gate_value = linear("loop_adapter_gate");
            let adapter_down = weight("loop_adapter_down.weight");
            let adapter_up = weight("loop_adapter_up.weight");
            rows.iter()
                .map(|row| {
                    let mut entry = pair(
                        &rms_weighted(row, &norm, sizes.epsilon),
                        &gamma_value,
                        |value, gain| value * (1.0 + gain),
                    );
                    add_into(&mut entry, &beta_value);
                    if !skip.adapters {
                        let down = matmul_row(&adapter_down, &entry, None);
                        let product = pair(&adapter_gate_value, &down, |gain, value| gain * value);
                        let up = matmul_row(&adapter_up, &product, None);
                        add_into(&mut entry, &up);
                    }
                    entry
                })
                .collect()
        }
    };
    let block_output = block_forward(source, sizes, layer, &block_input, skip, state);
    match cond {
        None => rows
            .iter()
            .zip(&block_output)
            .map(|(row, part)| pair(row, part, |value, change| value + change))
            .collect(),
        Some(cond) => {
            let loop_gate_value = linear_bias(source, &format!("blk.{layer}.loop_gate"), cond);
            rows.iter()
                .zip(&block_output)
                .map(|(row, part)| {
                    triple(row, part, &loop_gate_value, |value, change, gate| {
                        value + change * (1.0 + gate)
                    })
                })
                .collect()
        }
    }
}

/// The dory2 scores of every token in plain f64 loops: the whole prompt at once, every state at
/// zero, `loops` passes of the recurrent block; `skip` leaves parts out.
fn plain_rows(source: &dyn WeightSource, ids: &[u32], loops: usize, skip: &Skip) -> Rows {
    let sizes = read_sizes(source);
    let table = read(source, "token_embd.weight");
    let mut rows: Rows = ids
        .iter()
        .map(|id| table[*id as usize * sizes.hidden..(*id as usize + 1) * sizes.hidden].to_vec())
        .collect();
    for layer in 0..sizes.input_layers {
        let mut state = fresh_state(&sizes, layer);
        rows = layer_forward(source, &sizes, layer, &rows, None, skip, state.as_mut());
    }
    let hidden = rows;
    let mut state_rows = hidden.clone();
    let mut last_cond = vec![0.0; sizes.cond_dim];
    let entry_norm = read(source, "loop_entry_norm.weight");
    let state_alpha = read(source, "state_alpha.weight");
    for loop_index in 0..loops {
        let work: Rows = state_rows
            .iter()
            .zip(&hidden)
            .map(|(state_row, hidden_row)| pair(state_row, hidden_row, |value, add| value + add))
            .collect();
        let progress = (loop_index + 1) as f64 / loops as f64;
        let budget = loops.min(sizes.loop_budget) as f64 / sizes.loop_budget as f64;
        let mut cond_row = wave_row(progress, sizes.cond_dim);
        cond_row.extend(wave_row(budget, sizes.cond_dim));
        let activated: Vec<f64> = linear_bias(source, "loop_cond_up", &cond_row)
            .iter()
            .map(|value| silu(*value))
            .collect();
        let cond = linear_bias(source, "loop_cond_down", &activated);
        last_cond = cond.clone();
        let mut entry: Rows = if loop_index == 0 {
            work.clone()
        } else {
            let gamma_value = linear_bias(source, "loop_entry_gamma", &cond);
            let beta_value = linear_bias(source, "loop_entry_beta", &cond);
            let mix_value = linear_bias(source, "loop_input_mix", &cond);
            work.iter()
                .zip(&hidden)
                .map(|(row, hidden_row)| {
                    let mut value = pair(
                        &rms_weighted(row, &entry_norm, sizes.epsilon),
                        &gamma_value,
                        |value, gain| value * (1.0 + gain),
                    );
                    add_into(&mut value, &beta_value);
                    if !skip.input_mix {
                        value = triple(&mix_value, hidden_row, &value, |mix, hidden, value| {
                            value + mix * hidden
                        });
                    }
                    value
                })
                .collect()
        };
        let mut states: Vec<Option<LayerState>> = (0..sizes.recurrent_layers)
            .map(|offset| fresh_state(&sizes, sizes.input_layers + offset))
            .collect();
        for (offset, state) in states.iter_mut().enumerate() {
            let layer = sizes.input_layers + offset;
            entry = layer_forward(
                source,
                &sizes,
                layer,
                &entry,
                Some(&cond),
                skip,
                state.as_mut(),
            );
        }
        let exit = linear_bias(source, "loop_exit_gate", &cond);
        let first = if loop_index == 0 { 1.0 } else { 0.0 };
        let coefficient: Vec<f64> = exit
            .iter()
            .map(|gain| first + if skip.exit_gate { 0.0 } else { *gain })
            .collect();
        for token in 0..ids.len() {
            let updated = linear_bias(source, "state_update", &work[token]);
            let beta_row = pair(&updated, &state_alpha, |value, alpha| {
                sigmoid(value) * soft_plus(alpha)
            });
            let delta = pair(&entry[token], &state_rows[token], |result, state| {
                result - state
            });
            let step = triple(&coefficient, &beta_row, &delta, |gain, beta, difference| {
                gain * beta * difference
            });
            state_rows[token] = pair(&state_rows[token], &step, |state, part| state + part);
        }
    }
    for layer in sizes.input_layers + sizes.recurrent_layers..sizes.layer_count {
        let mut state = fresh_state(&sizes, layer);
        state_rows = layer_forward(
            source,
            &sizes,
            layer,
            &state_rows,
            Some(&last_cond),
            skip,
            state.as_mut(),
        );
    }
    let output_norm = read(source, "output_norm.weight");
    let output_weight = read(source, "output.weight");
    state_rows
        .iter()
        .map(|row| {
            let normalized = rms_weighted(row, &output_norm, sizes.epsilon);
            matmul_row(&output_weight, &normalized, None)
        })
        .collect()
}

/// [`plain_rows`] of the last token.
fn plain_scores(source: &dyn WeightSource, ids: &[u32], loops: usize, skip: &Skip) -> Vec<f64> {
    plain_rows(source, ids, loops, skip).pop().unwrap()
}

/// The reference interpreter's scores of the last token at `loops` loops.
fn reference_scores(source: &Arc<dyn WeightSource>, ids: &[u32], loops: usize) -> Vec<f32> {
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let patch = konyok_mdf::patch::parse_set(
        &format!("hparams.n_loops={{value: {loops}}}"),
        &konyok_mdf::Limits::DEFAULT,
    )
    .unwrap();
    let arch = konyok_exec::arch::GraphArch { id: "dory2" };
    let resolved = arch.resolve_mdf_with(source.as_ref(), &[patch]).unwrap();
    let mut graph = konyok_ir::build::types(&resolved).unwrap();
    konyok_ir::build::weights(&mut graph, &resolved).unwrap();
    konyok_ir::build::states(&mut graph).unwrap();
    konyok_exec::reference::eval_graph(&graph, &resolved, source.as_ref(), ids).unwrap()
}

/// The plain f64 loops agree with the bricks at 1, 2 and 4 loops (absolute 1e-3).
#[test]
fn plain_loops_equal_the_bricks() {
    let source: Arc<dyn WeightSource> =
        Arc::from(konyok_loader::open_weights(&tiny("dory2", false)).unwrap());
    let ids = prompt(9, 277);
    for loops in [1usize, 2, 4] {
        let want = reference_scores(&source, &ids, loops);
        let got = plain_scores(source.as_ref(), &ids, loops, &Skip::default());
        assert_eq!(got.len(), want.len(), "{loops} loops: one row of scores");
        let worst = got
            .iter()
            .zip(&want)
            .map(|(plain, brick)| (*plain - f64::from(*brick)).abs())
            .fold(0.0f64, f64::max);
        assert!(worst <= 1e-3, "{loops} loops: |Δ| {worst}");
    }
}

/// Each conditioned part changes the scores at 2 loops by more than 1e-3: the agreement test can
/// see a mistake there.
#[test]
fn each_part_matters() {
    let source: Arc<dyn WeightSource> =
        Arc::from(konyok_loader::open_weights(&tiny("dory2", false)).unwrap());
    let ids = prompt(9, 277);
    let full = plain_scores(source.as_ref(), &ids, 2, &Skip::default());
    let parts = [
        Skip {
            input_mix: true,
            ..Skip::default()
        },
        Skip {
            exit_gate: true,
            ..Skip::default()
        },
        Skip {
            adapters: true,
            ..Skip::default()
        },
        Skip {
            key_head_remainder: true,
            ..Skip::default()
        },
    ];
    for skip in parts {
        let got = plain_scores(source.as_ref(), &ids, 2, &skip);
        let worst = pair(&full, &got, |first, second| (first - second).abs())
            .into_iter()
            .fold(0.0f64, f64::max);
        assert!(
            worst > 1e-3,
            "{skip:?}: |Δ| {worst} leaves the scores unchanged"
        );
    }
}

/// The largest distance between two sets of scores.
fn worst_distance(first: &Rows, second: &Rows) -> f64 {
    assert_eq!(first.len(), second.len());
    first
        .iter()
        .flatten()
        .zip(second.iter().flatten())
        .map(|(first, second)| (first - second).abs())
        .fold(0.0, f64::max)
}

/// The loaded model's scores of every token with a cache of type `cache_type`: the prompt at
/// once, and one token at a time.
fn model_rows(path: &std::path::Path, ids: &[u32], cache_type: konyok_core::DType) -> [Rows; 2] {
    let options = konyok_graph::LoadOptions {
        n_ctx: 256,
        kv_dtype: cache_type,
        ..Default::default()
    };
    let model = load_graph("dory2", path, &options);
    let lm = model.as_causal_lm().unwrap();
    let wide = |row: &[f32]| {
        row.iter()
            .map(|value| f64::from(*value))
            .collect::<Vec<f64>>()
    };
    let all = forward(lm, &[(ids, true)], &mut [&mut new_cache(lm)]).remove(0);
    let whole = all.chunks_exact(all.len() / ids.len()).map(wide).collect();
    let mut cache = new_cache(lm);
    let single = ids
        .iter()
        .map(|id| wide(&forward(lm, &[(&[*id], false)], &mut [&mut cache]).remove(0)))
        .collect();
    [whole, single]
}

/// Six small files with different random weights.
const SEEDS: [u64; 6] = [3, 7, 11, 12, 13, 14];

fn seeded(seed: u64) -> std::path::PathBuf {
    link();
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let dir = konyok_testkit::tiny::scratch_dir(&format!("dory2-reference-{seed}"));
    konyok_testkit::tiny::mdf::write("dory2", &dir, seed).unwrap()
}

/// With an F32 cache the model equals the f64 loops at every token, below, at and above the 16
/// tokens of a GDP chunk and the 64 of tiled attention.
///
/// The limit is twice the largest distance f32 rounding gives on these files, 2.5e-4. A wrong
/// constant is far above it: 1e-5 in place of 1e-6 in the GDP key and query norm gives 2.1e-2.
#[test]
fn the_model_equals_the_plain_loops() {
    let mut worst = 0.0f64;
    for seed in SEEDS {
        let path = seeded(seed);
        let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
        for length in [9usize, 32, 100] {
            let ids = prompt(length, 277);
            let want = plain_rows(source.as_ref(), &ids, 2, &Skip::default());
            for (way, got) in ["at once", "token by token"].iter().zip(model_rows(
                &path,
                &ids,
                konyok_core::DType::F32,
            )) {
                let distance = worst_distance(&got, &want);
                println!("seed {seed}, {length} tokens, {way}: {distance:.2e}");
                worst = worst.max(distance);
            }
        }
    }
    assert!(worst <= 5e-4, "|Δ| {worst:.2e}");
}

/// With the default F16 cache both ways of running a prompt stay as close to the f64 loops with
/// F16 keys and values as F16 allows. A value next to a rounding boundary may round the other way
/// in either of them, so the limit of a file is what rounding all of its keys and values costs.
#[test]
fn a_half_cache_costs_no_more_than_its_rounding() {
    let half = Skip {
        half_cache: true,
        ..Skip::default()
    };
    for seed in SEEDS {
        let path = seeded(seed);
        let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
        let ids = prompt(32, 277);
        let want = plain_rows(source.as_ref(), &ids, 2, &half);
        let exact = plain_rows(source.as_ref(), &ids, 2, &Skip::default());
        let limit = worst_distance(&want, &exact);
        for (way, got) in ["at once", "token by token"].iter().zip(model_rows(
            &path,
            &ids,
            konyok_core::DType::F16,
        )) {
            let distance = worst_distance(&got, &want);
            println!("seed {seed}, {way}: {distance:.2e}, F16 costs {limit:.2e}");
            assert!(
                distance <= limit,
                "seed {seed}, {way}: |Δ| {distance:.2e} > {limit:.2e}"
            );
        }
    }
}
