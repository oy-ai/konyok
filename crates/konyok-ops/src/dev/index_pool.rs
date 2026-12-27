// SPDX-License-Identifier: Apache-2.0

//! CubeCL kernels for the `index` brick's pool variant (qwen4exp QSA), the references of
//! `konyok_bricks::bricks::index_pool`. One cube per row: the query of the row (per head
//! `RMSNorm(q_w·x)·qn`, NeoX rope of the first `rot_count` dims at the row position), the pooled
//! keys visible to the row (mean of `pool` raw keys, `RMSNorm·kn`, rope at `j·pool`), the scores
//! `Σ_h relu(q_h·pk_j)·scale`, and the kept pools (all when `nv <= top_k/pool`, else the
//! `top_k/pool` highest, ties to the lower pool id, ascending).
//!
//! `Numerics::Exact`: every reduction is one sequential sum in index order and the rope uses the
//! caller-supplied `cos_table` / `sin_table` (indexed `[position · (n_rot/2) + frequency]`, the
//! same angles the reference computes), so the bits do not depend on the cube width or the device;
//! cube-cpu runs one unit per cube and no shuffle assumes a wider plane. [`topk_rows_kernel`] is
//! the same selection over a ready score row, reusable by other index kernels.
//!
//! Launcher `ops.index_pool`. Args `a` (u32 each; `f32` as `f32::to_bits`):
//! `[rows, width, dim, heads, pool, top_k, n_rot, pos0, score_w, eps, scale, pool_inverse,
//! dim_float]`. Bufs: `[x, state, wq, qn, kn, cos_table, sin_table, scratch, out_ids,
//! out_scores]`; the last two are the outputs (`out_ids [rows, 1 + top_k/pool]` and
//! `out_scores [rows, score_w]`, both f32). `scratch` is `[rows, heads*dim + dim + score_w]`
//! workspace (the query, one pooled key, the scores).

use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_backend::devcaps::DevCaps;
use konyok_backend::ltrace::Disp;
use konyok_core::{Error, Plugin, Result};
use konyok_kernel::launch::{LaunchCx, LaunchRegistry, Launcher};

/// The keep-top-k selection shared by [`topk_rows_kernel`] and [`index_pool_kernel`]: of the
/// `count` scores at `work[work_base ..]`, the `keep` highest (ties to the lower index) in
/// ascending index order into `out[out_base ..]` (count first, then `keep` slots; when
/// `count <= keep` the ids `0 .. count` followed by a large padding). Consumes the scores (the
/// picked ones are overwritten); sequential, no shuffles.
#[cube]
fn keep_top(
    work: &mut Tensor<f32>,
    work_base: usize,
    count: usize,
    keep: usize,
    out: &mut Tensor<f32>,
    out_base: usize,
) {
    if count <= keep {
        out[out_base] = count as f32;
        let mut element = 0;
        while element < count {
            out[out_base + 1 + element] = element as f32;
            element += 1;
        }
        let mut padding = count;
        while padding < keep {
            out[out_base + 1 + padding] = f32::new(1e30_f32);
            padding += 1;
        }
    } else {
        let mut slot = 0;
        while slot < keep {
            let mut best = 0;
            let mut best_score = work[work_base];
            let mut element = 1;
            while element < count {
                let value = work[work_base + element];
                if value > best_score {
                    best_score = value;
                    best = element;
                }
                element += 1;
            }
            out[out_base + 1 + slot] = best as f32;
            work[work_base + best] = f32::new(-1e38_f32);
            slot += 1;
        }
        out[out_base] = keep as f32;
        let mut outer = 1;
        while outer < 1 + keep {
            let mut inner = outer;
            while inner > 1 && out[out_base + inner] < out[out_base + inner - 1] {
                let swap_value = out[out_base + inner];
                out[out_base + inner] = out[out_base + inner - 1];
                out[out_base + inner - 1] = swap_value;
                inner -= 1;
            }
            outer += 1;
        }
    }
}

/// The top-k selection of one score row, reusable: `scores[row·w .. row·w + nv]`, the `k` highest
/// (ties to the lower index) ascending into `out[row·(1+k) ..]` (count first, `k` slots, a large
/// padding past the count). One cube per row; sequential, no shuffles.
#[cube(launch)]
pub fn topk_rows_kernel(
    scores: &Tensor<f32>,
    work: &mut Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    row_width: u32,
    score_count: u32,
    keep_count: u32,
) {
    if CUBE_POS >= rows as usize {
        terminate!();
    }
    let row = CUBE_POS;
    let row_width = row_width as usize;
    let score_count = score_count as usize;
    let keep_count = keep_count as usize;
    if score_count > keep_count {
        let mut element = 0;
        while element < score_count {
            work[row * score_count + element] = scores[row * row_width + element];
            element += 1;
        }
    }
    keep_top(
        work,
        row * score_count,
        score_count,
        keep_count,
        out,
        row * (1 + keep_count),
    );
}

/// RMS-normalise the `dim` values at `scratch[base ..]` (sum of squares in index order,
/// `1 / sqrt(mean + eps)`, then times `norm_weight`) and rotate the first `2·halves` of them
/// NeoX-style with the table angles of `position`.
#[cube]
fn normalize_rotate(
    scratch: &mut Tensor<f32>,
    base: usize,
    norm_weight: &Tensor<f32>,
    cos_table: &Tensor<f32>,
    sin_table: &Tensor<f32>,
    position: usize,
    dim: usize,
    halves: usize,
    dim_float: f32,
    eps: f32,
) {
    let mut squares = f32::new(0.0_f32);
    let mut element = 0;
    while element < dim {
        let value = scratch[base + element];
        squares += value * value;
        element += 1;
    }
    let norm = f32::new(1.0_f32) / (squares / dim_float + eps).sqrt();
    let mut element = 0;
    while element < dim {
        scratch[base + element] = scratch[base + element] * norm * norm_weight[element];
        element += 1;
    }
    let mut frequency = 0;
    while frequency < halves {
        let cosine = cos_table[position * halves + frequency];
        let sine = sin_table[position * halves + frequency];
        let pair_first = scratch[base + frequency];
        let pair_second = scratch[base + frequency + halves];
        scratch[base + frequency] = pair_first * cosine - pair_second * sine;
        scratch[base + frequency + halves] = pair_first * sine + pair_second * cosine;
        frequency += 1;
    }
}

/// The `dim` query values of one head before the norm: `query_weight` rows `head·dim ..` times the
/// input row, each a sequential sum over the `width` columns, into `scratch[base ..]`.
#[cube]
fn project_head(
    input: &Tensor<f32>,
    query_weight: &Tensor<f32>,
    scratch: &mut Tensor<f32>,
    base: usize,
    row: usize,
    head: usize,
    dim: usize,
    width: usize,
) {
    let mut element = 0;
    while element < dim {
        let mut total = f32::new(0.0_f32);
        let mut column = 0;
        while column < width {
            total +=
                query_weight[(head * dim + element) * width + column] * input[row * width + column];
            column += 1;
        }
        scratch[base + element] = total;
        element += 1;
    }
}

/// The mean of the `pool` raw keys of pool `pool_index` (a sequential sum over the members, times
/// `pool_inverse`) into `scratch[base ..]`.
#[cube]
fn mean_pool(
    state: &Tensor<f32>,
    scratch: &mut Tensor<f32>,
    base: usize,
    pool_index: usize,
    pool: usize,
    dim: usize,
    pool_inverse: f32,
) {
    let mut element = 0;
    while element < dim {
        let mut total = f32::new(0.0_f32);
        let mut member = 0;
        while member < pool {
            total += state[(pool_index * pool + member) * dim + element];
            member += 1;
        }
        scratch[base + element] = total * pool_inverse;
        element += 1;
    }
}

/// `Σ_h relu(q_h · k)` over the `heads` queries at `scratch[query_base ..]` and the key at
/// `scratch[key_base ..]`, heads and dot products summed sequentially in index order.
#[cube]
fn positive_score(
    scratch: &mut Tensor<f32>,
    query_base: usize,
    key_base: usize,
    heads: usize,
    dim: usize,
) -> f32 {
    let mut score = f32::new(0.0_f32);
    let mut head = 0;
    while head < heads {
        let mut dot = f32::new(0.0_f32);
        let mut element = 0;
        while element < dim {
            dot += scratch[query_base + head * dim + element] * scratch[key_base + element];
            element += 1;
        }
        score += if dot > f32::new(0.0_f32) {
            dot
        } else {
            f32::new(0.0_f32)
        };
        head += 1;
    }
    score
}

/// The pool variant of `index`, one row per cube. See the module doc for the arithmetic and the
/// summation order (sequential, index order, matching `konyok_bricks::bricks::index_pool`).
#[cube(launch)]
pub fn index_pool_kernel(
    input: &Tensor<f32>,
    state: &Tensor<f32>,
    query_weight: &Tensor<f32>,
    query_norm: &Tensor<f32>,
    key_norm: &Tensor<f32>,
    cos_table: &Tensor<f32>,
    sin_table: &Tensor<f32>,
    scratch: &mut Tensor<f32>,
    out_ids: &mut Tensor<f32>,
    out_scores: &mut Tensor<f32>,
    rows: u32,
    width: u32,
    dim: u32,
    heads: u32,
    pool: u32,
    top_count: u32,
    rot_count: u32,
    first_position: u32,
    score_width: u32,
    eps: f32,
    scale: f32,
    pool_inverse: f32,
    dim_float: f32,
) {
    if CUBE_POS >= rows as usize {
        terminate!();
    }
    let row = CUBE_POS;
    let dim = dim as usize;
    let heads = heads as usize;
    let pool = pool as usize;
    let halves = (rot_count as usize) / 2;
    let position = first_position as usize + row;
    let visible = (position + 1) / pool;
    let score_width = score_width as usize;
    let query_base = row * (heads * dim + dim + score_width);
    let key_base = query_base + heads * dim;
    let score_base = key_base + dim;
    let mut head = 0;
    while head < heads {
        let head_base = query_base + head * dim;
        project_head(
            input,
            query_weight,
            scratch,
            head_base,
            row,
            head,
            dim,
            width as usize,
        );
        normalize_rotate(
            scratch, head_base, query_norm, cos_table, sin_table, position, dim, halves, dim_float,
            eps,
        );
        head += 1;
    }
    let mut pool_index = 0;
    while pool_index < visible {
        mean_pool(
            state,
            scratch,
            key_base,
            pool_index,
            pool,
            dim,
            pool_inverse,
        );
        normalize_rotate(
            scratch,
            key_base,
            key_norm,
            cos_table,
            sin_table,
            pool_index * pool,
            dim,
            halves,
            dim_float,
            eps,
        );
        let score = positive_score(scratch, query_base, key_base, heads, dim) * scale;
        scratch[score_base + pool_index] = score;
        out_scores[row * score_width + pool_index] = score;
        pool_index += 1;
    }
    let keep_per_row = (top_count as usize) / pool;
    keep_top(
        scratch,
        score_base,
        visible,
        keep_per_row,
        out_ids,
        row * (1 + keep_per_row),
    );
}

/// `ops.index_pool`: unpacks `a` and `bufs` and launches [`index_pool_kernel`] on one unit per cube
/// (the cubes are the rows; the work inside a cube is sequential, so the bits are
/// device-independent).
#[derive(Debug)]
pub(crate) struct IndexPoolLauncher;

impl Plugin for IndexPoolLauncher {
    fn id(&self) -> &'static str {
        "ops.index_pool"
    }
}

impl Launcher for IndexPoolLauncher {
    fn describe(&self, args: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [
            rows,
            width,
            dim,
            heads,
            pool,
            top_count,
            rot_count,
            first_position,
            score_width,
            ..,
        ] = args
        else {
            return None;
        };
        let (rows, width, dim, heads, pool, first_position, score_width) = (
            *rows as usize,
            *width as usize,
            *dim as usize,
            *heads as usize,
            *pool as usize,
            *first_position as usize,
            *score_width as usize,
        );
        if rows == 0 || dim == 0 || width == 0 || pool == 0 || heads == 0 {
            return None;
        }
        let halves = (*rot_count as usize) / 2;
        let raw_count = first_position + rows;
        let keep_per_row = (*top_count as usize) / pool;
        let (grid_width, grid_height, grid_depth) = konyok_backend::padded_grid(rows);
        Some(vec![Disp {
            name: "index_pool_kernel".to_string(),
            grid: [grid_width, grid_height, grid_depth],
            sizes: vec![
                (4 * rows * width) as u64,
                (4 * raw_count * dim) as u64,
                (4 * heads * dim * width) as u64,
                (4 * dim) as u64,
                (4 * dim) as u64,
                (4 * raw_count * halves) as u64,
                (4 * raw_count * halves) as u64,
                (4 * rows * (heads * dim + dim + score_width)) as u64,
                (4 * rows * (1 + keep_per_row)) as u64,
                (4 * rows * score_width) as u64,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, context: &LaunchCx<'_>, args: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = context;
        let [
            rows,
            width,
            dim,
            heads,
            pool,
            top_count,
            rot_count,
            first_position,
            score_width,
            eps_bits,
            scale_bits,
            inverse_bits,
            dim_bits,
        ] = args
        else {
            return Err(Error::Internal(format!(
                "ops.index_pool: args = {args:?}, want 13 args"
            )));
        };
        let tensors: &[CubeTensor; 10] = bufs.try_into().map_err(|_| {
            Error::Internal(format!("ops.index_pool: {} bufs, want 10", bufs.len()))
        })?;
        let client = tensors[0].client.clone();
        let units = crate::cube::launch_units(&client, 1);
        let [
            input,
            state,
            query_weight,
            query_norm,
            key_norm,
            cos_table,
            sin_table,
            scratch,
            out_ids,
            out_scores,
        ] = tensors
            .each_ref()
            .map(|tensor| tensor.clone().into_tensor_arg());
        index_pool_kernel::launch(
            &client,
            konyok_backend::cube_count(*rows as usize),
            cubecl::CubeDim::new_1d(units as u32),
            input,
            state,
            query_weight,
            query_norm,
            key_norm,
            cos_table,
            sin_table,
            scratch,
            out_ids,
            out_scores,
            *rows,
            *width,
            *dim,
            *heads,
            *pool,
            *top_count,
            *rot_count,
            *first_position,
            *score_width,
            f32::from_bits(*eps_bits),
            f32::from_bits(*scale_bits),
            f32::from_bits(*inverse_bits),
            f32::from_bits(*dim_bits),
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, IndexPoolLauncher);
