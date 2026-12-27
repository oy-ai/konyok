// SPDX-License-Identifier: Apache-2.0

//! The `index` pool variant (qwen4exp QSA) on the Cube back end: the `ops.index_pool` launcher of
//! `konyok_ops` against the host reference `index` brick (`Brick::eval`), on seeded inputs at
//! Qwen4-35B-A3B indexer shapes (4 heads × 128, width 2048, pools of 4, `top_k` 2048, NeoX rope on
//! 64 dims, theta 1e7: the header of the UD-Q4_K_XL GGUF). `T = 9` past position 2048 and
//! `T = 1` past 2600 (both keep 512 of more than 512 pools) on two sequences with different
//! histories, and `T = 9` from position 0 (all pools kept). The kept pool ids must be identical,
//! the scores within `terms · 2^-24 · Σ|terms| · scale` (+1e-6) of the reference recomputation,
//! and two runs bit-identical.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    use burn::tensor::{Device, Tensor, TensorData};
    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_backend::burn_cubecl::CubeBackend;
    use konyok_backend::devcaps::DevCaps;
    use konyok_core::GgmlType;
    use konyok_ir::ty::{Attrs, HostState, HostVal, HostW, SeqRows};
    use konyok_ir::BrickRegistry;
    use konyok_kernel::launch::{LaunchCx, LaunchRegistry};
    use konyok_mdf::resolved::{AttrVal, Val};

    /// One flat f32 buffer on `dev`.
    fn to_device(dev: &Device, values: Vec<f32>) -> CubeTensor {
        let count = values.len();
        Tensor::<1>::from_data(TensorData::new(values, [count]), dev)
            .try_into_primitive::<CubeBackend>()
            .unwrap()
    }

    /// The Qwen4 QSA index node's shape and attrs.
    #[derive(Clone, Copy)]
    struct Cfg {
        heads: usize,
        dim: usize,
        width: usize,
        pool: usize,
        top_count: usize,
        rot_count: usize,
        theta: f32,
        eps: f32,
    }

    fn attrs(cfg: &Cfg) -> Attrs {
        Attrs(vec![
            ("heads".into(), AttrVal::Val(Val::Int(cfg.heads as i64))),
            ("dim".into(), AttrVal::Val(Val::Int(cfg.dim as i64))),
            ("top_k".into(), AttrVal::Val(Val::Int(cfg.top_count as i64))),
            ("pool".into(), AttrVal::Val(Val::Int(cfg.pool as i64))),
            ("n_rot".into(), AttrVal::Val(Val::Int(cfg.rot_count as i64))),
            ("theta".into(), AttrVal::Val(Val::Float(f64::from(cfg.theta)))),
            ("eps".into(), AttrVal::Val(Val::Float(f64::from(cfg.eps)))),
            ("keys".into(), AttrVal::Lit("own".into())),
        ])
    }

    fn product(left: &[f32], right: &[f32]) -> f32 {
        left.iter()
            .zip(right)
            .map(|(left_value, right_value)| left_value * right_value)
            .sum()
    }

    /// The reference `norm_rope` of the `index` brick's pool variant, in its f32 arithmetic.
    fn norm_rope(
        values: &[f32],
        gains: &[f32],
        eps: f32,
        rot_count: usize,
        position: usize,
        base: f32,
    ) -> Vec<f32> {
        let scale = 1.0 / (values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32 + eps).sqrt();
        let scaled: Vec<f32> = values
            .iter()
            .zip(gains)
            .map(|(value, gain)| value * scale * gain)
            .collect();
        let mut out = scaled.clone();
        let halves = rot_count / 2;
        for (slot, entry) in out.iter_mut().enumerate().take(rot_count) {
            let frequency = if slot < halves { slot } else { slot - halves };
            let angle = position as f32 * base.powf(-2.0 * frequency as f32 / rot_count as f32);
            let (cosine, sine) = (angle.cos(), angle.sin());
            let (pair_first, pair_second) = (scaled[frequency], scaled[frequency + halves]);
            *entry = if slot < halves {
                pair_first * cosine - pair_second * sine
            } else {
                pair_first * sine + pair_second * cosine
            };
        }
        out
    }

    /// The rope tables the kernel reads, `[position · (rot_count/2) + frequency]`, the same angles
    /// `norm_rope` computes, in the same f32 arithmetic, so the bits are device-independent.
    fn rope_tables(base: f32, rot_count: usize, raw_count: usize) -> (Vec<f32>, Vec<f32>) {
        let halves = rot_count / 2;
        let mut cosines = vec![0f32; raw_count * halves];
        let mut sines = vec![0f32; raw_count * halves];
        for position in 0..raw_count {
            for frequency in 0..halves {
                let angle = position as f32 * base.powf(-2.0 * frequency as f32 / rot_count as f32);
                cosines[position * halves + frequency] = angle.cos();
                sines[position * halves + frequency] = angle.sin();
            }
        }
        (cosines, sines)
    }

    /// One sequence: the kernel against the brick, ids, scores and determinism.
    fn run_case(
        dev: &Device,
        context: &LaunchCx<'_>,
        cfg: &Cfg,
        first_position: usize,
        row_count: usize,
        seed: u64,
    ) {
        let keep_count = cfg.top_count / cfg.pool;
        let raw_count = first_position + row_count;
        let score_width = raw_count / cfg.pool;
        let scale = 1.0 / (cfg.dim as f32).sqrt();
        let pool_inverse = 1.0 / cfg.pool as f32;
        let input = common::seeded(row_count * cfg.width, seed + 11, 1.0);
        let call_keys = common::seeded(row_count * cfg.dim, seed + 22, 1.0);
        let history_keys = common::seeded(first_position * cfg.dim, seed + 33, 1.0);
        let full_state: Vec<f32> = history_keys
            .iter()
            .chain(call_keys.iter())
            .copied()
            .collect();
        let query_weight = common::seeded(cfg.heads * cfg.dim * cfg.width, seed + 44, 0.3);
        let query_norm = common::seeded(cfg.dim, seed + 55, 1.0);
        let key_norm = common::seeded(cfg.dim, seed + 66, 1.0);

        let inputs = [
            HostVal::F32 {
                shape: vec![row_count, cfg.width],
                data: input.clone(),
            },
            HostVal::F32 {
                shape: vec![row_count, cfg.dim],
                data: call_keys.clone(),
            },
        ];
        let query_shape = [(cfg.heads * cfg.dim) as u64, cfg.width as u64];
        let norm_shape = [cfg.dim as u64];
        let query_bytes: Vec<u8> = query_weight.iter().flat_map(|value| value.to_le_bytes()).collect();
        let query_norm_bytes: Vec<u8> = query_norm.iter().flat_map(|value| value.to_le_bytes()).collect();
        let key_norm_bytes: Vec<u8> = key_norm.iter().flat_map(|value| value.to_le_bytes()).collect();
        let (query_host, query_norm_host, key_norm_host) = (
            HostW {
                shape: &query_shape,
                ggml: GgmlType::F32,
                bytes: &query_bytes,
            },
            HostW {
                shape: &norm_shape,
                ggml: GgmlType::F32,
                bytes: &query_norm_bytes,
            },
            HostW {
                shape: &norm_shape,
                ggml: GgmlType::F32,
                bytes: &key_norm_bytes,
            },
        );
        let mut state = HostState {
            per_seq: vec![history_keys.clone()],
        };
        let seqs = [SeqRows {
            rows: 0..row_count,
            pos0: first_position,
            slot: 0,
            shift: 0,
        }];
        let out = BrickRegistry::require("index")
            .unwrap()
            .eval(
                &attrs(cfg),
                &inputs,
                &[Some(query_host), Some(query_norm_host), Some(key_norm_host)],
                Some(&mut state),
                &seqs,
            )
            .unwrap();
        let want_ids = match &out[0] {
            HostVal::U32 { data, .. } => data.clone(),
            other => panic!("index brick returned {other:?}"),
        };

        let mut want_scores = vec![0f32; row_count * score_width.max(1)];
        let mut want_terms = vec![0f64; row_count * score_width.max(1)];
        for row in 0..row_count {
            let position = first_position + row;
            let visible = (position + 1) / cfg.pool;
            let mut pools = vec![vec![0f32; cfg.dim]; visible];
            for pool_index in 0..visible {
                let mut pooled = vec![0f32; cfg.dim];
                for member in 0..cfg.pool {
                    for element in 0..cfg.dim {
                        pooled[element] += full_state[(pool_index * cfg.pool + member) * cfg.dim + element];
                    }
                }
                for entry in pooled.iter_mut() {
                    *entry *= pool_inverse;
                }
                pools[pool_index] = norm_rope(&pooled, &key_norm, cfg.eps, cfg.rot_count, pool_index * cfg.pool, cfg.theta);
            }
            let row_input = &input[row * cfg.width..(row + 1) * cfg.width];
            let queries: Vec<Vec<f32>> = query_weight
                .chunks(cfg.dim * cfg.width)
                .map(|head_weight| {
                    let projection: Vec<f32> = head_weight
                        .chunks(cfg.width)
                        .map(|weight_row| product(weight_row, row_input))
                        .collect();
                    norm_rope(&projection, &query_norm, cfg.eps, cfg.rot_count, position, cfg.theta)
                })
                .collect();
            for pool_index in 0..visible {
                let mut score = 0f32;
                let mut magnitude = 0f64;
                for head_query in &queries {
                    let head_score = product(head_query, &pools[pool_index]);
                    score += if head_score > 0.0 { head_score } else { 0.0 };
                    for element in 0..cfg.dim {
                        magnitude += f64::from(head_query[element].abs()) * f64::from(pools[pool_index][element].abs());
                    }
                }
                want_scores[row * score_width + pool_index] = score * scale;
                want_terms[row * score_width + pool_index] = magnitude;
            }
        }

        let args = [
            row_count as u32,
            cfg.width as u32,
            cfg.dim as u32,
            cfg.heads as u32,
            cfg.pool as u32,
            cfg.top_count as u32,
            cfg.rot_count as u32,
            first_position as u32,
            score_width as u32,
            cfg.eps.to_bits(),
            scale.to_bits(),
            pool_inverse.to_bits(),
            (cfg.dim as f32).to_bits(),
        ];
        let launcher = LaunchRegistry::all()
            .into_iter()
            .find(|launcher| launcher.id() == "ops.index_pool")
            .expect("ops.index_pool launcher");
        let run = || -> (Vec<f32>, Vec<f32>) {
            let scratch_width = cfg.heads * cfg.dim + cfg.dim + score_width;
            let (cosines, sines) = rope_tables(cfg.theta, cfg.rot_count, raw_count);
            let bufs = [
                to_device(dev, input.clone()),
                to_device(dev, full_state.clone()),
                to_device(dev, query_weight.clone()),
                to_device(dev, query_norm.clone()),
                to_device(dev, key_norm.clone()),
                to_device(dev, cosines),
                to_device(dev, sines),
                to_device(dev, vec![0.0; row_count * scratch_width]),
                to_device(dev, vec![0.0; row_count * (1 + keep_count)]),
                to_device(dev, vec![0.0; row_count * score_width.max(1)]),
            ];
            let (ids_tensor, scores_tensor) = (bufs[8].clone(), bufs[9].clone());
            launcher.launch(context, &args, &bufs).unwrap();
            let ids = konyok_kernel::read_f32(ids_tensor).unwrap();
            let scores = konyok_kernel::read_f32(scores_tensor).unwrap();
            (ids, scores)
        };
        let (first_ids, first_scores) = run();
        let (second_ids, second_scores) = run();

        let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&first_ids),
            bits(&second_ids),
            "pos0 {first_position} T {row_count}: runs differ in ids"
        );
        assert_eq!(
            bits(&first_scores),
            bits(&second_scores),
            "pos0 {first_position} T {row_count}: runs differ in scores"
        );

        for row in 0..row_count {
            let base = row * (1 + keep_count);
            let count = want_ids[base] as usize;
            assert_eq!(
                first_ids[base] as usize,
                count,
                "pos0 {first_position} T {row_count} row {row}: count {} != {count}",
                first_ids[base]
            );
            for slot in 0..count {
                assert_eq!(
                    first_ids[base + 1 + slot] as u32,
                    want_ids[base + 1 + slot],
                    "pos0 {first_position} T {row_count} row {row}: kept id {slot} differs"
                );
            }
        }

        let terms = (cfg.heads * cfg.dim) as f64;
        let (mut worst_err, mut worst_ratio) = (0f64, 0f64);
        for row in 0..row_count {
            let position = first_position + row;
            let visible = (position + 1) / cfg.pool;
            for pool_index in 0..visible {
                let index = row * score_width + pool_index;
                let tolerance = terms
                    * f64::from(2f32).powi(-24)
                    * want_terms[index]
                    * f64::from(scale)
                    + 1e-6;
                let err = (f64::from(first_scores[index]) - f64::from(want_scores[index])).abs();
                worst_err = worst_err.max(err);
                worst_ratio = worst_ratio.max(err / tolerance);
                assert!(
                    err <= tolerance,
                    "pos0 {first_position} T {row_count} row {row} pool {pool_index}: score err {err} > tol {tolerance}"
                );
            }
        }
        eprintln!(
            "pos0 {first_position} T {row_count}: worst score err {worst_err:e}, worst err / tol {worst_ratio:.3e}"
        );
    }

    #[test]
    fn index_pool() {
        common::region::on_cube(check_index_pool);
    }

    fn check_index_pool() {
        let (device, _) = common::dev();
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(cube_device) => cube_device.client(),
            _ => panic!("KONYOK_EXEC_DEVICE must be a CubeCL device (cpu)"),
        };
        let caps = DevCaps::default();
        let context = LaunchCx {
            client: &client,
            device: &device,
            caps: &caps,
        };
        let cfg = Cfg {
            heads: 4,
            dim: 128,
            width: 2048,
            pool: 4,
            top_count: 2048,
            rot_count: 64,
            theta: 10_000_000.0,
            eps: 1e-6,
        };
        run_case(&device, &context, &cfg, 2100, 9, 0);
        run_case(&device, &context, &cfg, 2600, 1, 100);
        run_case(&device, &context, &cfg, 0, 9, 200);
    }
}
