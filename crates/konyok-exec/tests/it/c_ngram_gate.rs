// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Cube rule `c_ngram_gate_cube` (brick `ngram_gate`, kind `conv`) against `Brick::eval` on
//! cube-cpu, at the shapes of Qwen4-35B-A3B's per-layer embedding gate (4 streams of 2048, conv of
//! 4 taps dilated by 3): one graph node run through a Cube plan that holds only this rule, two
//! sequences with different conv histories (one of them fresh, so the executor's zero history is
//! covered too), 1 and 9 rows per sequence. Outputs and the new histories agree with the
//! reference within a first-order rounding bound ([`bound`]), and two runs are bit-identical.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

konyok_backend::with_cube! {
    use crate::common;
    use burn::tensor::{Int, Tensor, TensorData};
    use common::Case;
    use konyok_backend::DeviceKind;
    use konyok_backend::burn_cubecl::CubeBackend;
    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_backend::devcaps::DevCaps;
    use konyok_exec::cube::{self, CubeLoader, CubeRun, Form, Val};
    use konyok_graph::SequenceCache;
    use konyok_ir::kernel::{Backend, Numerics};
    use konyok_ir::ty::{HostVal, SeqRows};
    use konyok_ir::{CallClass, SelectCx, SeqBucket, TBucket};
    use konyok_mdf::resolved::StateTy;
    use std::collections::BTreeSet;
    use std::sync::Arc;

    const STREAMS: usize = 4;
    const WIDTH: usize = 2048;
    const CHANNELS: usize = STREAMS * WIDTH;
    const TAPS: usize = 4;
    const DILATION: usize = 3;
    const DEPTH: usize = (TAPS - 1) * DILATION;
    const EPS: f32 = 1e-6;
    /// The unit roundoff of f32.
    const UNIT: f64 = 1.0 / (1u64 << 24) as f64;
    /// The safety factor of [`bound`].
    const FACTOR: f64 = 4.0;

    /// The inputs and weights of one case, host side.
    struct Data {
        x: Vec<f32>,
        embed: Vec<f32>,
        norm_key: Vec<f32>,
        norm_query: Vec<f32>,
        norm_conv: Vec<f32>,
        conv: Vec<f32>,
    }

    fn near_one(seed: u64) -> Vec<f32> {
        common::seeded(CHANNELS, seed, 0.25).into_iter().map(|v| 1.0 + v).collect()
    }

    fn data(total: usize) -> Data {
        Data {
            x: common::seeded(total * CHANNELS, 11, 1.0),
            embed: common::seeded(total * (CHANNELS + WIDTH), 12, 1.0),
            norm_key: near_one(21),
            norm_query: near_one(22),
            norm_conv: near_one(23),
            conv: common::seeded(CHANNELS * TAPS, 24, 0.5),
        }
    }

    /// One `ngram_gate` node over `rows[k]` rows of sequence `k` (slot `k`).
    fn case(rows: &[usize]) -> (Case, Data) {
        let total: usize = rows.iter().sum();
        let d = data(total);
        let mut node = common::n(
            "ngram_gate",
            common::a(&[
                ("kind", common::w("conv")),
                ("taps", common::i(TAPS as i64)),
                ("dil", common::i(DILATION as i64)),
                ("eps", common::f(f64::from(EPS))),
            ]),
            &[1, 2],
        );
        let ch = CHANNELS as u64;
        node.w = vec![
            ("nk", vec![ch], d.norm_key.clone()),
            ("nq", vec![ch], d.norm_query.clone()),
            ("nc", vec![ch], d.norm_conv.clone()),
            ("conv", vec![ch, TAPS as u64], d.conv.clone()),
        ];
        node.state = Some(0);
        let ins = vec![
            HostVal::F32 {
                shape: vec![total, STREAMS, WIDTH],
                data: d.x.clone(),
            },
            HostVal::F32 {
                shape: vec![total, CHANNELS + WIDTH],
                data: d.embed.clone(),
            },
        ];
        let mut c = Case::new(ins, vec![node]);
        c.states = vec![StateTy::Recurrent {
            window: (DEPTH * CHANNELS) as u64,
            cells: 0,
        }];
        let mut start = 0;
        c.seqs = rows
            .iter()
            .enumerate()
            .map(|(slot, &count)| {
                let seq = SeqRows {
                    rows: start..start + count,
                    pos0: 0,
                    slot,
                    shift: 0,
                };
                start += count;
                seq
            })
            .collect();
        (c, d)
    }

    /// `Brick::eval`: the output and every slot's new history.
    fn host(c: &Case, start: &[Option<Vec<f32>>]) -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut b = common::build(c);
        for (slot, history) in start.iter().enumerate() {
            if let Some(history) = history {
                b.hstates[0].per_seq[slot].copy_from_slice(history);
            }
        }
        let outs = common::host_eval(&mut b, c, 0);
        let HostVal::F32 { data, .. } = &outs[0] else {
            panic!("ngram_gate: not an f32 output");
        };
        (data.clone(), b.hstates[0].per_seq.clone())
    }

    fn upload(data: &[f32], shape: &[usize], device: &burn::tensor::Device) -> CubeTensor {
        let t: CubeTensor = match shape {
            [rows, cols] => Tensor::<2>::from_data(TensorData::new(data.to_vec(), [*rows, *cols]), device)
                .try_into_primitive::<CubeBackend>()
                .unwrap(),
            [rows, streams, width] => Tensor::<3>::from_data(
                TensorData::new(data.to_vec(), [*rows, *streams, *width]),
                device,
            )
            .try_into_primitive::<CubeBackend>()
            .unwrap(),
            _ => panic!("upload: shape {shape:?}"),
        };
        konyok_backend::burn_cubecl::kernel::into_contiguous(t)
    }

    /// The Cube plan of the case's graph with only `c_ngram_gate_cube`, on device `on`: the output
    /// and every slot's new history (a fresh slot's history: `start` is `None`, never `set`).
    fn device(
        c: &Case,
        d: &Data,
        start: &[Option<Vec<f32>>],
        on: &str,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let open = || konyok_backend::open_with_caps(&on.parse().unwrap()).unwrap();
        let b = common::build_on(c, open());
        let (g, eager, mut caches) = (b.g, b.ld, b.caches);
        let (dev, bc) = open();
        let client = match dev.as_dispatch() {
            burn::backend::DispatchDevice::Cube(cube) => cube.client(),
            _ => panic!("{on} is not a CubeCL device"),
        };
        let caps = konyok_backend::devcaps::dev_caps(&client, &bc);
        for (slot, history) in start.iter().enumerate() {
            if let Some(history) = history {
                let conv = Tensor::<2>::from_data(
                    TensorData::new(history.clone(), [1, history.len()]),
                    &dev,
                );
                caches[slot]
                    .state(0)
                    .unwrap()
                    .set(conv, Tensor::<3>::zeros([1, 1, 1], &dev))
                    .unwrap();
            }
        }
        let source: Arc<dyn konyok_loader::source::WeightSource> = eager.source.clone();
        let resolved = eager.r.clone();
        let transforms = konyok_loader::transform::plan_all(source.as_ref()).unwrap();
        let mut loader = CubeLoader::new(
            &dev,
            caps.clone(),
            source,
            resolved,
            transforms,
            common::region::tuner("none"),
            Some(eager),
        )
        .unwrap();
        let rule = common::region::rule("ngram_gate_cube");
        let total = c.seqs.iter().map(|s| s.rows.end).max().unwrap();
        let class = CallClass {
            t: match total {
                1 => TBucket::One,
                2..=8 => TBucket::Few,
                _ => TBucket::Many,
            },
            seqs: if c.seqs.len() > 1 {
                SeqBucket::Many
            } else {
                SeqBucket::One
            },
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        };
        let plan = cube::plan(
            &g,
            class,
            Numerics::Exact,
            &[rule],
            &BTreeSet::new(),
            &caps,
            &mut loader,
            total,
            256,
        )
        .unwrap();
        assert_eq!(plan.steps.len(), 1, "one step");
        assert_eq!(plan.steps[0].kernel.id(), "c_ngram_gate_cube");
        let launch = konyok_kernel::launch::LaunchCx {
            client: &loader.client,
            device: &dev,
            caps: &caps,
        };
        let arena = cube::Arena::new(&launch, &plan.arena.bytes).unwrap();
        let ids: CubeTensor = Tensor::<1, Int>::from_data(
            TensorData::new(vec![0i32; total], [total]),
            &dev,
        )
        .try_into_primitive::<CubeBackend>()
        .unwrap();
        let mut vals: Vec<Option<Val>> = vec![None; g.vals.len()];
        let val = |t| Some(Val { t, form: Form::F32 });
        vals[0] = val(ids);
        vals[1] = val(upload(&d.x, &[total, STREAMS, WIDTH], &dev));
        vals[2] = val(upload(&d.embed, &[total, CHANNELS + WIDTH], &dev));
        {
            let loaded = &loader;
            let mut refs: Vec<&mut dyn SequenceCache> = caches
                .iter_mut()
                .map(|cache| cache as &mut dyn SequenceCache)
                .collect();
            cube::run(
                &plan,
                &mut CubeRun {
                    g: &g,
                    seqs: &c.seqs,
                    caches: &mut refs,
                    tap: None,
                    vals: &mut vals,
                    arena: &arena,
                    ld: loaded,
                },
            )
            .unwrap();
        }
        let out = g.nodes[0].outs[0] as usize;
        let t = &vals[out].as_ref().expect("the output was not written").t;
        let bytes = t.client.read_one(t.handle.clone()).unwrap();
        let y = bytemuck::cast_slice::<u8, f32>(&bytes)[..total * CHANNELS].to_vec();
        let histories = caches
            .iter_mut()
            .map(|cache| match cache.state(0).unwrap().get().unwrap() {
                Some((conv, _)) => conv.into_data().try_to_vec::<f32>().unwrap(),
                None => vec![0.0; DEPTH * CHANNELS],
            })
            .collect();
        (y, histories)
    }

    /// Per row and stream: the reference's gate in f64, with what the bound needs.
    struct Gate {
        /// `|value · g|` per column.
        gated: Vec<f64>,
        /// `normed` per column.
        normed: Vec<f64>,
        /// The relative error budget of `g`.
        gate_error: f64,
    }

    fn inv_rms(v: &[f64]) -> f64 {
        1.0 / (v.iter().map(|a| a * a).sum::<f64>() / v.len() as f64 + f64::from(EPS)).sqrt()
    }

    /// The gate of row `row`, stream `stream` (`ngram_gate_conv.rs`'s `q_ple_gate` part in f64).
    /// Every reduction is a sum of `WIDTH` terms, so a scalar made of it (the three RMS scales,
    /// the dot `d`) carries a relative error up to about `WIDTH · u` (`u` = 2^-24, either
    /// summation order). `g = sigmoid(sign(d)·sqrt(max(|d|, 1e-6)))` turns an error `δ` of `d`
    /// into at most `0.25 · (sqrt(|d| + δ) − sqrt(max(|d| − δ, 0)))`, a sign flip included.
    fn gate(d: &Data, row: usize, stream: usize) -> Gate {
        let lane = stream * WIDTH;
        let at = |v: &[f32], base: usize| -> Vec<f64> {
            v[base..base + WIDTH].iter().map(|&a| f64::from(a)).collect()
        };
        let key = at(&d.embed, row * (CHANNELS + WIDTH) + lane);
        let value = at(&d.embed, row * (CHANNELS + WIDTH) + CHANNELS);
        let x = at(&d.x, row * CHANNELS + lane);
        let (key_scale, stream_scale) = (inv_rms(&key), inv_rms(&x));
        let terms: Vec<f64> = (0..WIDTH)
            .map(|col| {
                key[col] * key_scale * f64::from(d.norm_key[lane + col]) * x[col] * stream_scale
                    * f64::from(d.norm_query[lane + col])
            })
            .collect();
        let root = (WIDTH as f64).sqrt();
        let dot = terms.iter().sum::<f64>() / root;
        let delta = 3.0 * WIDTH as f64 * UNIT * terms.iter().map(|a| a.abs()).sum::<f64>() / root;
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
        let magnitude = dot.abs().max(1e-6);
        let g = sigmoid(dot.signum() * magnitude.sqrt());
        let swing = 0.25 * ((dot.abs() + delta).sqrt() - (dot.abs() - delta).max(0.0).sqrt());
        let gated: Vec<f64> = value.iter().map(|v| v * g).collect();
        let scale = inv_rms(&gated);
        Gate {
            normed: (0..WIDTH)
                .map(|col| gated[col] * scale * f64::from(d.norm_conv[lane + col]))
                .collect(),
            gated: gated.iter().map(|v| v.abs()).collect(),
            gate_error: swing / g + WIDTH as f64 * UNIT,
        }
    }

    /// The first-order rounding bound of every output and of every new history value of
    /// sequence `rows[k]` (rows in order), `FACTOR` times: per channel, the gated value's error
    /// (`|gated| · gate error`), the normalised rows' (`|normed| · WIDTH · u`: `normed` does not
    /// depend on `g` but through its own RMS), the tap sum's (`Σ |w · normed|` errors plus `TAPS`
    /// roundings), SiLU's slope (at most 1.1) and the final two additions.
    fn bound(c: &Case, d: &Data, start: &[Option<Vec<f32>>]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let total = c.seqs.iter().map(|s| s.rows.end).max().unwrap();
        let gates: Vec<Gate> = (0..total * STREAMS)
            .map(|at| gate(d, at / STREAMS, at % STREAMS))
            .collect();
        let norm_error = |row: usize, channel: usize| {
            let g = &gates[row * STREAMS + channel / WIDTH];
            g.normed[channel % WIDTH].abs() * (WIDTH as f64 + 4.0) * UNIT
        };
        let mut out = vec![0.0; total * CHANNELS];
        let mut histories = Vec::new();
        for seq in &c.seqs {
            let old = start[seq.slot].clone().unwrap_or_else(|| vec![0.0; DEPTH * CHANNELS]);
            let rows = seq.rows.len();
            let mut history = vec![0.0; DEPTH * CHANNELS];
            for channel in 0..CHANNELS {
                for row in 0..rows {
                    let global = seq.rows.start + row;
                    let g = &gates[global * STREAMS + channel / WIDTH];
                    let (mut tap_terms, mut tap_error) = (0.0, 0.0);
                    for tap in 0..TAPS {
                        let back = (TAPS - 1 - tap) * DILATION;
                        let weight = f64::from(d.conv[channel * TAPS + tap]).abs();
                        let (value, error) = if row >= back {
                            let source = seq.rows.start + row - back;
                            let s = &gates[source * STREAMS + channel / WIDTH];
                            (s.normed[channel % WIDTH].abs(), norm_error(source, channel))
                        } else {
                            (f64::from(old[(DEPTH + row - back) * CHANNELS + channel]).abs(), 0.0)
                        };
                        tap_terms += weight * value;
                        tap_error += weight * error;
                    }
                    let gated = g.gated[channel % WIDTH];
                    let x = f64::from(d.x[global * CHANNELS + channel]).abs();
                    let budget = gated * g.gate_error
                        + 1.1 * (tap_error + TAPS as f64 * UNIT * tap_terms)
                        + 2.0 * UNIT * (x + gated + tap_terms);
                    out[global * CHANNELS + channel] = FACTOR * budget;
                }
                for slot in 0..DEPTH {
                    let source = rows + slot;
                    history[slot * CHANNELS + channel] = if source < DEPTH {
                        0.0
                    } else {
                        FACTOR * norm_error(seq.rows.start + source - DEPTH, channel)
                    };
                }
            }
            histories.push(history);
        }
        (out, histories)
    }

    /// Every entry of `got` within `tol` of `want`; the largest error-to-bound ratio.
    fn within(what: &str, got: &[f32], want: &[f32], tol: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len(), "{what}: lengths");
        let mut worst = 0.0f64;
        for (at, ((g, w), t)) in got.iter().zip(want).zip(tol).enumerate() {
            let error = (f64::from(*g) - f64::from(*w)).abs();
            assert!(
                error <= *t,
                "{what}: [{at}] {g} vs reference {w}: error {error:e} over the bound {t:e}"
            );
            if *t > 0.0 {
                worst = worst.max(error / t);
            }
        }
        worst
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|a| a.to_bits()).collect()
    }

    /// `rows` per sequence; `start[k]`: the history of slot `k` (`None`: fresh).
    fn check(rows: &[usize], start: &[Option<Vec<f32>>]) {
        common::link();
        let Some(on) = common::cube_device() else {
            return;
        };
        let (c, d) = case(rows);
        let (want, want_hist) = host(&c, start);
        let (got, got_hist) = device(&c, &d, start, &on);
        let (tol, tol_hist) = bound(&c, &d, start);
        let worst = within("y", &got, &want, &tol);
        println!("rows {rows:?}: y within {worst:.3} of the bound");
        for (slot, ((g, w), t)) in got_hist.iter().zip(&want_hist).zip(&tol_hist).enumerate() {
            let worst = within(&format!("history of slot {slot}"), g, w, t);
            println!("rows {rows:?}: history {slot} within {worst:.3} of the bound");
        }
        let (again, again_hist) = device(&c, &d, start, &on);
        assert_eq!(bits(&got), bits(&again), "two runs differ in y");
        for (g, a) in got_hist.iter().zip(&again_hist) {
            assert_eq!(bits(g), bits(a), "two runs differ in a history");
        }
    }

    fn history(seed: u64) -> Option<Vec<f32>> {
        Some(common::seeded(DEPTH * CHANNELS, seed, 1.0))
    }

    #[test]
    fn cube_ngram_gate_one_row_two_histories() {
        check(&[1, 1], &[history(31), history(32)]);
    }

    #[test]
    fn cube_ngram_gate_nine_rows_history_and_fresh() {
        check(&[9, 9], &[history(33), None]);
    }

    #[test]
    fn cube_ngram_gate_uneven_rows_two_histories() {
        check(&[9, 1], &[history(34), history(35)]);
    }

    /// The rule takes the node on every CubeCL device but Metal.
    #[test]
    fn cube_ngram_gate_guard_off_metal() {
        common::link();
        let (c, _) = case(&[1]);
        let b = common::build(&c);
        let rule = common::region::rule("ngram_gate_cube");
        let m = common::single_match(&b.g, 0);
        let take = |caps: DevCaps| {
            let select = SelectCx {
                g: &b.g,
                class: CallClass {
                    t: TBucket::One,
                    seqs: SeqBucket::One,
                    tapped: false,
                    adapters: false,
                    chain: false,
                    replay: false,
                },
                numerics: Numerics::Exact,
                backend: Backend::Cube,
                caps: Some(&caps),
            };
            rule.guard(&m, &select)
        };
        let of = |kind: DeviceKind, msl: bool| DevCaps {
            kind,
            msl,
            ..DevCaps::default()
        };
        assert!(take(of(DeviceKind::Cpu, false)), "cube-cpu");
        assert!(take(of(DeviceKind::Cuda, false)), "CUDA");
        assert!(take(of(DeviceKind::Vulkan, false)), "Vulkan");
        assert!(!take(of(DeviceKind::Metal, false)), "Metal");
        assert!(!take(of(DeviceKind::Vulkan, true)), "wgpu on Metal (hand MSL)");
        assert_eq!(rule.decl().numerics, Numerics::Exact);
        assert_eq!(rule.decl().backend, Backend::Cube);
    }
}
