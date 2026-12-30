// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The low-rank hyper-connection mix (`hc_mix`, `kind: lowrank`) against `Brick::eval`.
//! (a) `golden_parity`: launcher `ops.hc_mix_lowrank` on the CubeCL device of the run, with and
//! without the inject weight; (b) `graph_kernel_matches_brick`: the kernel `GraphModel` runs for
//! the node. Weights are drawn from `+-1 / sqrt(columns)`, so every projection stays of order one and
//! the reference's own f32 summation error stays below the tolerance.
//! Run: `KONYOK_EXEC_DEVICE=cpu cargo test --features konyok-backend/cube-cpu -p konyok-exec --test k_hc_mix`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;

use common::{Case, act, check, f, i, n, seeded, w};
use konyok_mdf::resolved::{AttrVal, Val};
use std::sync::{Mutex, PoisonError};

const NORM_EPS: f32 = 1e-6;

/// The `k_*` kernel tests' Exact tolerance (relative to `max(|want|, 1)`).
const EXACT_TOLERANCE: f32 = 1e-6;

/// Held by every test that launches: the launch recorder is process-wide.
static LAUNCHES: Mutex<()> = Mutex::new(());

/// The dims of one mixing site.
#[derive(Debug, Clone, Copy)]
struct Site {
    tokens: usize,
    streams: usize,
    width: usize,
    rank: usize,
    inject: bool,
}

impl Site {
    fn dense(&self) -> usize {
        self.streams * self.width
    }

    /// The node's attrs; `post: false` marks a site without the inject weight.
    fn attrs(&self) -> Vec<(String, AttrVal)> {
        let mut attrs = common::a(&[
            ("kind", w("lowrank")),
            ("rank", i(self.rank as i64)),
            ("norm_eps", f(f64::from(NORM_EPS))),
        ]);
        if !self.inject {
            attrs.push(("post".into(), AttrVal::Val(Val::Bool(false))));
        }
        attrs
    }

    /// The F32 weights in slot order: name, shape, values.
    fn weights(&self) -> Vec<(&'static str, Vec<u64>, Vec<f32>)> {
        let (dense, rank) = (self.dense(), self.rank);
        let matrix = |slot, rows: usize, cols: usize, seed| {
            let values = seeded(rows * cols, seed, 1.0 / (cols as f32).sqrt());
            (slot, vec![rows as u64, cols as u64], values)
        };
        let mut weights = vec![
            ("norm", vec![dense as u64], seeded(dense, 11, 1.0)),
            matrix("down", rank, dense, 12),
            matrix("up", dense, rank, 13),
        ];
        if self.inject {
            weights.push(matrix("inject", self.streams, dense, 14));
        }
        weights
    }
}

konyok_backend::with_cube! {
    use burn::tensor::{Tensor, TensorData};
    use konyok_backend::burn_cubecl::CubeBackend;
    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_backend::devcaps::{self, DevCaps};
    use konyok_backend::Device;
    use konyok_backend::ltrace::{self, Disp, Rec};
    use konyok_core::GgmlType;
    use konyok_ir::BrickRegistry;
    use konyok_ir::ty::{Attrs, HostVal, HostW};
    use konyok_kernel::launch::{LaunchCx, LaunchRegistry, Tuner};

    const LAUNCHER: &str = "ops.hc_mix_lowrank";

    /// One weight as the file holds it.
    struct Stored {
        shape: Vec<u64>,
        ggml: GgmlType,
        bytes: Vec<u8>,
    }

    /// The f16 bits of `2^exponent`.
    fn half_power(exponent: i32) -> [u8; 2] {
        (((exponent + 15) as u16) << 10).to_le_bytes()
    }

    /// The site's weights; with `q8` `down` and `up` as Q8_0 blocks (an f16 scale and 32 codes)
    /// of seeded codes, the scale a power of two near `1 / (127 sqrt(columns))`.
    fn stored(site: &Site, q8: bool) -> Vec<Stored> {
        let encode = |values: &[f32]| values.iter().flat_map(|value| value.to_le_bytes()).collect();
        site.weights()
            .into_iter()
            .map(|(slot, shape, values)| {
                if !q8 || !["down", "up"].contains(&slot) {
                    return Stored { shape, ggml: GgmlType::F32, bytes: encode(&values) };
                }
                let columns = shape[1] as f32;
                let scale = half_power((-(127.0 * columns.sqrt()).log2()).round() as i32);
                let codes = values.iter().map(|value| (value * columns.sqrt() * 127.0) as i8 as u8);
                let codes: Vec<u8> = codes.collect();
                let blocks = codes.chunks_exact(32);
                let bytes = blocks.flat_map(|block| scale.iter().chain(block).copied()).collect();
                Stored { shape, ggml: GgmlType::Q8_0, bytes }
            })
            .collect()
    }

    /// Picks the first candidate.
    struct FirstCandidate;

    impl Tuner for FirstCandidate {
        fn pick(&mut self, _: &str, _: &str, _: &[String]) -> konyok_core::Result<usize> {
            Ok(0)
        }
    }

    fn launch_args(site: &Site, q8: bool) -> Vec<u32> {
        let mut args = vec![
            site.tokens as u32,
            site.streams as u32,
            site.width as u32,
            site.rank as u32,
            NORM_EPS.to_bits(),
            u32::from(site.inject),
            u32::from(q8),
        ];
        let launcher = LaunchRegistry::get(LAUNCHER).expect("launcher registered");
        args.extend(launcher.tune(&args, &mut FirstCandidate).unwrap());
        args
    }

    /// The device of [`common::launcher_device`]; `None` skips the test.
    fn device_caps() -> Option<(Device, DevCaps)> {
        let name = common::launcher_device()?;
        let (device, backend) = konyok_backend::open_with_caps(&name.parse().unwrap()).unwrap();
        let caps = devcaps::of_device(&device, &backend).expect("a CubeCL device");
        Some((device, caps))
    }

    fn upload(values: Vec<f32>, device: &Device) -> CubeTensor {
        let len = values.len();
        Tensor::<1>::from_data(TensorData::new(values, [len]), device)
            .try_into_primitive::<CubeBackend>()
            .unwrap()
    }

    /// The weight's bytes as 32-bit words, two words of padding after them.
    fn upload_words(weight: &Stored, device: &Device) -> CubeTensor {
        let mut bytes = weight.bytes.clone();
        bytes.resize(bytes.len().next_multiple_of(4) + 8, 0);
        let words = bytes.chunks_exact(4).map(|word| f32::from_le_bytes(word.try_into().unwrap()));
        upload(words.collect(), device)
    }

    fn reference(site: &Site, x: &HostVal, weights: &[Stored]) -> HostVal {
        let weights: Vec<Option<HostW<'_>>> = weights
            .iter()
            .map(|weight| Some(HostW { shape: &weight.shape, ggml: weight.ggml, bytes: &weight.bytes }))
            .collect();
        BrickRegistry::get("hc_mix")
            .expect("brick hc_mix")
            .eval(&Attrs(site.attrs()), std::slice::from_ref(x), &weights, None, &[])
            .unwrap()
            .remove(0)
    }

    /// The dispatched functions' names, sorted (a recorded name may be a path that holds it).
    fn sorted(dispatches: Vec<Disp>) -> Vec<String> {
        let function = |path: &str| {
            let part = path.rsplit("::").find(|part| part.starts_with(char::is_lowercase));
            part.unwrap_or(path).to_string()
        };
        let mut names: Vec<_> = dispatches.iter().map(|entry| function(&entry.name)).collect();
        names.sort();
        names
    }

    /// The names of every recorded dispatch, sorted.
    fn kernels(records: Vec<Rec>) -> Vec<String> {
        sorted(records.into_iter().flat_map(|record| record.d).collect())
    }

    /// The launcher's mix rows of `site` equal the brick's; at a small site a second launch gives
    /// the same bits.
    fn parity(site: &Site, q8: bool, device: &Device, caps: &DevCaps) {
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(cube) => cube.client(),
            _ => panic!("KONYOK_EXEC_DEVICE must be a CubeCL device (cpu)"),
        };
        let launch = LaunchCx { client: &client, device, caps };
        let launcher = LaunchRegistry::get(LAUNCHER).expect("launcher registered");
        let x = act(&[site.tokens, site.streams, site.width], 10);
        let weights = stored(site, q8);
        let want = reference(site, &x, &weights);
        let HostVal::F32 { shape, data } = &want else { panic!("not an f32 mix: {want:?}") };
        let HostVal::F32 { data: input, .. } = &x else { panic!("not an f32 input") };
        let args = launch_args(site, q8);
        let described = launcher
            .describe(&args, caps)
            .unwrap_or_else(|| panic!("{site:?} q8 {q8}: describe refuses"));
        let described = sorted(described);
        let run = || {
            let blank = |len: usize| upload(vec![f32::NAN; len], device);
            let mut bufs = vec![upload(input.clone(), device)];
            bufs.extend(weights.iter().map(|weight| upload_words(weight, device)));
            bufs.push(blank(site.tokens * site.dense()));
            bufs.push(blank(site.tokens * site.rank));
            if site.inject {
                bufs.push(blank(site.tokens * site.streams));
            }
            let out = blank(data.len());
            bufs.push(out.clone());
            ltrace::begin();
            let launched = launcher.launch(&launch, &args, &bufs);
            let records = ltrace::end();
            launched.unwrap();
            assert_eq!(kernels(records), described, "{site:?} q8 {q8}: launched is not described");
            konyok_kernel::read_f32(out).unwrap()
        };
        let got = run();
        let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        if site.width < 2048 {
            assert_eq!(bits(&got), bits(&run()), "{site:?} q8 {q8}: two launches differ");
        }
        let got = HostVal::F32 { shape: shape.clone(), data: got };
        common::same(&format!("{site:?} q8 {q8}"), &got, &want, EXACT_TOLERANCE);
    }

    #[test]
    fn golden_parity() {
        let _lock = LAUNCHES.lock().unwrap_or_else(PoisonError::into_inner);
        let Some((device, caps)) = device_caps() else { return };
        for (tokens, streams, width, rank) in [(1, 3, 5, 2), (9, 2, 48, 16), (2, 4, 2048, 256)] {
            for inject in [true, false] {
                let site = Site { tokens, streams, width, rank, inject };
                parity(&site, false, &device, &caps);
            }
        }
        let launcher = LaunchRegistry::get(LAUNCHER).expect("launcher registered");
        let empty = [0, 4, 8, 2, NORM_EPS.to_bits(), 1, 0];
        assert!(launcher.describe(&empty, &caps).is_none(), "zero tokens must refuse");
    }

    /// Q8_0 `down` and `up` where the device has their GEMV (plane operations, a fixed plane
    /// width); elsewhere the launcher refuses.
    #[test]
    fn q8_projections_match_brick() {
        let _lock = LAUNCHES.lock().unwrap_or_else(PoisonError::into_inner);
        let Some((device, caps)) = device_caps() else { return };
        let fixed = caps.plane_ops && caps.plane[0] == caps.plane[1] && caps.plane[0] > 0;
        for (tokens, inject) in [(1, true), (2, false), (9, true)] {
            let site = Site { tokens, streams: 4, width: 2048, rank: 256, inject };
            if fixed {
                parity(&site, true, &device, &caps);
            } else {
                let launcher = LaunchRegistry::get(LAUNCHER).expect("launcher registered");
                let args = launch_args(&site, true);
                assert!(launcher.describe(&args, &caps).is_none(), "{site:?}: no Q8_0 GEMV here");
            }
        }
    }
}

#[test]
#[ignore = "PERF-16c"]
fn graph_kernel_matches_brick() {
    let _lock = LAUNCHES.lock().unwrap_or_else(PoisonError::into_inner);
    for tokens in [1, 9] {
        for inject in [true, false] {
            let site = Site {
                tokens,
                streams: 4,
                width: 64,
                rank: 16,
                inject,
            };
            let mut node = n("hc_mix", site.attrs(), &[1]);
            node.w = site.weights();
            let x = act(&[site.tokens, site.streams, site.width], 10);
            check(&Case::new(vec![x], vec![node]), EXACT_TOLERANCE);
        }
    }
}
