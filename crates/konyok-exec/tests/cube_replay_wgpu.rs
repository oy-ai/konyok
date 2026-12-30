// SPDX-License-Identifier: Apache-2.0

//! The decode step recorded once per shape class and replayed on a wgpu device through
//! the software graph of the vendored `cubecl-wgpu` (wgpu-Metal here; Vulkan runs the same code).
//!
//! * `tiny_models_replay_bit_for_bit`: the graph model's decode on the tiny qwen3 and qwen35moe
//!   checkpoints, a prompt then 16 one-token steps, with replay on against the same steps eager:
//!   logits bit for bit, and steps were replayed;
//! * `window_records_and_replays`: the [`Replayer`] over a [`WgpuCapture`] on one copy launch:
//!   eager warm-up, one recording, replays that pick up the bytes written between them;
//! * `host_value_ends_the_window`: a launch inside the window that takes a per-step host value
//!   ends it unrecorded; the replayer turns off and the next step runs eagerly;
//! * `cube_replay_knob`: `KONYOK_CUBE_REPLAY=on` turns replay on for the wgpu device.
//!
//! The device is `metal:0` (whatever `KONYOK_EXEC_DEVICE` says). The replay switches and the
//! replay counter are process-wide, so the tests take one lock.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use burn::tensor::{Tensor, TensorData};
use common::*;
use konyok_backend::BackendCaps;
use konyok_backend::burn_cubecl::CubeBackend;
use konyok_exec::cube::WgpuCapture;
use konyok_exec::cube::replay::{Key, Replayer, Stepped};
use konyok_graph::{CausalLm, LoadOptions, LoadRequest, Model, ModelArch};
use konyok_loader::source::WeightSource;
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const VOCAB: usize = 277;
const STEPS: u32 = 16;
const WORDS: usize = 64;

/// GDN dims the fused decode takes (state written in place, so qwen35moe steps record).
const QWEN35MOE_D32: &[(&str, u64)] = &[
    ("qwen35moe.ssm.state_size", 32),
    ("qwen35moe.ssm.inner_size", 128),
];

static SERIAL: Mutex<()> = Mutex::new(());

/// The test lock, with the device step on every device.
fn setup() -> MutexGuard<'static, ()> {
    let guard = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    konyok_ops::step::force_all_devices(true);
    guard
}

/// The wgpu Metal device.
fn metal() -> (burn::tensor::Device, BackendCaps) {
    link();
    konyok_backend::open_with_caps(&"metal:0".parse().unwrap()).unwrap()
}

/// The graph model of a checkpoint on [`metal`].
fn load_metal(arch: &'static str, path: &Path, opts: &LoadOptions) -> Box<dyn Model> {
    let (device, caps) = metal();
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(path).unwrap());
    let request = LoadRequest {
        path,
        source: source.clone(),
        resolved: konyok_graph::resolve_builtin_mdf(arch, source.as_ref()).unwrap(),
        transforms: konyok_loader::transform::plan_all(source.as_ref()).unwrap(),
        device,
        caps,
        options: opts,
    };
    konyok_exec::arch::GraphArch { id: arch }
        .load(request)
        .unwrap()
}

fn decode(lm: &dyn CausalLm, replay: bool) -> Vec<Vec<f32>> {
    konyok_exec::replay::set_on(Some(replay));
    hg::set_mode(Some(replay));
    let mut cache = new_cache(lm);
    let mut out = forward(lm, &[(&prompt(9, VOCAB), false)], &mut [&mut cache]);
    for step in 0..STEPS {
        let token = (step * 7 + 3) % VOCAB as u32;
        out.extend(forward(lm, &[(&[token], false)], &mut [&mut cache]));
    }
    hg::set_mode(None);
    konyok_exec::replay::set_on(None);
    out
}

/// The tiny `arch` checkpoint (`q8`: Q8_0 weights; `over`: dims replaced) decoded with replay on
/// and off: bit-equal logits at every step, and at least one replayed step.
fn replay_is_eager(arch: &'static str, q8: bool, over: &[(&str, u64)]) {
    konyok_exec::replay::allow_any_arch(true);
    let opts = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    let path = if over.is_empty() {
        tiny(arch, q8)
    } else {
        tiny_with(arch, q8, "-perf121", over)
    };
    let model = load_metal(arch, &path, &opts);
    let lm = model.as_causal_lm().unwrap();
    let before = hg::replays();
    let replayed = decode(lm, true);
    let replays = hg::replays() - before;
    let eager = decode(lm, false);
    konyok_exec::replay::allow_any_arch(false);
    assert_eq!(replayed.len(), eager.len());
    let first = replayed.iter().zip(&eager).position(|(got, want)| {
        got.len() != want.len()
            || got
                .iter()
                .zip(want)
                .any(|(a, b)| a.to_bits() != b.to_bits())
    });
    eprintln!("{arch}: {replays} replayed steps of {STEPS}; first differing step {first:?}");
    assert!(
        first.is_none(),
        "{arch}: replayed logits differ from eager at step {first:?}"
    );
    assert!(replays > 0, "{arch}: no step was replayed on metal:0");
}

#[test]
fn tiny_models_replay_bit_for_bit() {
    let _serial = setup();
    let (device, _) = metal();
    assert!(hg::is_wgpu(&device), "metal:0 is not a wgpu device");
    replay_is_eager("qwen3", false, &[]);
    replay_is_eager("qwen35moe", true, QWEN35MOE_D32);
}

fn ramp(start: f32) -> Vec<f32> {
    (0..WORDS).map(|word| start + word as f32 * 0.25).collect()
}

fn upload(device: &burn::tensor::Device, values: &[f32]) -> Tensor<1> {
    Tensor::from_data(TensorData::new(values.to_vec(), [values.len()]), device)
}

fn read(tensor: &Tensor<1>) -> Vec<f32> {
    let cube = tensor.clone().try_into_primitive::<CubeBackend>().unwrap();
    let bytes = cube.client.read_one(cube.handle.clone()).unwrap();
    bytemuck::cast_slice::<u8, f32>(&bytes)[..WORDS].to_vec()
}

fn key_of(input: &Tensor<1>, output: &Tensor<1>) -> Key {
    vec![
        hg::buffer_key(input).unwrap(),
        hg::buffer_key(output).unwrap(),
    ]
}

#[test]
fn window_records_and_replays() {
    let _serial = setup();
    let (device, _) = metal();
    let input = upload(&device, &ramp(1.0));
    let output = upload(&device, &ramp(0.0));
    let key = key_of(&input, &output);
    let mut capture = WgpuCapture::new(device.clone()).unwrap();
    let mut replayer = Replayer::new(1, 1);
    let mut run = || -> konyok_core::Result<()> {
        assert!(hg::copy_into(&input, &output));
        Ok(())
    };
    for _ in 0..2 {
        let step = replayer.step(&key, &mut capture, &mut run).unwrap();
        assert_eq!(step, Stepped::Eager);
    }
    assert_eq!(read(&output), ramp(1.0));
    assert!(hg::write_f32(&input, &ramp(2.0)));
    let step = replayer.step(&key, &mut capture, &mut run).unwrap();
    assert_eq!(step, Stepped::Recorded);
    assert_eq!(read(&output), ramp(2.0));
    for start in [3.0, 4.0] {
        assert!(hg::write_f32(&input, &ramp(start)));
        assert!(hg::write_f32(&output, &ramp(0.0)));
        let step = replayer.step(&key, &mut capture, &mut run).unwrap();
        assert_eq!(step, Stepped::Replayed);
        assert_eq!(read(&output), ramp(start));
    }
    assert_eq!(replayer.replays(), 3);
    assert!(!replayer.is_off());
}

#[test]
fn host_value_ends_the_window() {
    let _serial = setup();
    let (device, _) = metal();
    let input = upload(&device, &ramp(1.0));
    let output = upload(&device, &ramp(0.0));
    let key = key_of(&input, &output);
    let mut capture = WgpuCapture::new(device.clone()).unwrap();
    let mut replayer = Replayer::new(0, 1);
    let mut host = || -> konyok_core::Result<()> {
        assert!(hg::copy_into(&input, &output));
        hg::set_persistent(true);
        hg::note_baked("a per-step host value");
        hg::set_persistent(false);
        Ok(())
    };
    assert_eq!(
        replayer.step(&key, &mut capture, &mut host).unwrap(),
        Stepped::Eager
    );
    let refused = replayer.step(&key, &mut capture, &mut host);
    assert!(refused.is_err(), "the window sealed: {:?}", refused.ok());
    assert!(replayer.is_off());
    assert_eq!(replayer.replays(), 0);
    assert!(hg::write_f32(&input, &ramp(5.0)));
    let mut copy = || -> konyok_core::Result<()> {
        assert!(hg::copy_into(&input, &output));
        Ok(())
    };
    assert_eq!(
        replayer.step(&key, &mut capture, &mut copy).unwrap(),
        Stepped::Eager
    );
    assert_eq!(read(&output), ramp(5.0));
}

#[test]
fn cube_replay_knob() {
    let _serial = setup();
    let (device, _) = metal();
    let knob = konyok_config::section::<konyok_config::fixed::Exec>()
        .cube_replay
        .clone();
    konyok_exec::replay::set_on(None);
    assert_eq!(
        konyok_exec::replay::on(&device),
        knob == "on",
        "knob {knob}"
    );
    assert!(WgpuCapture::new(device).is_ok());
}

/// Median wall time of the one-token steps after the first `skip` (`replay`: recorded and
/// replayed; else eager), in microseconds, on the tiny qwen3 checkpoint.
fn median_step_micros(lm: &dyn CausalLm, replay: bool, skip: usize) -> u128 {
    konyok_exec::replay::set_on(Some(replay));
    hg::set_mode(Some(replay));
    let mut cache = new_cache(lm);
    forward(lm, &[(&prompt(9, VOCAB), false)], &mut [&mut cache]);
    let mut micros = Vec::new();
    for step in 0..64u32 {
        let token = (step * 7 + 3) % VOCAB as u32;
        let started = std::time::Instant::now();
        forward(lm, &[(&[token], false)], &mut [&mut cache]);
        micros.push(started.elapsed().as_micros());
    }
    hg::set_mode(None);
    konyok_exec::replay::set_on(None);
    let mut kept = micros.split_off(skip);
    kept.sort_unstable();
    kept[kept.len() / 2]
}

/// The per-step decode time with and without replay (five runs, each the median of 56 steps):
/// the host cost a replay saves, since a tiny model's step is launch-bound.
#[test]
#[ignore = "timing: run alone on an idle GPU (needs the whole GPU)"]
fn decode_step_times() {
    let _serial = setup();
    konyok_exec::replay::allow_any_arch(true);
    let model = load_metal(
        "qwen3",
        &tiny("qwen3", false),
        &tiny_opts(NumericsProfile::F32),
    );
    let lm = model.as_causal_lm().unwrap();
    for run in 0..5 {
        let eager = median_step_micros(lm, false, 8);
        let replay = median_step_micros(lm, true, 8);
        eprintln!("run {run}: eager {eager} us/step, replay {replay} us/step");
    }
    konyok_exec::replay::allow_any_arch(false);
}
