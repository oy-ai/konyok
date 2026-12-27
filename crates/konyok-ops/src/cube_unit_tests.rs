// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The kernels with logical threads give the same bits whether a cube runs one unit or 32, on the
//! CubeCL CPU runtime. Run:
//! `cargo test -p konyok-ops --lib --features konyok-backend/cube-cpu -- unit_tests`.

use super::*;
use burn::tensor::TensorData;
use std::cell::Cell;

thread_local! {
    /// The limit [`max_units`] reports on this thread instead of the device's.
    pub(super) static LIMIT: Cell<Option<usize>> = const { Cell::new(None) };
}

type Ops = CubeBackend;

fn upload(count: usize, seed: usize, device: &Device) -> CubeTensor {
    let value = |index: usize| (((index + 13 * seed) * 7919 % 1013) as f32) / 300.0 - 1.7;
    let values: Vec<f32> = (0..count).map(value).collect();
    Tensor::<1>::from_data(TensorData::new(values, [count]), device)
        .try_into_primitive::<CubeBackend>()
        .unwrap()
}

/// The bits of every kernel's outputs at `rows` rows of `width`.
fn outputs(device: &Device, rows: usize, width: usize) -> Vec<(String, Vec<u32>)> {
    let block = crate::tensor::PROLOGUE_BLOCK;
    let count = rows * width;
    let wide = |seed| upload(count, seed, device);
    let row = |seed| upload(width, seed, device);
    let mut found = Vec::new();
    let mut keep = |name: &str, tensors: &[&CubeTensor]| {
        for (index, tensor) in tensors.iter().enumerate() {
            let values = konyok_kernel::read_f32((*tensor).clone()).unwrap();
            let bits = values.into_iter().map(f32::to_bits).collect();
            found.push((format!("{name} output {index}"), bits));
        }
    };
    let (rows_in, eps) = (count / 128, 1e-6);
    let norm = Ops::rms_norm_fused(wide(1), row(2), rows, width, eps);
    keep("rms_norm", &[&norm]);
    let head = upload(128, 3, device);
    let gated = Ops::rms_norm_gated_fused(wide(1), head.clone(), wide(4), rows_in, 128, eps);
    keep("rms_norm_gated", &[&gated]);
    let (query, key, value) = Ops::gdn_qkv_fused(wide(1), rows, [4, width / 128 - 8, 128], eps);
    keep("gdn_qkv", &[&query, &key, &value]);
    keep("fwht", &[&Ops::fwht_fused(wide(1), count / block, block)]);
    for inverse in [false, true] {
        let shape = [width / 4, 1, 4];
        let out = Ops::hadamard_fused(wide(1), row(5), true, rows, width, block, shape, inverse);
        keep(&format!("hadamard inverse {inverse}"), &[&out]);
    }
    for flag in [false, true] {
        let ins = (wide(1), wide(4), row(5), row(2));
        let out = Ops::ngpt_residual_fused(ins.0, ins.1, ins.2, ins.3, rows, width, eps, flag);
        keep(&format!("ngpt_residual {flag}"), &[&out]);
        let (gate, up) = (wide(1), wide(4));
        let flags = [flag, !flag];
        let out = Ops::glu_norm_fused(gate, row(5), up, row(6), row(2), rows, width, eps, flags);
        keep(&format!("glu_norm {flag}"), &[&out]);
        let flags = [flag, true, false, false];
        let ins = (wide(1), wide(4), row(2), row(5));
        let (sum, normed, out) =
            Ops::norm_hadamard_fused(ins.0, ins.1, ins.2, ins.3, flags, rows, width, block, eps);
        keep(&format!("norm_hadamard {flag}"), &[&normed, &out]);
        if flag {
            keep("norm_hadamard sum", &[&sum]);
        }
    }
    let shape = [rows, width, block];
    let flags = [true, false];
    let (mid, out) =
        Ops::swiglu_hadamard_fused(wide(1), wide(4), row(5), flags, shape[0], shape[1], shape[2]);
    keep("swiglu_hadamard", &[&mid, &out]);
    let gate = [256, 512, 256];
    let interleaved = upload(2 * count, 6, device);
    let (mid, out) =
        Ops::gate_hadamard_fused(wide(1), interleaved, row(5), flags, rows, width, block, gate);
    keep("gate_hadamard", &[&mid, &out]);
    let grouping = [width / 512, 4];
    let ins = (wide(1), head, wide(4), row(5));
    let (mid, out) = Ops::norm_gated_hadamard_fused(
        ins.0, ins.1, ins.2, ins.3, flags, rows, width, 128, block, grouping, eps,
    );
    keep("norm_gated_hadamard", &[&mid, &out]);
    found
}

#[test]
fn one_unit_gives_the_bits_of_many() {
    if konyok_backend::BackendRegistry::require("cpu").is_err() {
        return;
    }
    let device = konyok_backend::open(&"cpu".parse().unwrap()).unwrap();
    let one = outputs(&device, 2, 2048);
    LIMIT.set(Some(32));
    let many = outputs(&device, 2, 2048);
    LIMIT.set(None);
    assert_eq!(one.len(), many.len());
    for ((name, one), (_, many)) in one.iter().zip(&many) {
        assert!(one == many, "{name}: the bits depend on the units of a cube");
    }
}
