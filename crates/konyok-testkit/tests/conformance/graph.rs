// SPDX-License-Identifier: Apache-2.0

//! Layer schedules, Linear, cache layouts (owner: task graph).
//!
//! * every registered [`LayerSchedule`](konyok_graph::LayerSchedule): its slot map names real layers,
//!   a run terminates, and every step passes `check_step` against that slot map;
//! * every registered `QMatmulKernel` that runs on Flex, wrapped in `konyok_graph::Linear`: equals the
//!   dense f32 product, with and without a Hadamard input transform and an adapter segment, and
//!   rejects bad shapes with `Err`.
#![allow(clippy::unwrap_used)]

use burn::tensor::{Tensor, TensorData};
use konyok_core::SharedBytes;
use konyok_graph::{
    AdapterHook, AdapterSegment, CacheLayout, LayerCacheKind, LinearFactory, LinearParts, MemoKey,
    ScheduleRegistry, TransformMemo, check_step,
};
use konyok_loader::transform::InputTransform;
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::{QMatmulRegistry, QWeight, QuantRegistry};
use std::sync::Arc;

fn flex() -> burn::tensor::Device {
    konyok_backend::open(&"flex".parse().unwrap()).unwrap()
}

#[test]
fn every_schedule_has_a_consistent_slot_map_and_terminates() {
    let dev = flex();
    for s in ScheduleRegistry::all() {
        for n_layers in 1..=8 {
            let slots = s.slot_layers(n_layers);
            assert!(
                !slots.is_empty(),
                "{}: no slots for {n_layers} layers",
                s.id()
            );
            assert_eq!(s.cache_slots(n_layers), slots.len(), "{}", s.id());
            assert!(slots.iter().all(|&l| l < n_layers), "{}: {slots:?}", s.id());
            let kinds = vec![LayerCacheKind::None; n_layers];
            let layout = CacheLayout::for_schedule(&kinds, s).unwrap();
            assert_eq!(layout.slot_layer, slots);
            for tokens in [1usize, 3] {
                let h = Tensor::<2>::from_data(
                    TensorData::new(vec![0.5f32; tokens * 4], [tokens, 4]),
                    &dev,
                );
                let mut run = s.start(n_layers).unwrap();
                let mut steps = 0;
                while let Some(step) = run.next(&h).unwrap() {
                    check_step(&step, &slots, tokens).unwrap_or_else(|e| panic!("{}: {e}", s.id()));
                    steps += 1;
                    assert!(
                        steps <= 64 * slots.len(),
                        "{}: run does not terminate",
                        s.id()
                    );
                }
                assert!(steps > 0, "{}: empty run", s.id());
            }
        }
        assert!(
            s.start(0).is_err(),
            "{}: a schedule over 0 layers must be Err",
            s.id()
        );
    }
}

fn weight(rows: usize, cols: usize, w: &[f32]) -> QWeight {
    QWeight {
        name: "conf".into(),
        format: QuantRegistry::get("f32").unwrap(),
        rows,
        cols,
        host: SharedBytes::from_vec(w.iter().flat_map(|v| v.to_le_bytes()).collect()),
        device: None,
        ternary: false,
    }
}

struct Shift;

impl AdapterHook for Shift {
    fn id(&self) -> &str {
        "shift"
    }
    fn delta(&self, _site: &str, x: &Tensor<2>) -> konyok_core::Result<Option<Tensor<2>>> {
        let [t, _] = x.dims();
        Ok(Some(Tensor::<2>::ones([t, 3], &x.device())))
    }
}

#[test]
fn every_flex_matmul_kernel_works_inside_linear() {
    let dev = flex();
    let kctx = KernelCtx {
        caps: konyok_backend::BackendCaps::default(),
        numerics: NumericsProfile::F32,
    };
    let (rows, cols, tokens) = (3, 16, 4);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 7 % 11) as f32 - 5.0) / 8.0)
        .collect();
    let x: Vec<f32> = (0..tokens * cols)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) / 4.0)
        .collect();
    let tr = InputTransform::Hadamard {
        block: 8,
        signs: Some(
            (0..cols)
                .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect(),
        ),
        grouped_perm: Some((2, 2, 4)),
    };
    let mut xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
    xt = konyok_graph::transform::apply_host(xt, &tr).unwrap();
    let xt = xt.into_data().try_into_vec::<f32>().unwrap();
    let dense = |xs: &[f32]| -> Vec<f32> {
        let mut y = vec![0.0f32; tokens * rows];
        for t in 0..tokens {
            for r in 0..rows {
                y[t * rows + r] = (0..cols).map(|c| xs[t * cols + c] * w[r * cols + c]).sum();
            }
        }
        y
    };
    let mut checked = 0;
    for k in QMatmulRegistry::all() {
        if k.needs_cubecl()
            || !k.supports(QuantRegistry::get("f32").unwrap())
            || k.priority(&kctx).is_none()
        {
            continue;
        }
        let mut f = LinearFactory::new(kctx, &dev);
        for (transform, want) in [(None, dense(&x)), (Some(tr.clone()), dense(&xt))] {
            let lin = f
                .build_with_kernel(
                    LinearParts {
                        site: "conf".into(),
                        weight: weight(rows, cols, &w),
                        bias: None,
                        input_transform: transform,
                    },
                    k,
                )
                .unwrap();
            let xin = || Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
            let key = MemoKey::new(0, "x");
            let y = lin
                .forward(xin(), &[], &mut TransformMemo::new(), key)
                .unwrap();
            let got = y.into_data().try_into_vec::<f32>().unwrap();
            for (g, e) in got.iter().zip(&want) {
                assert!((g - e).abs() < 1e-4, "{}: {g} vs {e}", k.id());
            }
            let seg = [AdapterSegment::new(1..3, Arc::new(Shift))];
            let y = lin
                .forward(xin(), &seg, &mut TransformMemo::new(), key)
                .unwrap();
            let with = y.into_data().try_into_vec::<f32>().unwrap();
            for (i, (a, b)) in with.iter().zip(&got).enumerate() {
                let row = i / rows;
                let d = if (1..3).contains(&row) { 1.0 } else { 0.0 };
                assert!((a - b - d).abs() < 1e-6, "{}: row {row}", k.id());
            }
            let bad = Tensor::<2>::from_data(
                TensorData::new(vec![0.0f32; 2 * (cols + 1)], [2, cols + 1]),
                &dev,
            );
            assert!(
                lin.forward(bad, &[], &mut TransformMemo::new(), key)
                    .is_err()
            );
            let far = [AdapterSegment::new(
                3..9,
                Arc::new(Shift) as Arc<dyn AdapterHook>,
            )];
            assert!(
                lin.forward(xin(), &far, &mut TransformMemo::new(), key)
                    .is_err()
            );
        }
        checked += 1;
    }
    assert!(checked > 0, "no matmul kernel runs on Flex");
}
