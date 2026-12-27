// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The low-rank hyper-connection collapse on a CubeCL device (`KONYOK_EXEC_DEVICE=cpu
//! --features konyok-backend/cube-cpu`): launcher `ops.hc_collapse_lowrank` and rule
//! `c_hc_collapse_cube` against `Brick::eval` of `hc_collapse` on seeded inputs at Qwen4's decode
//! shapes (4 streams of 2048, both mix widths), within `k · 2^-24 · Σ|terms|` per element (only
//! the sums of squares are added in another order); the lane form bit for bit.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    use burn::tensor::{Int, Tensor, TensorData};
    use common::{Case, N, a, f, i, w};
    use konyok_backend::DeviceKind;
    use konyok_backend::burn_cubecl::CubeBackend;
    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_backend::devcaps::{DevCaps, dev_caps};
    use konyok_core::GgmlType;
    use konyok_exec::cube::{self, CubeLoader, CubeRun, Form, Val};
    use konyok_graph::SequenceCache;
    use konyok_ir::kernel::Numerics;
    use konyok_ir::ty::{HostVal, HostW, SeqRows};
    use konyok_ir::{BrickRegistry, CallClass, SeqBucket, TBucket};
    use konyok_kernel::launch::{LaunchCx, LaunchRegistry};
    use std::collections::BTreeSet;

    const STREAMS: usize = 4;
    const WIDTH: usize = 2048;
    const EPS: f32 = 1e-6;
    /// The bound's factor: the sums of squares of 2048 terms in another order, the reciprocal
    /// square root (not correctly rounded on every GPU) and the products after it.
    const SLACK: f32 = 64.0;

    struct Device {
        name: String,
        device: burn::tensor::Device,
        client: konyok_backend::cubecl::client::Client,
        caps: DevCaps,
    }

    /// The device of [`common::cube_device`]; `None` skips the test.
    fn device() -> Option<Device> {
        let name = common::cube_device()?;
        let (device, backend_caps) =
            konyok_backend::open_with_caps(&name.parse().unwrap()).unwrap();
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(cube) => cube.client(),
            _ => panic!("{name} is not a CubeCL device"),
        };
        let caps = dev_caps(&client, &backend_caps);
        Some(Device { name, device, client, caps })
    }

    fn upload(data: &[f32], dev: &Device) -> CubeTensor {
        Tensor::<1>::from_data(TensorData::new(data.to_vec(), [data.len()]), &dev.device)
            .try_into_primitive::<CubeBackend>()
            .unwrap()
    }

    fn read(t: &CubeTensor, len: usize) -> Vec<f32> {
        let bytes = t.client.read_one(t.handle.clone()).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes)[..len].to_vec()
    }

    fn values(host: &HostVal) -> &[f32] {
        match host {
            HostVal::F32 { data, .. } => data,
            other => panic!("not f32: {other:?}"),
        }
    }

    /// Seeded gates in (0, 1), as the mix brick's sigmoid leaves them.
    fn gates(tokens: usize, width: usize, seed: u64) -> HostVal {
        let data = common::seeded(tokens * width, seed, 4.0)
            .into_iter()
            .map(|v| 1.0 / (1.0 + (-v).exp()))
            .collect();
        HostVal::F32 { shape: vec![tokens, width], data }
    }

    fn gated_attrs() -> Vec<(String, konyok_mdf::resolved::AttrVal)> {
        a(&[("kind", w("lowrank")), ("norm_eps", f(f64::from(EPS)))])
    }

    fn reference(attrs: &[(String, konyok_mdf::resolved::AttrVal)], ins: &[HostVal], norm: Option<&[f32]>) -> Vec<f32> {
        common::link();
        let bytes: Vec<u8> = norm.unwrap_or_default().iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = [(STREAMS * WIDTH) as u64];
        let weights: Vec<Option<HostW<'_>>> = match norm {
            Some(_) => vec![Some(HostW { shape: &shape, ggml: GgmlType::F32, bytes: &bytes })],
            None => vec![],
        };
        let outs = BrickRegistry::require("hc_collapse")
            .unwrap()
            .eval(&konyok_ir::ty::Attrs(attrs.to_vec()), ins, &weights, None, &[])
            .unwrap();
        values(&outs[0]).to_vec()
    }

    /// `Σ_s |((x · scale) · norm) · gate|` per output element, times `1 / L`: the bound's scale.
    fn magnitudes(x: &[f32], mix: &[f32], norm: &[f32], tokens: usize, mix_width: usize) -> Vec<f32> {
        let mut out = vec![0f32; tokens * WIDTH];
        for token in 0..tokens {
            for stream in 0..STREAMS {
                let row = &x[(token * STREAMS + stream) * WIDTH..][..WIDTH];
                let mean = row.iter().map(|v| v * v).sum::<f32>() / WIDTH as f32;
                let scale = 1.0 / (mean + EPS).sqrt();
                for col in 0..WIDTH {
                    let gate = mix[token * mix_width + stream * WIDTH + col];
                    out[token * WIDTH + col] += (row[col] * scale * norm[stream * WIDTH + col] * gate).abs();
                }
            }
        }
        out.iter().map(|v| v / STREAMS as f32).collect()
    }

    /// Every element within `SLACK · 2^-24 · magnitude`; the worst ratio of error to `2^-24 ·
    /// magnitude` is returned.
    fn close(what: &str, got: &[f32], want: &[f32], scale: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len(), "{what}: lengths");
        let unit = f32::EPSILON / 2.0;
        let mut worst = 0f32;
        for (k, ((g, w), s)) in got.iter().zip(want).zip(scale).enumerate() {
            let bound = SLACK * unit * s.max(f32::MIN_POSITIVE);
            assert!(g.is_finite() && (g - w).abs() <= bound, "{what}: [{k}] {g} vs {w} (bound {bound})");
            worst = worst.max((g - w).abs() / (unit * s.max(f32::MIN_POSITIVE)));
        }
        worst
    }

    #[test]
    fn launcher_matches_brick() {
        let Some(dev) = device() else { return };
        let launcher = LaunchRegistry::get("ops.hc_collapse_lowrank").expect("launcher registered");
        let context = LaunchCx { client: &dev.client, device: &dev.device, caps: &dev.caps };
        let gate = STREAMS * WIDTH;
        for (tokens, mix_width) in [(1, gate + STREAMS), (1, gate), (3, gate + STREAMS)] {
            let x = common::act(&[tokens, STREAMS, WIDTH], 11 + tokens as u64);
            let mix = gates(tokens, mix_width, 23);
            let norm = common::seeded(gate, 31, 1.0);
            let want = reference(&gated_attrs(), &[x.clone(), mix.clone()], Some(&norm));
            let out = upload(&vec![f32::NAN; tokens * WIDTH], &dev);
            let bufs = [upload(values(&x), &dev), upload(values(&mix), &dev), upload(&norm, &dev), out.clone()];
            let args = [tokens as u32, STREAMS as u32, WIDTH as u32, mix_width as u32, EPS.to_bits(), 0];
            assert!(launcher.describe(&args, &dev.caps).is_some(), "describe refuses {args:?}");
            launcher.launch(&context, &args, &bufs).unwrap();
            let got = read(&out, tokens * WIDTH);
            let scale = magnitudes(values(&x), values(&mix), &norm, tokens, mix_width);
            let worst = close(&format!("T {tokens} M {mix_width}"), &got, &want, &scale);
            println!("T {tokens} M {mix_width}: worst error {worst:.2} x 2^-24 x sum|terms|");
        }
    }

    #[test]
    fn lane_form_matches_brick() {
        let Some(dev) = device() else { return };
        let launcher = LaunchRegistry::get("ops.hc_collapse_lowrank").expect("launcher registered");
        let context = LaunchCx { client: &dev.client, device: &dev.device, caps: &dev.caps };
        let tokens = 3;
        let x = common::act(&[tokens, STREAMS, WIDTH], 5);
        for lane in 0..STREAMS {
            let want = reference(&a(&[("lane", i(lane as i64))]), std::slice::from_ref(&x), None);
            let out = upload(&vec![f32::NAN; tokens * WIDTH], &dev);
            let args = [tokens as u32, STREAMS as u32, WIDTH as u32, 0, 0, lane as u32 + 1];
            launcher.launch(&context, &args, &[upload(values(&x), &dev), out.clone()]).unwrap();
            let got = read(&out, tokens * WIDTH);
            assert!(got.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()), "lane {lane}");
        }
    }

    /// One `hc_collapse` node (`kind: lowrank`) with `tokens` rows of a `mix_width` mix.
    fn case(tokens: usize, mix_width: usize) -> Case {
        let mut node: N = common::n("hc_collapse", gated_attrs(), &[1, 2]);
        node.w = vec![("norm", vec![(STREAMS * WIDTH) as u64], common::seeded(STREAMS * WIDTH, 41, 1.0))];
        let ins = vec![common::act(&[tokens, STREAMS, WIDTH], 43), gates(tokens, mix_width, 47)];
        Case::new(ins, vec![node])
    }

    #[test]
    fn rule_matches_brick() {
        let Some(dev) = device() else { return };
        let rule = konyok_ir::KernelRegistry::get("c_hc_collapse_cube").expect("rule registered");
        let gate = STREAMS * WIDTH;
        for (tokens, mix_width) in [(1, gate + STREAMS), (2, gate)] {
            let c = case(tokens, mix_width);
            let open = || konyok_backend::open_with_caps(&dev.name.parse().unwrap()).unwrap();
            let mut built = common::build_on(&c, open());
            let want = common::host_eval(&mut built, &c, 0);
            let eager =
                common::loader_on(built.ld.source.clone(), (*built.ld.r).clone(), c.profile, open());
            let mut loader = CubeLoader::new(
                &dev.device,
                dev.caps.clone(),
                built.ld.source.clone(),
                built.ld.r.clone(),
                Default::default(),
                common::region::tuner("none"),
                Some(eager),
            )
            .unwrap();
            let class = CallClass {
                t: if tokens == 1 { TBucket::One } else { TBucket::Few },
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            };
            let plan = cube::plan(&built.g, class, Numerics::Exact, &[rule], &BTreeSet::new(), &dev.caps, &mut loader, tokens, 256).unwrap();
            assert_eq!(plan.steps.len(), 1, "one step");
            assert_eq!(plan.steps[0].kernel.id(), "c_hc_collapse_cube");
            let context = LaunchCx { client: &loader.client, device: &dev.device, caps: &dev.caps };
            let arena = cube::Arena::new(&context, &plan.arena.bytes).unwrap();
            let mut vals: Vec<Option<Val>> = vec![None; built.g.vals.len()];
            let ids = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; tokens], [tokens]), &dev.device);
            vals[0] = Some(Val { t: ids.try_into_primitive::<CubeBackend>().unwrap(), form: Form::F32 });
            for (j, host) in c.ins.iter().enumerate() {
                vals[j + 1] = Some(Val { t: upload(values(host), &dev), form: Form::F32 });
            }
            let mut caches: Vec<&mut dyn SequenceCache> =
                built.caches.iter_mut().map(|cache| cache as &mut dyn SequenceCache).collect();
            let seqs = [SeqRows { slot: 0, rows: 0..tokens, pos0: 0, shift: 0 }];
            cube::run(
                &plan,
                &mut CubeRun {
                    g: &built.g,
                    seqs: &seqs,
                    caches: &mut caches,
                    tap: None,
                    vals: &mut vals,
                    arena: &arena, ld: &loader,
                },
            )
            .unwrap();
            let out = built.g.nodes[0].outs[0] as usize;
            let got = read(&vals[out].as_ref().expect("collapse written").t, tokens * WIDTH);
            let scale = magnitudes(values(&c.ins[0]), values(&c.ins[1]), &common::seeded(gate, 41, 1.0), tokens, mix_width);
            close(&format!("rule T {tokens} M {mix_width}"), &got, values(&want[0]), &scale);
        }
    }

    #[test]
    fn rule_stays_off_metal() {
        let Some(dev) = device() else { return };
        let rule = konyok_ir::KernelRegistry::get("c_hc_collapse_cube").expect("rule registered");
        let c = case(1, STREAMS * WIDTH + STREAMS);
        let built = common::build(&c);
        let hit = konyok_ir::pat::find(&built.g, rule.decl().pat, 0, &vec![false]).expect("pattern matches");
        let context = |caps| konyok_ir::SelectCx {
            g: &built.g,
            class: CallClass {
                t: TBucket::One,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            numerics: Numerics::Exact,
            backend: konyok_ir::kernel::Backend::Cube,
            caps,
        };
        assert!(rule.guard(&hit, &context(Some(&dev.caps))), "takes the node on {}", dev.caps.runtime);
        let metal = DevCaps { kind: DeviceKind::Metal, ..dev.caps.clone() };
        assert!(!rule.guard(&hit, &context(Some(&metal))), "stays off Metal");
        assert!(!rule.guard(&hit, &context(None)), "no caps, no rule");
    }

    #[test]
    fn rule_keeps_off_other_forms() {
        let rule = konyok_ir::KernelRegistry::get("c_hc_collapse_cube").expect("rule registered");
        let Some(dev) = device() else { return };
        let mut c = case(1, 2 * STREAMS);
        c.nodes[0].attrs = Vec::new();
        c.nodes[0].w = Vec::new();
        let built = common::build(&c);
        let hit = konyok_ir::pat::find(&built.g, rule.decl().pat, 0, &vec![false]).expect("pattern matches");
        let context = konyok_ir::SelectCx {
            g: &built.g,
            class: CallClass {
                t: TBucket::One,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            numerics: Numerics::Exact,
            backend: konyok_ir::kernel::Backend::Cube,
            caps: Some(&dev.caps),
        };
        assert!(!rule.guard(&hit, &context), "the pre-weighted form is not this rule's");
    }
}
