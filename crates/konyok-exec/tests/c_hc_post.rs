// SPDX-License-Identifier: Apache-2.0

//! The portable stream update of Qwen4's hyper-connections (`hc_post`, `kind: lowrank`).
//! (a) launcher `ops.hc_post_lowrank` on the CubeCL device of the run equals the reference brick
//! within the Exact tolerance; (b) rule `c_hc_post_cube` takes every `hc_post` node of the Qwen4
//! tiny graph on a non-Metal Cube device (a Metal run checks with its caps marked non-Metal),
//! refuses Metal, and its plan steps prepare and emit the launcher.
//! Run: `KONYOK_EXEC_DEVICE=cpu cargo test --features konyok-backend/cube-cpu -p konyok-exec --test c_hc_post`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    use burn::tensor::{Tensor, TensorData};
    use common::region;
    use konyok_backend::burn_cubecl::CubeBackend;
    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_backend::devcaps::{self, DevCaps};
    use konyok_backend::{Device, DeviceKind};
    use konyok_exec::cube::{self, CubeLoader};
    use konyok_ir::kernel::{Backend, LoadCx, Numerics, SelectCx};
    use konyok_ir::ty::{Attrs, HostVal};
    use konyok_ir::{BrickRegistry, CallClass, Dim, SeqBucket, TBucket};
    use konyok_kernel::launch::{LaunchCx, LaunchRegistry};
    use konyok_mdf::resolved::AttrVal;
    use std::sync::Arc;

    const LAUNCHER: &str = "ops.hc_post_lowrank";

    /// The `k_*` kernel tests' Exact tolerance (relative to `max(|want|, 1)`): the backend
    /// compiler may contract `x + y * post` into one fused multiply-add, one rounding fewer.
    const EXACT_TOLERANCE: f32 = 1e-6;

    /// The device of [`common::cube_device`]; `None` skips the test.
    fn device_caps() -> Option<(Device, DevCaps)> {
        let name = common::cube_device()?;
        let (device, backend) = konyok_backend::open_with_caps(&name.parse().unwrap()).unwrap();
        let caps = devcaps::of_device(&device, &backend)
            .expect("a CubeCL device");
        Some((device, caps))
    }

    fn upload(data: &[f32], device: &Device) -> CubeTensor {
        Tensor::<1>::from_data(TensorData::new(data.to_vec(), [data.len()]), device)
            .try_into_primitive::<CubeBackend>()
            .unwrap()
    }

    fn reference(shape: [usize; 3], x: &[f32], y: &[f32], mix: &[f32]) -> Vec<f32> {
        let [tokens, streams, width] = shape;
        let attrs = Attrs(vec![("kind".to_string(), AttrVal::Lit("lowrank".to_string()))]);
        let ins = [
            HostVal::F32 { shape: vec![tokens, streams, width], data: x.to_vec() },
            HostVal::F32 { shape: vec![tokens, width], data: y.to_vec() },
            HostVal::F32 { shape: vec![tokens, streams * width + streams], data: mix.to_vec() },
        ];
        let brick = BrickRegistry::get("hc_post").expect("brick hc_post");
        match brick.eval(&attrs, &ins, &[], None, &[]).unwrap().remove(0) {
            HostVal::F32 { data, .. } => data,
            other => panic!("hc_post: not an f32 output: {other:?}"),
        }
    }

    #[test]
    fn launcher_equals_reference_brick() {
        let Some((device, caps)) = device_caps() else { return };
        let client = match device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(cube) => cube.client(),
            _ => panic!("KONYOK_EXEC_DEVICE must be a CubeCL device (cpu)"),
        };
        let launch = LaunchCx { client: &client, device: &device, caps: &caps };
        let launcher = LaunchRegistry::get(LAUNCHER).expect("launcher registered");
        for (seed, shape) in [(1_u64, [2_usize, 4, 2048]), (5, [3, 2, 5]), (9, [1, 4, 300])] {
            let [tokens, streams, width] = shape;
            let x = common::seeded(tokens * streams * width, seed, 1.0);
            let y = common::seeded(tokens * width, seed + 1, 1.0);
            let mix = common::seeded(tokens * (streams * width + streams), seed + 2, 1.0);
            let want = reference(shape, &x, &y, &mix);
            let out = upload(&vec![f32::NAN; want.len()], &device);
            let bufs = [upload(&x, &device), upload(&y, &device), upload(&mix, &device), out.clone()];
            let args = [tokens as u32, streams as u32, width as u32];
            assert!(launcher.describe(&args, &caps).is_some(), "{shape:?}: describe refuses");
            launcher.launch(&launch, &args, &bufs).unwrap();
            let got = konyok_kernel::read_f32(out).unwrap();
            let as_host = |data: Vec<f32>| HostVal::F32 { shape: vec![tokens, streams, width], data };
            common::same(&format!("{shape:?}"), &as_host(got), &as_host(want), EXACT_TOLERANCE);
        }
        assert!(launcher.describe(&[0, 4, 8], &caps).is_none(), "zero tokens must refuse");
        assert!(launcher.launch(&launch, &[1, 4], &[]).is_err(), "short args must fail");
    }

    #[test]
    fn rule_plans_every_stream_update_of_the_tiny_graph() {
        let path = common::tiny("qwen4exp", false);
        let (src, resolved) = common::resolved("qwen4exp", &path);
        let graph = region::graph(&resolved, src.as_ref());
        let Some((device, run_caps)) = device_caps() else { return };
        let caps = if run_caps.kind == DeviceKind::Metal || run_caps.msl {
            DevCaps { kind: DeviceKind::Cpu, msl: false, ..run_caps }
        } else {
            run_caps
        };
        let rule = region::rule("hc_post_cube");
        assert!(
            cube::kernels(false).iter().any(|k| k.id() == rule.id()),
            "c_hc_post_cube is not a Cube plan kernel"
        );
        let class = CallClass {
            t: TBucket::Few,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        };
        let metal = DevCaps { kind: DeviceKind::Metal, msl: true, ..caps.clone() };
        let on_device = SelectCx {
            g: &graph,
            class,
            numerics: Numerics::Exact,
            backend: Backend::Cube,
            caps: Some(&caps),
        };
        let on_metal = SelectCx { caps: Some(&metal), ..on_device };
        let unknown = SelectCx { caps: None, ..on_device };
        let used = vec![false; graph.nodes.len()];
        let mut steps = Vec::new();
        let mut shapes = Vec::new();
        for (id, post_node) in graph.nodes.iter().enumerate().filter(|(_, post_node)| post_node.op == "hc_post") {
            let hit = konyok_ir::pat::find(&graph, rule.decl().pat, id as u32, &used)
                .unwrap_or_else(|| panic!("{}: the pattern does not match", post_node.name));
            assert!(rule.guard(&hit, &on_device), "{}: guard refuses {}", post_node.name, caps.runtime);
            assert!(!rule.guard(&hit, &on_metal), "{}: guard takes Metal", post_node.name);
            assert!(!rule.guard(&hit, &unknown), "{}: guard takes unknown caps", post_node.name);
            match graph.vals[post_node.ins[0] as usize].ty.dims.as_slice() {
                [Dim::T, Dim::C(streams), Dim::C(width)] => shapes.push((*streams, *width)),
                other => panic!("{}: x is not [T, L, E]: {other:?}", post_node.name),
            }
            steps.push(konyok_plan::Step { kernel: rule, m: hit });
        }
        assert!(!steps.is_empty(), "the Qwen4 tiny graph has no hc_post");
        let mut loader = CubeLoader::new(
            &device,
            caps.clone(),
            src.clone(),
            Arc::new(resolved.clone()),
            Default::default(),
            region::tuner("cpu"),
            None,
        )
        .unwrap();
        let rows = 3;
        let mut plan = konyok_plan::plan::build(&graph, steps, &mut LoadCx { g: &graph, x: &mut loader }, rows, 256)
            .expect("the plan executor refuses the hc_post steps");
        plan.class = class;
        let recs = cube::dry_rows(&plan, &caps, rows).expect("dry trace of the hc_post steps");
        assert_eq!(recs.len(), shapes.len(), "one launch per hc_post");
        for (rec, (streams, width)) in recs.iter().zip(&shapes) {
            assert_eq!(rec.w, LAUNCHER);
            assert_eq!(rec.a, vec![rows as u32, *streams, *width]);
        }
    }
}
