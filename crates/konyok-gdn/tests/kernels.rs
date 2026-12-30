// SPDX-License-Identifier: Apache-2.0

//! Every GDN / short-conv kernel on random inputs: chunked == step == reference for the
//! pre-registered lengths, CubeCL (cube-cpu when compiled) == reference, raw == activated gates,
//! bad shapes are `Err`, checkpoints restore exactly.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

#[path = "it/common/mod.rs"]
mod common;

use common::*;
use konyok_gdn::{GdnCheckpoint, GdnGates, GdnInputs, GdnShape, HostCheckpoint};
use konyok_ops::NumericsProfile;

const SHAPE: GdnShape = GdnShape {
    d_state: 128,
    n_k_heads: 2,
    n_v_heads: 4,
    d_conv: 4,
};

#[test]
fn every_kernel_equals_the_step_reference() {
    let bar = tol("chunked_vs_step", "rel");
    let lengths: Vec<usize> = prereg()["chunked_vs_step"]["lengths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_integer().unwrap() as usize)
        .collect();
    assert_eq!(lengths, vec![1, 63, 64, 65, 1000]);
    let reference = konyok_gdn::GdnRegistry::require("gdn_reference").unwrap();
    for (dev_name, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        for &seq in &lengths {
            let batch = if seq > 100 { 1 } else { 2 };
            let case = Case::random(SHAPE, batch, seq, 100 + seq as u64);
            let (wo, ws) = reference.forward(&SHAPE, case.inputs(&dev), &c).unwrap();
            let (wo, ws) = (host(wo), host(ws));
            for k in gdn_kernels(caps) {
                let (o, s) = k.forward(&SHAPE, case.inputs(&dev), &c).unwrap();
                let (eo, es) = (rel(&host(o), &wo), rel(&host(s), &ws));
                println!("{dev_name} {} T={seq}: out {eo:.2e} state {es:.2e}", k.id());
                assert!(
                    eo <= bar && es <= bar,
                    "{dev_name} {} T={seq}: {eo:.2e} / {es:.2e}",
                    k.id()
                );
            }
        }
    }
}

#[test]
fn step_kernel_layouts_are_bit_identical() {
    for (dev_name, dev, caps) in devices() {
        if !caps.cubecl_kernels || caps.kind == konyok_backend::DeviceKind::Metal {
            continue;
        }
        let c = ctx(caps, NumericsProfile::F32);
        let plane = konyok_gdn::GdnRegistry::require("gdn_cube_step").unwrap();
        let serial = konyok_gdn::GdnRegistry::require("gdn_cube_step_serial").unwrap();
        for (batch, seq) in [(1, 1), (3, 1), (1, 5), (2, 65), (1, 300)] {
            let case = Case::random(SHAPE, batch, seq, 900 + seq as u64);
            for inputs in [case.inputs(&dev), case.activated_inputs(&dev)] {
                let (po, ps) = plane.forward(&SHAPE, inputs.clone(), &c).unwrap();
                let (so, ss) = serial.forward(&SHAPE, inputs, &c).unwrap();
                let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                assert!(
                    bits(host(po)) == bits(host(so)) && bits(host(ps)) == bits(host(ss)),
                    "{dev_name} b={batch} T={seq}: plane-per-row step != serial step"
                );
            }
            println!("{dev_name} b={batch} T={seq}: plane step == serial step (bits)");
        }
    }
}

/// Every schedule of `gdn_cube_step`'s plane path (the tuner's candidates: the tiles of
/// `gdn_step_warp_kernel` and the tile kernel) runs the float operations of the one-lane-per-row
/// tile `v1p4g0` in its order: same bits, decode and prefill, several sequences, raw and activated
/// gates.
#[test]
fn plane_step_schedules_are_bit_identical() {
    for (dev_name, dev, caps) in devices() {
        if !caps.cubecl_kernels {
            continue;
        }
        let c = ctx(caps, NumericsProfile::F32);
        let step = konyok_gdn::GdnRegistry::require("gdn_cube_step").unwrap();
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for (batch, seq) in [(1, 1), (3, 1), (1, 5), (2, 65), (1, 300), (1, 600)] {
            let case = Case::random(SHAPE, batch, seq, 900 + seq as u64);
            for inputs in [case.inputs(&dev), case.activated_inputs(&dev)] {
                let mut want = None;
                for sched in ["v1p4g0", "v4p4g256", "v4p2g256", "v4p8g256", "tile4,8,16"] {
                    konyok_gdn::cube_kernels::set_step_schedule(Some(sched));
                    let (out, state) = step.forward(&SHAPE, inputs.clone(), &c).unwrap();
                    konyok_gdn::cube_kernels::set_step_schedule(None);
                    let got = (bits(host(out)), bits(host(state)));
                    let want = want.get_or_insert_with(|| got.clone());
                    let diff = got.0.iter().zip(&want.0).filter(|(a, b)| a != b).count();
                    assert!(
                        diff == 0 && got.1 == want.1,
                        "{dev_name} b={batch} T={seq} {sched}: plane step != v1p4g0 ({diff} outputs differ)"
                    );
                }
            }
            println!("{dev_name} b={batch} T={seq}: every plane step schedule == v1p4g0 (bits)");
        }
    }
}

#[test]
fn split_calls_equal_one_call() {
    for (_, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let case = Case::random(SHAPE, 1, 70, 5);
        for k in gdn_kernels(caps) {
            let (o_all, s_all) = k.forward(&SHAPE, case.inputs(&dev), &c).unwrap();
            let inp = case.inputs(&dev);
            let part = |x: &GdnInputs, r: std::ops::Range<usize>, state| GdnInputs {
                q: x.q.clone().narrow(1, r.start, r.len()),
                k: x.k.clone().narrow(1, r.start, r.len()),
                v: x.v.clone().narrow(1, r.start, r.len()),
                gates: match &x.gates {
                    GdnGates::Raw {
                        alpha,
                        beta,
                        dt_bias,
                        a,
                    } => GdnGates::Raw {
                        alpha: alpha.clone().narrow(1, r.start, r.len()),
                        beta: beta.clone().narrow(1, r.start, r.len()),
                        dt_bias: dt_bias.clone(),
                        a: a.clone(),
                    },
                    GdnGates::Activated { .. } => unreachable!(),
                },
                state,
            };
            let (o1, s1) = k
                .forward(&SHAPE, part(&inp, 0..64, inp.state.clone()), &c)
                .unwrap();
            let (o2, s2) = k.forward(&SHAPE, part(&inp, 64..70, s1), &c).unwrap();
            let o_split = burn::tensor::Tensor::cat(vec![o1, o2], 1);
            let bar = tol("chunked_vs_step", "rel");
            assert!(rel(&host(o_split), &host(o_all)) <= bar, "{}", k.id());
            assert!(rel(&host(s2), &host(s_all)) <= bar, "{}", k.id());
        }
    }
}

#[test]
fn raw_and_activated_gates_agree() {
    for (_, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let case = Case::random(SHAPE, 2, 9, 11);
        for k in gdn_kernels(caps) {
            let (o1, s1) = k.forward(&SHAPE, case.inputs(&dev), &c).unwrap();
            let (o2, s2) = k.forward(&SHAPE, case.activated_inputs(&dev), &c).unwrap();
            let e = rel(&host(o1), &host(o2)).max(rel(&host(s1), &host(s2)));
            let bar = if k.needs_cubecl() { 1e-5 } else { 0.0 };
            assert!(e <= bar, "{}: {e:.2e}", k.id());
        }
    }
}

#[test]
fn empty_sequence_keeps_the_state() {
    for (_, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let case = Case::random(SHAPE, 1, 0, 1);
        for k in gdn_kernels(caps) {
            let (o, s) = k.forward(&SHAPE, case.inputs(&dev), &c).unwrap();
            assert_eq!(o.dims(), [1, 0, 4, 128]);
            assert_eq!(host(s), case.state, "{}", k.id());
        }
    }
}

#[test]
fn bad_shapes_are_errors() {
    for (_, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let case = Case::random(SHAPE, 1, 3, 2);
        for k in gdn_kernels(caps) {
            let mut bad = case.inputs(&dev);
            bad.v = t(&vec![0.0; 3 * 3 * 128], [1, 3, 3, 128], &dev);
            assert!(k.forward(&SHAPE, bad, &c).is_err(), "{} v", k.id());
            let mut bad = case.inputs(&dev);
            bad.state = t(&vec![0.0; 2 * 4 * 128 * 128], [2, 4, 128, 128], &dev);
            assert!(k.forward(&SHAPE, bad, &c).is_err(), "{} state", k.id());
            let mut bad = case.inputs(&dev);
            bad.gates = GdnGates::Activated {
                g: t(&[0.0; 4], [1, 1, 4], &dev),
                beta: t(&[0.0; 12], [1, 3, 4], &dev),
            };
            assert!(k.forward(&SHAPE, bad, &c).is_err(), "{} gates", k.id());
            let odd = GdnShape {
                n_k_heads: 3,
                ..SHAPE
            };
            assert!(
                k.forward(&odd, case.inputs(&dev), &c).is_err(),
                "{} heads",
                k.id()
            );
            let mut bad = case.inputs(&dev);
            bad.q = bad.q.cast(burn::tensor::DType::F16);
            assert!(k.forward(&SHAPE, bad, &c).is_err(), "{} dtype", k.id());
        }
        for k in conv_kernels(caps) {
            let x = t(&[0.0; 2 * 8], [1, 2, 8], &dev);
            let w = t(&[0.0; 8 * 4], [8, 4], &dev);
            let bad_win = t(&[0.0; 2 * 8], [1, 2, 8], &dev);
            assert!(k.forward(x.clone(), bad_win, w.clone(), &c).is_err());
            let win = t(&[0.0; 3 * 8], [1, 3, 8], &dev);
            let bad_w = t(&[0.0; 7 * 4], [7, 4], &dev);
            assert!(k.forward(x, win, bad_w, &c).is_err());
        }
    }
}

#[test]
fn short_conv_kernels_equal_the_reference() {
    let reference = konyok_gdn::ShortConvRegistry::require("short_conv_reference").unwrap();
    for (dev_name, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let mut r = Rng::new(9);
        for &(b, s, ch) in &[(1usize, 1usize, 64usize), (2, 7, 96), (1, 70, 40)] {
            let x = r.vec(b * s * ch, 1.0);
            let win = r.vec(b * 3 * ch, 1.0);
            let w = r.vec(ch * 4, 0.5);
            let run = |k: &dyn konyok_gdn::ShortConvKernel| {
                let (o, nw) = k
                    .forward(
                        t(&x, [b, s, ch], &dev),
                        t(&win, [b, 3, ch], &dev),
                        t(&w, [ch, 4], &dev),
                        &c,
                    )
                    .unwrap();
                (host(o), host(nw))
            };
            let (wo, ww) = run(reference);
            for k in conv_kernels(caps) {
                let (o, nw) = run(k);
                let e = rel(&o, &wo);
                assert!(
                    e <= tol("short_conv_kernel_vs_fork", "rel"),
                    "{dev_name} {}: {e:.2e}",
                    k.id()
                );
                assert_eq!(nw, ww, "{dev_name} {}: window", k.id());
            }
        }
    }
}

#[test]
fn fused_conv_qkv_is_bit_identical_to_the_two_kernels() {
    for (dev_name, dev, caps) in devices() {
        if !caps.cubecl_kernels {
            continue;
        }
        let conv = konyok_gdn::ShortConvRegistry::require("short_conv_cube").unwrap();
        let c = ctx(caps, NumericsProfile::F32);
        let mut r = Rng::new(19);
        for &(nk, nv, d, s) in &[
            (2usize, 4usize, 128usize, 3usize),
            (2, 4, 128, 70),
            (16, 48, 128, 512),
            (16, 48, 128, 1000),
            (1, 2, 64, 9),
        ] {
            let ch = (2 * nk + nv) * d;
            let x = r.vec(s * ch, 1.5);
            let win = r.vec(3 * ch, 1.5);
            let w = r.vec(ch * 4, 0.5);
            let Some((q, k, v, nw)) = conv
                .forward_qkv(
                    t(&x, [s, ch], &dev),
                    t(&win, [3, ch], &dev),
                    t(&w, [ch, 4], &dev),
                    [nk, nv, d],
                    1e-6,
                    &c,
                )
                .unwrap()
            else {
                println!("{dev_name}: no fused conv + qkv");
                continue;
            };
            let (o, nw0) = conv
                .forward(
                    t(&x, [1, s, ch], &dev),
                    t(&win, [1, 3, ch], &dev),
                    t(&w, [ch, 4], &dev),
                    &c,
                )
                .unwrap();
            let (q0, k0, v0) = konyok_ops::tensor::gdn_qkv(&o.reshape([s, ch]), nk, nv, d, 1e-6)
                .unwrap()
                .unwrap();
            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert!(bits(host(q)) == bits(host(q0)), "{dev_name} s={s}: q");
            assert!(bits(host(k)) == bits(host(k0)), "{dev_name} s={s}: k");
            assert!(bits(host(v)) == bits(host(v0)), "{dev_name} s={s}: v");
            assert!(
                bits(host(nw)) == bits(host(nw0.reshape([3, ch]))),
                "{dev_name} s={s}: window"
            );
            println!(
                "{dev_name} nk={nk} nv={nv} d={d} s={s}: fused conv + qkv == two kernels (bits)"
            );
        }
    }
}

#[test]
fn checkpoints_restore_exactly() {
    for (_, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let case = Case::random(SHAPE, 1, 20, 3);
        let window = t(
            &vec![0.5f32; 3 * SHAPE.conv_channels()],
            [1, 3, SHAPE.conv_channels()],
            &dev,
        );
        for k in gdn_kernels(caps) {
            let inp = case.inputs(&dev);
            let state0 = inp.state.clone();
            let ck = GdnCheckpoint::take(&state0, &window, 0);
            let (o1, s1) = k.forward(&SHAPE, inp, &c).unwrap();
            let (st, _w) = ck.restore(&SHAPE).unwrap();
            assert_eq!(host(st.clone()), case.state, "{}: snapshot moved", k.id());
            let mut again = case.inputs(&dev);
            again.state = st;
            let (o2, s2) = k.forward(&SHAPE, again, &c).unwrap();
            assert_eq!(host(o1), host(o2), "{}", k.id());
            let s1h = host(s1.clone());
            assert_eq!(s1h, host(s2), "{}", k.id());
            let later = GdnCheckpoint::take(&s1, &window, 20);
            let exported: HostCheckpoint = later.export().unwrap();
            let json = serde_json::to_string(&exported).unwrap();
            let back: HostCheckpoint = serde_json::from_str(&json).unwrap();
            let imported = back.import(&dev).unwrap();
            assert_eq!(imported.tokens, 20);
            assert_eq!(host(imported.restore(&SHAPE).unwrap().0), s1h);
            assert_eq!(
                later.bytes(),
                ((4 * 128 * 128) + 3 * SHAPE.conv_channels()) as u64 * 4
            );
        }
        let wrong = GdnShape {
            n_v_heads: 8,
            ..SHAPE
        };
        let ck = GdnCheckpoint::take(&t(&case.state, [1, 4, 128, 128], &dev), &window, 0);
        assert!(ck.restore(&wrong).is_err());
        let bad = HostCheckpoint {
            state_dims: [1, 1, 2, 2],
            state: vec![0.0; 3],
            window_dims: [1, 1, 1],
            window: vec![0.0],
            tokens: 0,
        };
        assert!(bad.import(&dev).is_err());
    }
}

#[test]
fn decode_fused_equals_the_composition() {
    let sh = SHAPE;
    let (d, nk, nv, taps) = (sh.d_state, sh.n_k_heads, sh.n_v_heads, sh.d_conv);
    let ch = sh.conv_channels();
    let eps = 1e-6f32;
    for (dev_name, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let mut r = Rng::new(77);
        for step in 0..3 {
            let qkv = r.vec(ch, 1.0);
            let win = r.vec((taps - 1) * ch, 1.0);
            let cw = r.vec(ch * taps, 0.5);
            let z = r.vec(nv * d, 1.0);
            let alpha = r.vec(nv, 4.0);
            let beta = r.vec(nv, 4.0);
            let dt = r.vec(nv, 2.0);
            let a: Vec<f32> = (0..nv).map(|_| -(r.f().abs() * 8.0 + 0.05)).collect();
            let st = r.vec(nv * d * d, 0.05);
            let nw = r.vec(d, 1.0);
            let inputs = konyok_gdn::GdnDecodeInputs {
                qkv: t(&qkv, [1, ch], &dev),
                window: t(&win, [taps - 1, ch], &dev),
                conv_w: t(&cw, [ch, taps], &dev),
                z: t(&z, [1, nv * d], &dev),
                gates: konyok_gdn::DecodeGates::Raw {
                    alpha: t(&alpha, [1, nv], &dev),
                    beta: t(&beta, [1, nv], &dev),
                },
                dt_bias: t(&dt, [nv], &dev),
                a: t(&a, [nv], &dev),
                state: t(&st, [nv, d, d], &dev),
                norm_w: t(&nw, [d], &dev),
                l2_eps: eps,
                norm_eps: eps,
                out_hadamard: None,
            };
            for k in gdn_kernels(caps) {
                let Some((y, w2, s2, _)) = k.decode_fused(&sh, &inputs, &c).unwrap() else {
                    continue;
                };
                assert!(
                    caps.cubecl_kernels,
                    "{dev_name} {}: fused without cube",
                    k.id()
                );
                let conv = konyok_gdn::ShortConvRegistry::require("short_conv_cube").unwrap();
                let (co, cwin) = conv
                    .forward(
                        t(&qkv, [1, 1, ch], &dev),
                        t(&win, [1, taps - 1, ch], &dev),
                        t(&cw, [ch, taps], &dev),
                        &c,
                    )
                    .unwrap();
                let (q, kk, v) =
                    konyok_ops::tensor::gdn_qkv(&co.reshape([1, ch]), nk, nv, d, f64::from(eps))
                        .unwrap()
                        .unwrap();
                let step_k = konyok_gdn::GdnRegistry::require("gdn_cube_step").unwrap();
                let (o, s) = step_k
                    .forward(
                        &sh,
                        GdnInputs {
                            q: q.reshape([1, 1, nk, d]),
                            k: kk.reshape([1, 1, nk, d]),
                            v: v.reshape([1, 1, nv, d]),
                            gates: GdnGates::Raw {
                                alpha: t(&alpha, [1, 1, nv], &dev),
                                beta: t(&beta, [1, 1, nv], &dev),
                                dt_bias: t(&dt, [nv], &dev),
                                a: t(&a, [nv], &dev),
                            },
                            state: t(&st, [1, nv, d, d], &dev),
                        },
                        &c,
                    )
                    .unwrap();
                let yc = konyok_ops::tensor::rms_norm_gated(
                    o.reshape([nv, d]),
                    t(&nw, [d], &dev),
                    t(&z, [nv, d], &dev),
                    f64::from(eps),
                )
                .unwrap();
                let (ey, es) = (rel(&host(y), &host(yc)), rel(&host(s2), &host(s)));
                println!(
                    "{dev_name} {} step {step}: y {ey:.2e} state {es:.2e}",
                    k.id()
                );
                assert!(
                    ey <= 1e-5 && es <= 1e-5,
                    "{dev_name} {}: {ey:.2e} / {es:.2e}",
                    k.id()
                );
                assert_eq!(
                    host(w2),
                    host(cwin.reshape([taps - 1, ch])),
                    "{dev_name} {}: window",
                    k.id()
                );
            }
        }
    }
}

/// `konyok_quant::cube::plain::gemv_row::<f32>` (mmvf order, f32 accumulator), the host twin of the
/// plain GEMV the fused decode's gate GEMV must reproduce bit for bit.
fn mmvf_row_f32(w: &[f32], x: &[f32]) -> f32 {
    fn bfly(v: &mut [f32; 32]) {
        for off in [16usize, 8, 4, 2, 1] {
            let old = *v;
            for l in 0..32 {
                v[l] = old[l] + old[l ^ off];
            }
        }
    }
    let k = x.len();
    let bs = {
        let (mut best, mut nb) = (32usize, k.div_ceil(64));
        let mut b = 64;
        while b <= 256 {
            if k.div_ceil(2 * b) < nb {
                nb = k.div_ceil(2 * b);
                best = b;
            }
            b += 32;
        }
        best
    };
    let mut tmp = vec![0f32; bs];
    for (tid, acc) in tmp.iter_mut().enumerate() {
        let mut c2 = tid;
        while 2 * c2 < k {
            let c = 2 * c2;
            *acc = w[c].mul_add(x[c], *acc);
            *acc = w[c + 1].mul_add(x[c + 1], *acc);
            c2 += bs;
        }
    }
    let mut lanes = [0f32; 32];
    for (i, ch) in tmp.chunks(32).enumerate() {
        let mut v = [0f32; 32];
        v.copy_from_slice(ch);
        bfly(&mut v);
        lanes[i] = v[0];
    }
    if bs == 32 {
        return lanes[0];
    }
    bfly(&mut lanes);
    lanes[0]
}

#[test]
fn decode_fused_gate_gemv_equals_given_gates() {
    let sh = SHAPE;
    let (d, nv, taps) = (sh.d_state, sh.n_v_heads, sh.d_conv);
    let ch = sh.conv_channels();
    let eps = 1e-6f32;
    let k = 5120usize;
    let mut ran = false;
    for (_dev_name, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let mut r = Rng::new(91);
        let bf = |v: f32| f32::from_bits(v.to_bits() & 0xFFFF_0000);
        let wa: Vec<f32> = r.vec(nv * k, 0.05).into_iter().map(bf).collect();
        let wb: Vec<f32> = r.vec(nv * k, 0.05).into_iter().map(bf).collect();
        let words = |w: &[f32]| {
            let mut out: Vec<i32> = w
                .chunks(2)
                .map(|p| ((p[0].to_bits() >> 16) | (p[1].to_bits() & 0xFFFF_0000)) as i32)
                .collect();
            out.extend([0, 0]);
            let n = out.len();
            burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(out, [n]),
                &dev,
            )
        };
        let xg = r.vec(k, 1.0);
        let alpha: Vec<f32> = (0..nv)
            .map(|h| mmvf_row_f32(&wa[h * k..(h + 1) * k], &xg))
            .collect();
        let beta: Vec<f32> = (0..nv)
            .map(|h| mmvf_row_f32(&wb[h * k..(h + 1) * k], &xg))
            .collect();
        let qkv = r.vec(ch, 1.0);
        let win = r.vec((taps - 1) * ch, 1.0);
        let cw = r.vec(ch * taps, 0.5);
        let z = r.vec(nv * d, 1.0);
        let dt = r.vec(nv, 2.0);
        let a: Vec<f32> = (0..nv).map(|_| -(r.f().abs() * 8.0 + 0.05)).collect();
        let st = r.vec(nv * d * d, 0.05);
        let nw = r.vec(d, 1.0);
        let mk = |gates| konyok_gdn::GdnDecodeInputs {
            qkv: t(&qkv, [1, ch], &dev),
            window: t(&win, [taps - 1, ch], &dev),
            conv_w: t(&cw, [ch, taps], &dev),
            z: t(&z, [1, nv * d], &dev),
            gates,
            dt_bias: t(&dt, [nv], &dev),
            a: t(&a, [nv], &dev),
            state: t(&st, [nv, d, d], &dev),
            norm_w: t(&nw, [d], &dev),
            l2_eps: eps,
            norm_eps: eps,
            out_hadamard: None,
        };
        let raw = mk(konyok_gdn::DecodeGates::Raw {
            alpha: t(&alpha, [1, nv], &dev),
            beta: t(&beta, [1, nv], &dev),
        });
        let gemv = mk(konyok_gdn::DecodeGates::Gemv(konyok_gdn::GateGemv {
            x: t(&xg, [1, k], &dev),
            w_alpha: words(&wa),
            w_beta: words(&wb),
            dtype: konyok_core::DType::BF16,
            k,
        }));
        for kern in gdn_kernels(caps) {
            let Some((y1, w1, s1, _)) = kern.decode_fused(&sh, &gemv, &c).unwrap() else {
                continue;
            };
            let (y0, w0, s0, _) = kern.decode_fused(&sh, &raw, &c).unwrap().unwrap();
            assert_eq!(host(y1), host(y0), "{}: y", kern.id());
            assert_eq!(host(w1), host(w0), "{}: window", kern.id());
            assert_eq!(host(s1), host(s0), "{}: state", kern.id());
            ran = true;
        }
    }
    eprintln!("gate gemv form ran: {ran}");
}

#[test]
fn decode_fused_out_hadamard_equals_the_hadamard_kernel() {
    let sh = GdnShape {
        d_state: 128,
        n_k_heads: 16,
        n_v_heads: 48,
        d_conv: 4,
    };
    let (d, nk, nv, taps) = (sh.d_state, sh.n_k_heads, sh.n_v_heads, sh.d_conv);
    let ch = sh.conv_channels();
    let n = nv * d;
    let eps = 1e-6f32;
    for (_dev_name, dev, caps) in devices() {
        let c = ctx(caps, NumericsProfile::F32);
        let mut r = Rng::new(123);
        for step in 0..4 {
            let signs: Vec<f32> = (0..n)
                .map(|i| if (i * 7 + step) % 5 < 2 { -1.0 } else { 1.0 })
                .collect();
            let inputs = konyok_gdn::GdnDecodeInputs {
                qkv: t(&r.vec(ch, 1.0), [1, ch], &dev),
                window: t(&r.vec((taps - 1) * ch, 1.0), [taps - 1, ch], &dev),
                conv_w: t(&r.vec(ch * taps, 0.5), [ch, taps], &dev),
                z: t(&r.vec(n, 1.0), [1, n], &dev),
                gates: konyok_gdn::DecodeGates::Raw {
                    alpha: t(&r.vec(nv, 4.0), [1, nv], &dev),
                    beta: t(&r.vec(nv, 4.0), [1, nv], &dev),
                },
                dt_bias: t(&r.vec(nv, 2.0), [nv], &dev),
                a: t(
                    &(0..nv)
                        .map(|_| -(r.f().abs() * 8.0 + 0.05))
                        .collect::<Vec<_>>(),
                    [nv],
                    &dev,
                ),
                state: t(&r.vec(nv * d * d, 0.05), [nv, d, d], &dev),
                norm_w: t(&r.vec(d, 1.0), [d], &dev),
                l2_eps: eps,
                norm_eps: eps,
                out_hadamard: Some(konyok_gdn::GdnOutHadamard {
                    signs: Some(t(&signs, [n], &dev)),
                    block: 1024,
                    perm: Some((d, nk, nv / nk)),
                    slot: 3,
                }),
            };
            for kern in gdn_kernels(caps) {
                let Some((y, _, _, xt)) = kern.decode_fused(&sh, &inputs, &c).unwrap() else {
                    continue;
                };
                let Some(xt) = xt else { continue };
                let want = konyok_ops::tensor::hadamard_fused(
                    &y,
                    Some(&t(&signs, [n], &dev)),
                    1024,
                    Some((d, nk, nv / nk)),
                    false,
                )
                .unwrap()
                .unwrap();
                assert_eq!(host(xt), host(want), "{} step {step}", kern.id());
                eprintln!("{} step {step}: out hadamard identical", kern.id());
            }
        }
    }
}
