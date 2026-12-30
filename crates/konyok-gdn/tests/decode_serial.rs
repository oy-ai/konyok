// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b R03-g32 part (b): `GdnKernel::decode_fused` for a state dim the 32-lane plane kernel
//! cannot take (`decode_planes` is `None`: `d` not a multiple of 32, or a runtime without 32-lane
//! planes such as the CubeCL CPU) during a persistent decode step (`konyok_ops::graph::persistent()`,
//! what the CUDA graph runner records): the serial path (conv + q/k norm `conv_qkv_into`, the
//! unit-per-row step kernel writing the state in place, gated RMSNorm, the window copied back)
//! equals the composition bit for bit, and the state and window it returns are the input
//! buffers (so the runner's buffer keys stay put and the step records). Own test binary: the
//! persistent flag is process-global.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;

use common::*;
use konyok_gdn::{GdnGates, GdnInputs, GdnShape};
use konyok_ops::NumericsProfile;

#[test]
fn decode_fused_serial() {
    let eps = 1e-6f32;
    let mut ran = 0;
    konyok_ops::graph::set_persistent(true);
    for d in [16usize, 24, 48] {
        let sh = GdnShape {
            d_state: d,
            n_k_heads: 2,
            n_v_heads: 4,
            d_conv: 4,
        };
        let (nk, nv, taps) = (sh.n_k_heads, sh.n_v_heads, sh.d_conv);
        let ch = sh.conv_channels();
        for (dev_name, dev, caps) in devices() {
            if !caps.cubecl_kernels {
                continue;
            }
            let c = ctx(caps, NumericsProfile::F32);
            let mut r = Rng::new(91 + d as u64);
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
            konyok_ops::graph::set_persistent(false);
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
            let step_k = konyok_gdn::GdnRegistry::require("gdn_cube_step_serial").unwrap();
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
            let (want_y, want_s, want_w) = (host(yc), host(s), host(cwin.reshape([taps - 1, ch])));
            konyok_ops::graph::set_persistent(true);
            for k in gdn_kernels(caps) {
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
                let Some((y, w2, s2, _)) = k.decode_fused(&sh, &inputs, &c).unwrap() else {
                    continue;
                };
                ran += 1;
                let id = k.id();
                assert_eq!(host(y), want_y, "{dev_name} {id} d {d}: y");
                assert_eq!(host(s2), want_s, "{dev_name} {id} d {d}: state");
                assert_eq!(host(w2), want_w, "{dev_name} {id} d {d}: window");
                assert_eq!(
                    host(inputs.state.clone()),
                    want_s,
                    "{dev_name} {id} d {d}: state in place"
                );
                assert_eq!(
                    host(inputs.window.clone()),
                    want_w,
                    "{dev_name} {id} d {d}: window in place"
                );
            }
        }
    }
    konyok_ops::graph::set_persistent(false);
    if !devices().iter().any(|(_, _, caps)| caps.cubecl_kernels) {
        eprintln!("skipped: this build has no CubeCL runtime");
        return;
    }
    assert!(
        ran >= 3,
        "R03-g32b: no cube kernel ran the serial persistent decode for every d in {{16, 24, 48}} \
         ({ran} runs; needs `--features konyok-backend/cube-cpu` or `konyok-backend/metal`)"
    );
}
