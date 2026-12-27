// SPDX-License-Identifier: Apache-2.0

//! 3v NV1 / V12-01: `RopeKind::Grid` (ggml GGML_ROPE_TYPE_VISION, konyok-m3v B2): NeoX pairs
//! `(i, i + P)`, `P = n_rot/2`; sections contiguous over the pairs; pair `i` with index `k` inside its
//! section turns by `pos[stream] · theta^(−2k/P)`. Each vision rope is checked against its own
//! oracle, written out: qwen3vl (ggml `ggml_mrope_cache_init` VISION, `rotate_pairs(ne0, n_dims)`),
//! deepseek41v (`ds:vision/msl.rs::v_rope`), gemma4v (two ggml NEOX ropes of half the head, which
//! are `Multi` with one section each, not `Grid`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams, RopePos, cos_sin, rope_ref};

/// `n` values uniform in [-1, 1) from `seed` (xorshift64*).
fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            v as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "at {i}: got {g}, want {w}"
        );
    }
}

fn grid(n_rot: usize, theta: f32, sections: [u32; 4]) -> RopeParams {
    RopeParams {
        kind: RopeKind::Grid { sections },
        n_rot,
        theta,
        freq_scale: 1.0,
    }
}

/// Rotate pair `(a, b)` of `x` by angle `ang`.
fn turn(x: &mut [f32], a: usize, b: usize, c: f32, s: f32) {
    let (x0, x1) = (x[a], x[b]);
    x[a] = x0 * c - x1 * s;
    x[b] = x0 * s + x1 * c;
}

/// The plan's case: t 3, h 2, d 8, sections 0,2,2,0, pos (0, r, 2−r, 0); both conventions.
#[test]
fn grid_matches_ggml_vision() {
    let (t, h, d) = (3usize, 2usize, 8usize);
    let p = grid(d, 10_000.0, [0, 2, 2, 0]);
    let x = rnd(t * h * d, 11);
    for conv in [FreqConvention::Hf, FreqConvention::Ggml] {
        let mut got = x.clone();
        let mut want = x.clone();
        for r in 0..t {
            let pos: RopePos = [0, r as i64, 2 - r as i64, 0];
            let ang = |stream: usize, k: usize| -> f32 {
                let pv = pos[stream] as f32;
                match conv {
                    FreqConvention::Hf => pv * (1.0 / 10_000f32.powf((2 * k) as f32 / 4.0)),
                    FreqConvention::Ggml => {
                        let scale = 10_000f32.powf(-2.0 / 4.0);
                        let mut th = pv;
                        for _ in 0..k {
                            th *= scale;
                        }
                        th
                    }
                }
            };
            let (c, s) = cos_sin(&p, conv, pos).unwrap();
            for (j, (stream, k)) in [(1, 0), (1, 1), (2, 0), (2, 1)].into_iter().enumerate() {
                let a = ang(stream, k);
                assert_eq!(
                    (c[j], s[j]),
                    (a.cos(), a.sin()),
                    "{conv:?} row {r} pair {j}"
                );
            }
            for hd in 0..h {
                let off = (r * h + hd) * d;
                rope_ref(&p, conv, pos, &mut got[off..off + d]).unwrap();
                for (j, (stream, k)) in [(1, 0), (1, 1), (2, 0), (2, 1)].into_iter().enumerate() {
                    let a = ang(stream, k);
                    turn(&mut want[off..off + d], j, j + 4, a.cos(), a.sin());
                }
            }
        }
        assert_eq!(got, want, "{conv:?}");
    }
}

/// qwen3vl (`models/qwen3vl.cpp`): `ggml_rope_multi(.., n_dims = d_head/2, sections {d/4 ×4},
/// GGML_ROPE_TYPE_VISION, theta 10000)` with positions (y, x, y, x) is `Grid` with n_rot = d_head,
/// sections [0, d/4, d/4, 0] and positions (0, y, x, 0), ggml convention. Head 72 (bonsai).
#[test]
fn grid_is_qwen3vl_vision_rope() {
    let d = 72usize;
    let p = grid(d, 10_000.0, [0, 18, 18, 0]);
    let x = rnd(d, 12);
    for (y, xx) in [(0i64, 0i64), (0, 5), (3, 0), (7, 11), (47, 31)] {
        let mut got = x.clone();
        rope_ref(&p, FreqConvention::Ggml, [0, y, xx, 0], &mut got).unwrap();
        let (ne0, n_dims) = (d, d / 2);
        let sections = [d / 4; 4];
        let (sec_w, sec_e) = (
            sections[0] + sections[1],
            sections[0] + sections[1] + sections[2],
        );
        let sect_dims: usize = sections.iter().sum();
        let theta_scale = 10_000f32.powf(-2.0 / n_dims as f32);
        let base = [y as f32, xx as f32, y as f32, xx as f32];
        let mut th = base;
        let mut cache = vec![0f32; ne0];
        for i0 in (0..ne0).step_by(2) {
            let sector = (i0 / 2) % sect_dims;
            if sector == 0 {
                th[0] = base[0];
            } else if sector == sections[0] {
                th[1] = base[1];
            } else if sector == sec_w {
                th[2] = base[2];
            } else if sector == sec_e {
                th[3] = base[3];
            }
            let theta = if sector >= sections[0] && sector < sec_w {
                th[1]
            } else if sector >= sec_w && sector < sec_w + sections[2] {
                th[2]
            } else if sector >= sec_w + sections[2] {
                th[3]
            } else {
                th[0]
            };
            cache[i0] = theta.cos();
            cache[i0 + 1] = theta.sin();
            for v in th.iter_mut() {
                *v *= theta_scale;
            }
        }
        let mut want = x.clone();
        for i in (0..ne0).step_by(2) {
            let ic = i / 2;
            turn(&mut want, ic, ic + n_dims, cache[i], cache[i + 1]);
        }
        assert_eq!(got, want, "pos ({y}, {xx})");
    }
}

/// deepseek41v (`ds:vision/msl.rs::v_rope`, head 64): pair i < 16 turns by row · base^(2·(−1/32)·i),
/// i ≥ 16 by col · base^(2·(−1/32)·(i − 16)); `Grid` sections [0, 16, 16, 0], HF convention.
#[test]
fn grid_is_deepseek41v_v_rope() {
    let d = 64usize;
    let p = grid(d, 10_000.0, [0, 16, 16, 0]);
    let x = rnd(d, 13);
    for (row, col) in [(0i64, 0i64), (1, 2), (13, 0), (25, 40)] {
        let mut got = x.clone();
        rope_ref(&p, FreqConvention::Hf, [0, row, col, 0], &mut got).unwrap();
        let mut want = x.clone();
        for i in 0..32usize {
            let (k, tb) = if i < 16 {
                (i as f32, row as f32)
            } else {
                (i as f32 - 16.0, col as f32)
            };
            let a = tb * 10_000f32.powf(2.0 * (-1.0 / 32.0) * k);
            turn(&mut want, i, i + 32, a.cos(), a.sin());
        }
        close(&got, &want, 2e-6);
    }
}

/// gemma4v (`models/gemma4v.cpp`): two ggml NEOX ropes of n_dims = d/2, θ = 100, x on dims
/// [0, d/2), y on [d/2, d). Each is `Multi` with one section (one frequency ladder over d/2) on its
/// half, ggml convention; `Grid` would restart nothing here but has the ladder of n_rot/2, so it is
/// not this rope.
#[test]
fn multi_halves_are_gemma4v_rope() {
    let d = 72usize;
    let half = d / 2;
    let px = RopeParams {
        kind: RopeKind::Multi {
            sections: [0, 0, (d / 4) as u32, 0],
            interleaved: false,
        },
        n_rot: half,
        theta: 100.0,
        freq_scale: 1.0,
    };
    let py = RopeParams {
        kind: RopeKind::Multi {
            sections: [0, (d / 4) as u32, 0, 0],
            interleaved: false,
        },
        ..px.clone()
    };
    let x = rnd(d, 14);
    for (y, xx) in [(0i64, 0i64), (2, 5), (9, 1)] {
        let pos: RopePos = [0, y, xx, 0];
        let mut got = x.clone();
        rope_ref(&px, FreqConvention::Ggml, pos, &mut got[..half]).unwrap();
        rope_ref(&py, FreqConvention::Ggml, pos, &mut got[half..]).unwrap();
        let mut want = x.clone();
        let theta_scale = 100f32.powf(-2.0 / half as f32);
        for (o, pv) in [(0usize, xx), (half, y)] {
            let mut th = pv as f32;
            for ic in 0..half / 2 {
                turn(&mut want, o + ic, o + ic + half / 2, th.cos(), th.sin());
                th *= theta_scale;
            }
        }
        assert_eq!(got, want, "pos ({y}, {xx})");
        let mut g = x.clone();
        rope_ref(
            &grid(half, 100.0, [0, 0, (d / 4) as u32, 0]),
            FreqConvention::Ggml,
            pos,
            &mut g[..half],
        )
        .unwrap();
        if xx > 0 {
            assert_ne!(&g[..half], &want[..half]);
        }
    }
}

/// `Grid` wants its sections to cover the pairs exactly; the tensor `apply` (pairs as NeoX, the
/// streams of `stream_of_pair`) equals the reference.
#[test]
fn grid_checks_and_apply() {
    let mut y = rnd(8, 15);
    assert!(
        rope_ref(
            &grid(8, 10_000.0, [0, 1, 2, 0]),
            FreqConvention::Hf,
            [0; 4],
            &mut y
        )
        .is_err()
    );
    assert!(
        rope_ref(
            &grid(8, 10_000.0, [0, 0, 0, 0]),
            FreqConvention::Hf,
            [0; 4],
            &mut y
        )
        .is_err()
    );
    let p = grid(8, 10_000.0, [0, 2, 2, 0]);
    assert_eq!(konyok_attn::rope::stream_of_pair(&p.kind, 0), 1);
    assert_eq!(konyok_attn::rope::stream_of_pair(&p.kind, 2), 2);
    let pos: Vec<RopePos> = (0..3).map(|r| [0, r, 2 - r, 0]).collect();
    let data = rnd(2 * 3 * 8, 16);
    let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
    for conv in [FreqConvention::Hf, FreqConvention::Ggml] {
        let x = burn::tensor::Tensor::<4>::from_data(
            burn::tensor::TensorData::new(data.clone(), [1, 2, 3, 8]),
            &dev,
        );
        let got = konyok_ops::tensor::to_host(konyok_attn::rope::apply(&p, conv, x, &pos).unwrap())
            .unwrap();
        let mut want = data.clone();
        for hd in 0..2 {
            for (r, &ps) in pos.iter().enumerate() {
                let off = (hd * 3 + r) * 8;
                rope_ref(&p, conv, ps, &mut want[off..off + 8]).unwrap();
            }
        }
        close(&got, &want, 1e-6);
    }
}
