// SPDX-License-Identifier: Apache-2.0

//! B10 `rope`: reference `konyok_attn::rope::rope_ref` (HF angle convention) per head, at the text
//! position of the row in its sequence or at the row of the `pos` input.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams, rope_ref};

#[test]
fn rope_infer_accepts() {
    ok("rope", " | a T,4,8 | a T,4,8 | ");
    ok(
        "rope",
        "kind=normal n_rot=4 theta=500000 | a T,2,8 | a T,2,8 | ",
    );
    ok(
        "rope",
        "kind=imrope n_rot=8 theta=1e7 sections=2,1,1,0 | a T,4,8 | a T,4,8 | ",
    );
    ok(
        "rope",
        "kind=multi sections=2,2 | a T,4,8; ids T,4 | a T,4,8 | ",
    );
    ok("rope", "kind=neox | a T,1,2; ids T,4 | a T,1,2 | ");
}

#[test]
fn rope_infer_rejects() {
    for (a, i) in [
        ("kind=yarn", "a T,4,8"),
        ("n_rot=3", "a T,4,8"),
        ("n_rot=0", "a T,4,8"),
        ("n_rot=10", "a T,4,8"),
        ("theta=0", "a T,4,8"),
        ("theta=-1", "a T,4,8"),
        ("kind=multi", "a T,4,8"),
        ("kind=multi sections=0,0,0,0", "a T,4,8"),
        ("kind=multi sections=3,2", "a T,4,8"),
        ("kind=multi sections=1,1,1,1,0", "a T,4,8"),
        ("kind=neox sections=1,1", "a T,4,8"),
        ("inverse=1", "a T,4,8"),
        ("", "a T,32"),
        ("", "a T,2,4,8"),
        ("", "a T,4,8; ids T,3"),
        ("", "a T,4,8; ids T"),
        ("", "a T,4,8; a T,4"),
        ("", "ids T,4"),
    ] {
        no("rope", a, i);
    }
}

fn want(p: &RopeParams, x: &[f32], pos: &[[i64; 4]], h: usize, d: usize) -> Vec<f32> {
    let mut y = x.to_vec();
    for (r, head) in y.chunks_mut(d).enumerate() {
        rope_ref(p, FreqConvention::Hf, pos[r / h], head).unwrap();
    }
    y
}

#[test]
fn rope_eval_matches_reference() {
    let (t, h, d) = (5, 2, 8);
    let x = rnd(t * h * d, 39);
    let s = seqs(&[(3, 7), (2, 0)]);
    let text: Vec<[i64; 4]> = [7, 8, 9, 0, 1].iter().map(|&p| [p; 4]).collect();
    let neox = |n_rot, theta| RopeParams {
        kind: RopeKind::Neox,
        n_rot,
        theta,
        freq_scale: 1.0,
    };
    let normal = RopeParams {
        kind: RopeKind::Normal,
        ..neox(4, 500_000.0)
    };
    let imrope = RopeParams {
        kind: RopeKind::Multi {
            sections: [2, 1, 1, 0],
            interleaved: true,
        },
        ..neox(8, 1e7)
    };
    for (a, p) in [
        ("", neox(8, 10_000.0)),
        ("kind=normal n_rot=4 theta=500000", normal),
        ("kind=imrope theta=1e7 sections=2,1,1,0", imrope),
    ] {
        let out = eval("rope", a, &[fv(&[t, h, d], x.clone())], &[], None, &s).unwrap();
        let (shape, y) = f32_of(&out[0]);
        assert_eq!(shape, [t, h, d]);
        close(y, &want(&p, &x, &text, h, d), 1e-6);
    }
    let pos: Vec<[i64; 4]> = (0..t as i64).map(|r| [3, r, 4 - r, 0]).collect();
    let pv = uv(&[t, 4], pos.iter().flatten().map(|&v| v as u32).collect());
    let multi = RopeParams {
        kind: RopeKind::Multi {
            sections: [2, 2, 0, 0],
            interleaved: false,
        },
        ..neox(8, 10_000.0)
    };
    let out = eval(
        "rope",
        "kind=multi sections=2,2",
        &[fv(&[t, h, d], x.clone()), pv],
        &[],
        None,
        &s,
    )
    .unwrap();
    close(f32_of(&out[0]).1, &want(&multi, &x, &pos, h, d), 1e-6);
}

/// Kind `grid` (opset-1 amendment; ggml GGML_ROPE_TYPE_VISION, ds:vision/msl.rs `v_rope`): NeoX
/// pairs (i, i + n_rot/2); pair i with index k inside its section turns by
/// `pos[section] · theta^(−2k / (n_rot/2))`. t 3, h 2, d 8, sections 0,2,2,0, pos (0, r, 2−r, 0).
#[test]
fn rope_grid_matches_ggml_vision() {
    ok(
        "rope",
        "kind=grid sections=0,2,2,0 | a T,2,8; ids T,4 | a T,2,8 | ",
    );
    ok(
        "rope",
        "kind=grid sections=0,16,16 | a T,16,64; pos T,4 | a T,16,64 | ",
    );
    no("rope", "kind=grid sections=0,2,2,0", "a T,2,8");
    no("rope", "kind=grid sections=0,1,2,0", "a T,2,8; ids T,4");
    no("rope", "kind=grid", "a T,2,8; ids T,4");
    no(
        "rope",
        "kind=grid sections=0,2,2,0 inverse=true",
        "a T,2,8; ids T,4",
    );
    let (t, h, d) = (3usize, 2usize, 8usize);
    let x = rnd(t * h * d, 7);
    let pos: Vec<[u32; 4]> = (0..t as u32).map(|r| [0, r, 2 - r, 0]).collect();
    let pv = uv(&[t, 4], pos.iter().flatten().copied().collect());
    let out = eval(
        "rope",
        "kind=grid theta=10000 sections=0,2,2,0",
        &[fv(&[t, h, d], x.clone()), pv],
        &[],
        None,
        &seqs(&[(t, 0)]),
    )
    .unwrap();
    let mut want = x.clone();
    for (r, p) in pos.iter().enumerate() {
        for hd in 0..h {
            let head = &mut want[(r * h + hd) * d..][..d];
            for (j, (stream, k)) in [(1, 0), (1, 1), (2, 0), (2, 1)].into_iter().enumerate() {
                let ang = p[stream] as f32 * 10_000f32.powf(-2.0 * k as f32 / 4.0);
                let (c, s) = (ang.cos(), ang.sin());
                let (x0, x1) = (head[j], head[j + 4]);
                head[j] = x0 * c - x1 * s;
                head[j + 4] = x0 * s + x1 * c;
            }
        }
    }
    close(f32_of(&out[0]).1, &want, 1e-6);
}

/// 3v NV1 / V12-01: kind `grid` delegates to konyok-attn `RopeKind::Grid` (one implementation): every
/// head equals `rope_ref(Grid, Hf)` at its row's positions, also with `off`; qwen3vl's head 72.
#[test]
fn rope_grid_delegates() {
    for (t, h, d, attrs, n_rot, off, theta, sections) in [
        (
            3usize,
            2usize,
            8usize,
            "kind=grid sections=0,2,2,0",
            8usize,
            0usize,
            10_000f32,
            [0u32, 2, 2, 0],
        ),
        (
            4,
            2,
            10,
            "kind=grid n_rot=8 off=2 theta=100 sections=0,2,2,0",
            8,
            2,
            100.0,
            [0, 2, 2, 0],
        ),
        (
            5,
            3,
            72,
            "kind=grid theta=10000 sections=0,18,18,0",
            72,
            0,
            10_000.0,
            [0, 18, 18, 0],
        ),
    ] {
        let x = rnd(t * h * d, 9);
        let pos: Vec<[u32; 4]> = (0..t as u32).map(|r| [0, r / 2, (3 * r) % 5, 0]).collect();
        let pv = uv(&[t, 4], pos.iter().flatten().copied().collect());
        let out = eval(
            "rope",
            attrs,
            &[fv(&[t, h, d], x.clone()), pv],
            &[],
            None,
            &seqs(&[(t, 0)]),
        )
        .unwrap();
        let p = RopeParams {
            kind: RopeKind::Grid { sections },
            n_rot,
            theta,
            freq_scale: 1.0,
        };
        let mut want = x;
        for (i, head) in want.chunks_mut(d).enumerate() {
            let ps = pos[i / h].map(i64::from);
            rope_ref(&p, FreqConvention::Hf, ps, &mut head[off..]).unwrap();
        }
        assert_eq!(f32_of(&out[0]).1, &want[..], "{attrs}");
    }
}
