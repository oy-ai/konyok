// SPDX-License-Identifier: Apache-2.0

//! B16 `hadamard`: `x · signs` along the last dim, then reference
//! `konyok_ops::hadamard::fwht_blocks` (normalised Sylvester FWHT per block).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::hadamard::fwht_blocks;

#[test]
fn hadamard_infer_accepts() {
    ok("hadamard", "block=8 | a T,8 | a T,8 | signs? 8");
    ok("hadamard", "block=4 | a T,2,16 | a T,2,16 | signs? 16");
}

#[test]
fn hadamard_infer_rejects() {
    for (a, i) in [
        ("", "a T,8"),
        ("block=6", "a T,12"),
        ("block=1", "a T,8"),
        ("block=16", "a T,8"),
        ("block=4", "a T,6"),
        ("block=4 perm=1", "a T,8"),
        ("block=4", "ids T"),
        ("block=4", "a T,8; a T,8"),
    ] {
        no("hadamard", a, i);
    }
}

#[test]
fn hadamard_eval_matches_reference() {
    let x = rnd(3 * 16, 62);
    let signs = Wt::f32(
        &[16],
        &rnd(16, 63).iter().map(|v| v.signum()).collect::<Vec<_>>(),
    );
    for (a, block, sg) in [("block=16", 16, None), ("block=4", 4, Some(&signs))] {
        let mut want: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, v)| v * sg.map_or(1.0, |s| s.vals()[i % 16]))
            .collect();
        fwht_blocks(&mut want, block).unwrap();
        let out = run("hadamard", a, &[fv(&[3, 16], x.clone())], &[sg]);
        assert_eq!(out, vec![fv(&[3, 16], want)], "{a}");
    }
}

/// konyok M4-C2: `perm` and `inverse` (the hoisted transforms of `konyok_ir::lower`) equal
/// `InputTransform::apply_reference` row by row.
#[test]
fn hadamard_perm_inverse_match_the_transform() {
    use konyok_loader::transform::InputTransform;
    ok(
        "hadamard",
        "block=4 perm=2,2,4 | a T,16 | a T,16 | signs? 16",
    );
    ok(
        "hadamard",
        "block=4 inverse=true | a T,16 | a T,16 | signs? 16",
    );
    no("hadamard", "block=4 perm=2,2,2", "a T,16");
    no("hadamard", "block=4 perm=4,4", "a T,16");
    no("hadamard", "block=4 perm=2,2,4 inverse=true", "a T,16");
    let x = rnd(3 * 16, 64);
    let sg: Vec<f32> = rnd(16, 65).iter().map(|v| v.signum()).collect();
    let signs = Wt::f32(&[16], &sg);
    let cases = [
        (
            "block=4 perm=2,2,4",
            InputTransform::Hadamard {
                block: 4,
                signs: Some(sg.clone()),
                grouped_perm: Some((2, 2, 4)),
            },
        ),
        (
            "block=8 perm=4,4,1",
            InputTransform::Hadamard {
                block: 8,
                signs: Some(sg.clone()),
                grouped_perm: Some((4, 4, 1)),
            },
        ),
        (
            "block=4 inverse=true",
            InputTransform::InverseHadamardAfterLookup {
                block: 4,
                signs: Some(sg.clone()),
            },
        ),
    ];
    for (a, t) in cases {
        let mut want = x.clone();
        for r in want.as_chunks_mut::<16>().0 {
            t.apply_reference(r).unwrap();
        }
        let out = run("hadamard", a, &[fv(&[3, 16], x.clone())], &[Some(&signs)]);
        let HostVal::F32 { data, .. } = &out[0] else {
            panic!("{a}: not f32");
        };
        for (i, (g, w)) in data.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5 * (1.0 + w.abs()),
                "{a}[{i}]: {g} vs {w}"
            );
        }
    }
}
