// SPDX-License-Identifier: Apache-2.0

//! K07: `rope` = `Brick::eval` (normal, neox, multi; two sequences at their positions).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ir::ty::{HostVal, SeqRows};
use konyok_ir::{Dim, VKind, VTy};
use konyok_mdf::resolved::AttrVal;
use konyok_ops::NumericsProfile;

fn rope(kind: &str, n_rot: i64) -> N {
    let mut attrs = vec![
        ("kind", w(kind)),
        ("n_rot", i(n_rot)),
        ("theta", f(10000.0)),
    ];
    if kind == "multi" {
        attrs.push(("sections", ints(&[4, 2, 2, 0])));
    }
    n("rope", a(&attrs), &[1])
}

#[test]
fn kinds_and_profiles() {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for (kind, n_rot) in [("normal", 32), ("neox", 32), ("multi", 16)] {
            let mut c = Case::new(vec![act(&[5, 2, 32], 1)], vec![rope(kind, n_rot)]);
            c.profile = p;
            check(&c, 1e-5);
        }
    }
}

#[test]
fn positions_per_sequence() {
    let mut c = Case::new(vec![act(&[4, 2, 32], 2)], vec![rope("neox", 32)]);
    c.seqs = vec![
        SeqRows {
            rows: 0..3,
            pos0: 0,
            slot: 0,
            shift: 0,
        },
        SeqRows {
            rows: 3..4,
            pos0: 9,
            slot: 1,
            shift: 0,
        },
    ];
    check(&c, 1e-5);
}

/// V12-06: `rope` with a pos input (`ids[T,4]` rows) = `Brick::eval`: neox / normal at given
/// positions, multi (contiguous) / imrope on mixed streams, `off`, and kind `grid` (konyok-attn
/// `RopeKind::Grid`: deepseek41v D 64 sections [0,16,16,0], qwen3vl D 72 [0,18,18,0]) on both
/// profiles.
#[test]
fn pos_input_kinds_off_and_grid() {
    let pos = |t: usize| -> HostVal {
        HostVal::U32 {
            shape: vec![t, 4],
            data: (0..t as u32)
                .flat_map(|r| [r + 3, r / 2, r % 3 + 1, 2])
                .collect(),
        }
    };
    let cases: Vec<(Vec<(&str, AttrVal)>, usize)> = vec![
        (vec![("kind", w("neox"))], 32),
        (vec![("kind", w("normal")), ("n_rot", i(16))], 32),
        (
            vec![
                ("kind", w("multi")),
                ("n_rot", i(16)),
                ("sections", ints(&[4, 2, 2, 0])),
            ],
            32,
        ),
        (
            vec![
                ("kind", w("imrope")),
                ("n_rot", i(16)),
                ("sections", ints(&[3, 3, 2, 0])),
            ],
            32,
        ),
        (
            vec![("kind", w("neox")), ("n_rot", i(8)), ("off", i(16))],
            32,
        ),
        (
            vec![
                ("kind", w("grid")),
                ("theta", f(10000.0)),
                ("sections", ints(&[0, 16, 16, 0])),
            ],
            64,
        ),
        (
            vec![("kind", w("grid")), ("sections", ints(&[0, 18, 18, 0]))],
            72,
        ),
        (
            vec![
                ("kind", w("grid")),
                ("n_rot", i(32)),
                ("off", i(8)),
                ("sections", ints(&[0, 8, 8, 0])),
            ],
            48,
        ),
    ];
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for (attrs, d) in &cases {
            let mut c = Case::new(
                vec![act(&[5, 2, *d], 3), pos(5)],
                vec![n("rope", a(attrs), &[1, 2])],
            );
            c.tys[1] = Some(VTy::new(VKind::Ids, &[Dim::T, Dim::C(4)]));
            c.seqs = vec![
                SeqRows {
                    rows: 0..3,
                    pos0: 0,
                    slot: 0,
                    shift: 0,
                },
                SeqRows {
                    rows: 3..5,
                    pos0: 7,
                    slot: 1,
                    shift: 0,
                },
            ];
            c.profile = p;
            check(&c, 1e-4);
        }
    }
}

/// KX-rope: `multi` (contiguous sections, the brick) and `imrope` (interleaved, qwen35) at text
/// positions, both = `Brick::eval`, on both profiles and two sequences.
#[test]
fn multi_and_imrope_match_the_brick() {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for kind in ["multi", "imrope"] {
            let mut c = Case::new(vec![act(&[4, 2, 32], 5)], vec![rope(kind, 16)]);
            if let Some(nd) = c.nodes.first_mut() {
                nd.attrs.retain(|(k, _)| k != "sections");
                nd.attrs.push(("sections".into(), ints(&[3, 3, 2, 0])));
            }
            c.seqs = vec![
                SeqRows {
                    rows: 0..3,
                    pos0: 2,
                    slot: 0,
                    shift: 0,
                },
                SeqRows {
                    rows: 3..4,
                    pos0: 11,
                    slot: 1,
                    shift: 0,
                },
            ];
            c.profile = p;
            check(&c, 1e-5);
        }
    }
}
