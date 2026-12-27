// SPDX-License-Identifier: Apache-2.0

//! Acceptance tests for `Linear` (task graph): Hadamard transform vs the explicit dense matrix,
//! memo counting, adapter row segments, shape errors.
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use konyok_graph::{
    AdapterHook, AdapterSegment, HadamardExec, MemoKey, TransformMemo, validate_segments,
};
use konyok_loader::transform::InputTransform;
use std::sync::Arc;

/// Independent f64 construction of the transform matrix `A = H_blocks · S · P` (`T(x) = A x`), from
/// the fork's definitions (llama-graph.cpp `build_lora_mm`, llama-model.cpp rotation set-up).
fn explicit_transform(
    n: usize,
    block: usize,
    signs: &[f32],
    perm: (usize, usize, usize),
) -> Vec<f64> {
    let (hd, nk, rep) = perm;
    let mut src_of = vec![0usize; n];
    for i in 0..hd {
        for k in 0..nk {
            for j in 0..rep {
                src_of[i + hd * (j + rep * k)] = i + hd * (k + nk * j);
            }
        }
    }
    let scale = 1.0 / (block as f64).sqrt();
    let mut a = vec![0.0f64; n * n];
    for r in 0..n {
        let b0 = r / block * block;
        for m in b0..b0 + block {
            let h = if ((r - b0) & (m - b0)).count_ones() % 2 == 1 {
                -scale
            } else {
                scale
            };
            a[r * n + src_of[m]] += h * f64::from(signs[m]);
        }
    }
    a
}

fn check_hadamard(block: usize, n: usize, perm: (usize, usize, usize), exec: HadamardExec) {
    let d = dev();
    let (rows, tokens) = (5, 3);
    let w = vals(rows * n, 7, 1.0 / (n as f32).sqrt());
    let x = vals(tokens * n, 11, 1.0);
    let signs: Vec<f32> = vals(n, 13, 1.0)
        .iter()
        .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
        .collect();
    let bias = vals(rows, 17, 0.1);
    let tr = InputTransform::Hadamard {
        block,
        signs: Some(signs.clone()),
        grouped_perm: Some(perm),
    };
    let mut f = factory(&d).with_hadamard_exec(exec);
    let lin = f
        .build(konyok_graph::LinearParts {
            site: "l".into(),
            weight: f32_weight("l", rows, n, &w),
            bias: Some(t1(bias.clone(), &d)),
            input_transform: Some(tr),
        })
        .unwrap();
    let got = host(
        lin.forward(
            t2(x.clone(), tokens, n, &d),
            &[],
            &mut TransformMemo::new(),
            MemoKey::new(0, "in"),
        )
        .unwrap(),
    );
    let a = explicit_transform(n, block, &signs, perm);
    let mut m = vec![0.0f64; rows * n];
    for r in 0..rows {
        for k in 0..n {
            let wk = f64::from(w[r * n + k]);
            if wk == 0.0 {
                continue;
            }
            for c in 0..n {
                m[r * n + c] += wk * a[k * n + c];
            }
        }
    }
    let mut worst = 0.0f64;
    for t in 0..tokens {
        for r in 0..rows {
            let mut y = f64::from(bias[r]);
            for c in 0..n {
                y += f64::from(x[t * n + c]) * m[r * n + c];
            }
            worst = worst.max((y - f64::from(got[t * rows + r])).abs());
        }
    }
    assert!(worst <= 1e-5, "block {block} {exec:?}: max |Δ| = {worst:e}");
}

#[test]
fn hadamard_linear_equals_explicit_matrix_block_128() {
    for exec in [HadamardExec::Host, HadamardExec::Dense] {
        check_hadamard(128, 512, (32, 2, 8), exec);
    }
}

#[test]
fn hadamard_linear_equals_explicit_matrix_block_1024() {
    for exec in [HadamardExec::Host, HadamardExec::Dense] {
        check_hadamard(1024, 2048, (128, 2, 8), exec);
    }
}

#[test]
fn memo_computes_each_slot_input_once() {
    let d = dev();
    let n = 64;
    let tr = InputTransform::Hadamard {
        block: 32,
        signs: None,
        grouped_perm: None,
    };
    let mut f = factory(&d);
    let q = f
        .build(parts("q", 8, n, 1, None, Some(tr.clone())))
        .unwrap();
    let k = f
        .build(parts("k", 8, n, 2, None, Some(tr.clone())))
        .unwrap();
    let v = f
        .build(parts("v", 8, n, 3, None, Some(tr.clone())))
        .unwrap();
    let plain = f.build(parts("p", 8, n, 4, None, None)).unwrap();
    let other = f
        .build(parts(
            "o",
            8,
            n,
            5,
            None,
            Some(InputTransform::Hadamard {
                block: 64,
                signs: None,
                grouped_perm: None,
            }),
        ))
        .unwrap();
    let x = t2(vals(2 * n, 9, 1.0), 2, n, &d);
    let mut memo = TransformMemo::new();
    let key = MemoKey::new(0, "attn_in");
    let yq = host(q.forward(x.clone(), &[], &mut memo, key).unwrap());
    k.forward(x.clone(), &[], &mut memo, key).unwrap();
    v.forward(x.clone(), &[], &mut memo, key).unwrap();
    plain.forward(x.clone(), &[], &mut memo, key).unwrap();
    assert_eq!(
        memo.computed(),
        1,
        "q, k, v share one transform; plain needs none"
    );
    other.forward(x.clone(), &[], &mut memo, key).unwrap();
    assert_eq!(memo.computed(), 2);
    q.forward(x.clone(), &[], &mut memo, MemoKey::new(1, "attn_in"))
        .unwrap();
    q.forward(x.clone(), &[], &mut memo, MemoKey::new(1, "attn_in"))
        .unwrap();
    assert_eq!(memo.computed(), 3);
    assert_eq!(memo.len(), 3);
    let fresh = host(
        q.forward(x.clone(), &[], &mut TransformMemo::new(), key)
            .unwrap(),
    );
    assert_eq!(yq, fresh);
    let x3 = t2(vals(3 * n, 9, 1.0), 3, n, &d);
    assert!(k.forward(x3, &[], &mut memo, key).is_err());
    memo.clear();
    assert!(memo.is_empty());
    q.forward(x, &[], &mut memo, key).unwrap();
    assert_eq!(memo.computed(), 4);
}

fn adapter(name: &str, site: &str, out: usize, inp: usize, seed: u32) -> Arc<dyn AdapterHook> {
    let d = dev();
    Arc::new(DenseAdapter {
        name: name.into(),
        sites: vec![(site.into(), t2(vals(out * inp, seed, 0.3), out, inp, &d))],
        scale: 0.5,
    })
}

#[test]
fn adapter_segments_touch_only_their_rows_and_match_separate_forwards() {
    let d = dev();
    let (n, out) = (64, 16);
    for tr in [
        None,
        Some(InputTransform::Hadamard {
            block: 32,
            signs: Some(vals(n, 3, 1.0).iter().map(|v| v.signum()).collect()),
            grouped_perm: Some((8, 2, 4)),
        }),
    ] {
        let mut f = factory(&d);
        let lin = f
            .build(parts(
                "site",
                out,
                n,
                21,
                Some(t1(vals(out, 22, 0.2), &d)),
                tr,
            ))
            .unwrap();
        let a = adapter("A", "site", out, n, 31);
        let b = adapter("B", "site", out, n, 32);
        let x = vals(7 * n, 41, 1.0);
        let key = MemoKey::new(0, "x");
        let run = |xs: Vec<f32>, rows: usize, segs: &[AdapterSegment]| {
            host(
                lin.forward(t2(xs, rows, n, &d), segs, &mut TransformMemo::new(), key)
                    .unwrap(),
            )
        };
        let mixed = run(
            x.clone(),
            7,
            &[
                AdapterSegment::new(0..2, a.clone()),
                AdapterSegment::new(5..7, b.clone()),
            ],
        );
        let sep_a = run(x[..2 * n].to_vec(), 2, &[AdapterSegment::all(2, a.clone())]);
        let sep_base = run(x[2 * n..5 * n].to_vec(), 3, &[]);
        let sep_b = run(x[5 * n..].to_vec(), 2, &[AdapterSegment::all(2, b.clone())]);
        let want: Vec<f32> = [sep_a, sep_base.clone(), sep_b].concat();
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&mixed),
            bits(&want),
            "mixed batch != separate forwards"
        );
        let base_all = run(x.clone(), 7, &[]);
        assert_eq!(bits(&base_all[2 * out..5 * out]), bits(&sep_base));
        assert_ne!(bits(&base_all[..2 * out]), bits(&mixed[..2 * out]));
        assert_ne!(bits(&base_all[5 * out..]), bits(&mixed[5 * out..]));
        let c = adapter("C", "elsewhere", out, n, 33);
        assert_eq!(
            bits(&run(x.clone(), 7, &[AdapterSegment::all(7, c)])),
            bits(&base_all)
        );
    }
}

#[test]
fn bad_shapes_and_segments_are_errors_not_panics() {
    let d = dev();
    let (n, out) = (32, 8);
    let mut f = factory(&d);
    let lin = f.build(parts("s", out, n, 1, None, None)).unwrap();
    let key = MemoKey::new(0, "x");
    let mut memo = TransformMemo::new();
    let a = adapter("A", "s", out, n, 2);
    let x = || t2(vals(4 * n, 3, 1.0), 4, n, &d);
    assert!(
        lin.forward(t2(vals(4 * 31, 3, 1.0), 4, 31, &d), &[], &mut memo, key)
            .is_err()
    );
    assert!(
        lin.forward(x(), &[AdapterSegment::new(2..5, a.clone())], &mut memo, key)
            .is_err()
    );
    assert!(
        lin.forward(
            x(),
            &[AdapterSegment::new(9..12, a.clone())],
            &mut memo,
            key
        )
        .is_err()
    );
    #[allow(clippy::reversed_empty_ranges)]
    let reversed = AdapterSegment::new(3..1, a.clone());
    assert!(lin.forward(x(), &[reversed], &mut memo, key).is_err());
    let overlap = [
        AdapterSegment::new(0..3, a.clone()),
        AdapterSegment::new(2..4, a.clone()),
    ];
    assert!(lin.forward(x(), &overlap, &mut memo, key).is_err());
    assert!(validate_segments(&overlap, 4).is_err());
    assert!(
        lin.forward(x(), &[AdapterSegment::new(4..4, a.clone())], &mut memo, key)
            .is_ok()
    );
    let wrong = adapter("W", "s", out + 1, n, 4);
    assert!(
        lin.forward(x(), &[AdapterSegment::all(4, wrong)], &mut memo, key)
            .is_err()
    );
    assert!(
        f.build(parts(
            "b",
            out,
            n,
            1,
            Some(t1(vec![0.0; out + 1], &d)),
            None
        ))
        .is_err()
    );
    let bad_block = InputTransform::Hadamard {
        block: 64,
        signs: None,
        grouped_perm: None,
    };
    assert!(
        f.build(parts("t", out, n, 1, None, Some(bad_block)))
            .is_err()
    );
    let bad_signs = InputTransform::Hadamard {
        block: 16,
        signs: Some(vec![1.0; n - 1]),
        grouped_perm: None,
    };
    assert!(
        f.build(parts("t", out, n, 1, None, Some(bad_signs)))
            .is_err()
    );
    let bad_perm = InputTransform::Hadamard {
        block: 16,
        signs: None,
        grouped_perm: Some((4, 4, 3)),
    };
    assert!(
        f.build(parts("t", out, n, 1, None, Some(bad_perm)))
            .is_err()
    );
    let lookup = InputTransform::InverseHadamardAfterLookup {
        block: 16,
        signs: None,
    };
    assert!(f.build(parts("t", out, n, 1, None, Some(lookup))).is_err());
    let mut empty = parts("e", out, n, 1, None, None);
    empty.weight.rows = 0;
    assert!(f.build(empty).is_err());
}

#[test]
fn segments_for_batch_follow_sequence_order() {
    use konyok_graph::{ForwardBatch, SeqChunk, segments_for_batch};
    let a = adapter("A", "s", 1, 1, 1);
    let b = adapter("B", "s", 1, 1, 2);
    let seq = |n: usize, h: Option<Arc<dyn AdapterHook>>| SeqChunk {
        tokens: vec![0; n],
        pos0: 0,
        all_logits: false,
        adapter: h,
        media: Vec::new(),
    };
    let batch = ForwardBatch {
        seqs: vec![
            seq(2, Some(a.clone())),
            seq(1, Some(a.clone())),
            seq(3, None),
            seq(0, Some(b.clone())),
            seq(2, Some(b.clone())),
            seq(1, Some(a.clone())),
        ],
    };
    let segs = segments_for_batch(&batch);
    let got: Vec<_> = segs
        .iter()
        .map(|s| (s.rows.clone(), s.hook.id().to_string()))
        .collect();
    assert_eq!(
        got,
        vec![
            (0..3, "A".to_string()),
            (6..8, "B".to_string()),
            (8..9, "A".to_string())
        ]
    );
    assert!(validate_segments(&segs, 9).is_ok());
}
