// SPDX-License-Identifier: Apache-2.0

//! K01: `embed` = `Brick::eval` (table lookup, ids clamped), for one lane and for several.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::ty::HostVal;

fn table(v: usize, e: usize) -> N {
    let mut x = n(
        "embed",
        a(&[("vocab", i(v as i64)), ("dim", i(e as i64))]),
        &[1],
    );
    x.w = vec![("table", vec![v as u64, e as u64], seeded(v * e, 3, 1.0))];
    x
}

#[test]
fn rows_of_the_table() {
    check(
        &Case::new(vec![ids(&[3, 0, 7, 3])], vec![table(8, 16)]),
        0.0,
    );
}

#[test]
fn one_token() {
    check(&Case::new(vec![ids(&[5])], vec![table(8, 64)]), 0.0);
}

/// [`table`] with `scale` and `lanes` attributes when given.
fn laned(vocab: usize, dim: usize, scale: Option<f64>, lanes: Option<i64>) -> N {
    let mut node = table(vocab, dim);
    node.attrs.extend(
        [("scale", scale.map(f)), ("lanes", lanes.map(i))]
            .into_iter()
            .filter_map(|(name, value)| Some((name.to_string(), value?))),
    );
    node
}

/// Shape and value bits of the kernel's output and of `Brick::eval` for `tokens`.
fn kernel_and_brick(node: N, tokens: &[u32]) -> [(Vec<usize>, Vec<u32>); 2] {
    let case = Case::new(vec![ids(tokens)], vec![node]);
    let mut built = build(&case);
    let hit = single_match(&built.g, 0);
    let kernel = single("embed", 1);
    let select = konyok_ir::SelectCx {
        g: &built.g,
        class: konyok_ir::CallClass {
            t: konyok_ir::TBucket::Few,
            seqs: konyok_ir::SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        },
        numerics: konyok_ir::kernel::Numerics::Exact,
        backend: konyok_ir::kernel::Backend::Burn,
        caps: None,
    };
    assert!(kernel.guard(&hit, &select), "the guard declines the node");
    run_kernel(&mut built, &case, kernel, &hit);
    let out = built.g.nodes[0].outs[0] as usize;
    let got = built.e.vals[out].as_ref().unwrap().to_host().unwrap();
    let want = host_eval(&mut built, &case, 0).remove(0);
    [got, want].map(|value| match value {
        HostVal::F32 { shape, data } => (shape, data.iter().map(|v| v.to_bits()).collect()),
        other => panic!("embed: not an activation: {other:?}"),
    })
}

#[test]
fn lanes_match_brick() {
    for lanes in [2, 3, 4, 64] {
        for scale in [None, Some(2.5)] {
            for tokens in [&[5][..], &[3, 0, 7, 3]] {
                let [got, want] = kernel_and_brick(laned(8, 48, scale, Some(lanes)), tokens);
                assert_eq!(got.0, [tokens.len(), lanes as usize, 48]);
                assert_eq!(got, want, "lanes {lanes}, scale {scale:?}, ids {tokens:?}");
            }
        }
    }
}

#[test]
fn one_lane_is_the_plain_lookup() {
    for scale in [None, Some(0.125)] {
        let [plain, want] = kernel_and_brick(laned(8, 48, scale, None), &[3, 0, 7, 3]);
        let [one, _] = kernel_and_brick(laned(8, 48, scale, Some(1)), &[3, 0, 7, 3]);
        assert_eq!(plain.0, [4, 48]);
        assert_eq!(plain, want);
        assert_eq!(one, plain);
    }
}

#[test]
fn a_lane_reader_takes_the_rows() {
    let slice = n("adapt", a(&[("kind", w("slice")), ("to", i(16))]), &[2]);
    check(
        &Case::new(
            vec![ids(&[3, 0, 7, 3])],
            vec![laned(8, 48, Some(2.5), Some(4)), slice],
        ),
        0.0,
    );
}
