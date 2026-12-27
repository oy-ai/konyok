// SPDX-License-Identifier: Apache-2.0

//! K09: `attend` (causal, GQA) = `Brick::eval`, on the cache K08 filled; padded ggml view.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_mdf::resolved::StateTy;

/// `kv_append(k, v)` then `attend(q)` over 2 kv heads of 16, 4 query heads.
fn case(t: usize) -> Case {
    let mut ap = n("kv_append", a(&[]), &[2, 3]);
    ap.state = Some(0);
    let mut at = n("attend", a(&[("mask", w("causal"))]), &[1]);
    at.state = Some(0);
    let mut c = Case::new(
        vec![
            act(&[t, 4, 16], 1),
            act(&[t, 2, 16], 2),
            act(&[t, 2, 16], 3),
        ],
        vec![ap, at],
    );
    c.states = vec![StateTy::Kv {
        heads: 2,
        dim: 16,
        round: None,
    }];
    c
}

use konyok_ops::NumericsProfile;

#[test]
fn causal_gqa() {
    check(&case(6), 1e-5);
}

/// GgmlCpu: the view is padded to 256 keys (`ggml_n_kv`) and the padding must stay invisible; the
/// kernel is ggml's one_chunk flash attention (konyok-attn `ggml_cpu.rs`: seq_q < 64), F16 K/V, Q
/// converted to F16 and the V accumulator kept in F16 (rounded after every key), so it differs from
/// the f32 `Brick::eval` by F16 rounding, not 1e-5: measured worst relative error 3.8e-4 (T 3) and
/// 4.3e-4 (T 6), the rows with one key exactly F16 values; F16 epsilon is 2^-10 ≈ 9.8e-4 and
/// konyok-attn's own bound for this path is ~1e-3 (`ggml_cpu.rs` `every_path_is_close_to_the_reference`,
/// 3e-3). A visible padded key (score 0 against 253 zero rows) would be off by tens of percent.
#[test]
fn ggml_profile_pads_the_view() {
    for t in [3, 6] {
        let mut c = case(t);
        c.profile = NumericsProfile::GgmlCpu;
        check(&c, 2e-3);
    }
}
