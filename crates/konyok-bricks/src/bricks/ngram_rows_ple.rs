// SPDX-License-Identifier: Apache-2.0

//! Task B20b-ngram_rows_ple (T-B): the eval of brick `ngram_rows` for this variant, called by `ngram_rows.rs`
//! (`infer` stays there); accept `cargo test -p konyok-bricks --test b_ngram_rows_ple`. Reference: q:ple.rs:18-40.

use crate::attr::prelude::*;

use super::ngram_rows::{params, run};

/// `ngram_rows::eval` for this variant: same arguments, same results.
#[allow(clippy::needless_range_loop)]
pub fn eval(
    a: &Attrs,
    ins: &[HostVal],
    w: &[Option<HostW<'_>>],
    st: Option<&mut HostState>,
    seqs: &[SeqRows],
) -> Result<Vec<HostVal>> {
    let hp = params(a)?;
    run(&hp, ins, w, st, seqs, |toks, p, out| {
        let ng = hp.n;
        let eos = hp.eos;
        let mut ctx = [0i64; 8];
        ctx[0] = toks[p];
        let mut cut = false;
        for (s, c) in ctx.iter_mut().enumerate().take(ng).skip(1) {
            let t: i64 = if cut || p < s { -1 } else { toks[p - s] };
            cut = cut || t < 0 || t == eos;
            *c = if cut { eos } else { t };
        }
        for n in 2..=ng {
            let mut mixed = (ctx[0] as u64).wrapping_mul(hp.mult[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(hp.mult[j]);
            }
            let base = (n - 2) * hp.heads;
            for g in 0..hp.heads {
                let h = base + g;
                out.push(mixed % hp.primes[h] + hp.offs[h]);
            }
        }
    })
}
