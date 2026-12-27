// SPDX-License-Identifier: Apache-2.0

//! Task F-q-05 (H;  §3.6; stub from S-q-1): the PLE rows of one token on the
//! host, `PleTable::embed` with `rows_of` of `plugins/konyok-model-qwen4exp/src/ple.rs` (`18–67` at
//! `4c1df10`, `@m 18–259`; the in-memory table only: the streamed row cache is M7, plan Q2): the
//! `ple_heads` table rows of the token at `p` (n-gram hash, EOS cut), each dequantised
//! (`konyok_quant`, as the plugin's `quant::dequant_row`) into its `ple_dim` slice of `out [n_embd]`.
//!
//! Replace the `not_yet` body; `hp.<f>` are the `Hparams` names (`mk/q.rs` [`Hp`]), `table` is the
//! whole `per_layer_token_embd` tensor (`w`: its type `ty`, row bytes `rb`). Accept: `cargo test
//! -p konyok-exec --test mk_q_ple_host` (against `konyok_model_qwen4exp::ple` on the tiny table of the
//! test).

use super::q::Hp;
use crate::plan::cx::Wt;
use konyok_core::{GgmlType, Result};

/// `PleTable::embed`: the PLE input row of the token at `p` of `toks` into `out`.
pub(crate) fn embed(
    hp: &Hp,
    w: &Wt,
    table: &[u8],
    toks: &[i32],
    p: usize,
    out: &mut [f32],
) -> Result<()> {
    let mut rows = Vec::with_capacity(hp.ple_heads());
    rows_of(hp, toks, p, &mut rows);
    let fmt = konyok_quant::format_for_ggml(GgmlType(w.ty))?;
    let (rb, dim) = (w.rb, hp.ple_dim);
    for (h, &r) in rows.iter().enumerate() {
        let r = r as usize;
        let v = konyok_quant::decode_row(fmt, &table[r * rb..(r + 1) * rb], dim)?;
        out[h * dim..(h + 1) * dim].copy_from_slice(&v);
    }
    Ok(())
}

/// `ple.rs:18–44` (`@m`, the cited second range; the 4c1df10 index loop of the same code is
/// `needless_range_loop`): the table rows of the token at `p` (`ple_heads` of them, head order).
fn rows_of(hp: &Hp, toks: &[i32], p: usize, out: &mut Vec<u32>) {
    let context = context_of(hp, toks, p);
    let token = i64::from(toks[p]) as u64;
    for grams in 2..=hp.ple_ngram {
        let mixed = token.wrapping_mul(hp.ple_mult[0]) ^ context_hash(hp, &context, grams);
        let heads = (grams - 2) * hp.ple_per_gram..(grams - 1) * hp.ple_per_gram;
        out.extend(heads.map(|head| (mixed % hp.ple_vocab[head] + hp.ple_off[head]) as u32));
    }
}

/// The tokens before the one at `p` that its n-grams reach, nearest first (from index 1): the EOS id
/// from the first EOS or missing token on.
pub(crate) fn context_of(hp: &Hp, tokens: &[i32], p: usize) -> [i64; 8] {
    let eos = hp.ple_eos;
    let mut context = [0i64; 8];
    let mut cut = false;
    for (back, value) in context.iter_mut().enumerate().take(hp.ple_ngram).skip(1) {
        let token = p.checked_sub(back).map_or(-1, |at| i64::from(tokens[at]));
        cut = cut || token < 0 || token == eos;
        *value = if cut { eos } else { token };
    }
    context
}

/// The part of the `grams`-gram hash that `context` ([`context_of`]) gives; the hash is the token's
/// own product with the first multiplier XOR this.
pub(crate) fn context_hash(hp: &Hp, context: &[i64; 8], grams: usize) -> u64 {
    context[1..grams]
        .iter()
        .zip(&hp.ple_mult[1..grams])
        .fold(0, |hash, (&token, &multiplier)| {
            hash ^ (token as u64).wrapping_mul(multiplier)
        })
}

/// F-q-05 accept: `cargo test -p konyok-exec --lib mk::q_ple_host` (against the frozen `rows_of` and
/// `dequant_row` of the retired plugin on a tiny Q8_0 table).
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::plan::cx::B;
    use konyok_ir::kernel::{BufId, BufRef};
    /// Frozen host oracle of the retired qwen4exp plugin: the PLE hyper-parameters, `ple::rows_of`
    /// and the Q8_0 `dequant_row` (bit-exact with ggml's `dequantize_row_q8_0`).
    struct Hparams {
        ple_ngram: usize,
        ple_per_gram: usize,
        ple_eos: i64,
        ple_mult: Vec<u64>,
        ple_off: Vec<u64>,
        ple_vocab: Vec<u64>,
    }

    fn rows_of(hp: &Hparams, toks: &[i32], p: usize, out: &mut Vec<u32>) {
        let ng = hp.ple_ngram;
        let eos = hp.ple_eos;
        let mut ctx = [0i64; 8];
        ctx[0] = i64::from(toks[p]);
        let mut cut = false;
        for (s, c) in ctx.iter_mut().enumerate().take(ng).skip(1) {
            let t: i64 = if cut || p < s {
                -1
            } else {
                i64::from(toks[p - s])
            };
            cut = cut || t < 0 || t == eos;
            *c = if cut { eos } else { t };
        }
        for n in 2..=ng {
            let mut mixed = (ctx[0] as u64).wrapping_mul(hp.ple_mult[0]);
            for (c, m) in ctx[1..n].iter().zip(&hp.ple_mult[1..n]) {
                mixed ^= (*c as u64).wrapping_mul(*m);
            }
            let base = (n - 2) * hp.ple_per_gram;
            for g in 0..hp.ple_per_gram {
                let h = base + g;
                out.push((mixed % hp.ple_vocab[h] + hp.ple_off[h]) as u32);
            }
        }
    }

    mod pq {
        pub const Q8_0: u32 = 8;

        pub fn dequant_row(ty: u32, b: &[u8], y: &mut [f32]) {
            assert_eq!(ty, Q8_0);
            for (i, o) in y.chunks_mut(32).enumerate() {
                let x = &b[34 * i..34 * i + 34];
                let d = half::f16::from_le_bytes([x[0], x[1]]).to_f32();
                for j in 0..32 {
                    o[j] = f32::from(x[2 + j] as i8) * d;
                }
            }
        }
    }

    fn hps() -> (Hp, Hparams) {
        let (mult, off, vocab) = (
            vec![1, 1_000_003, 998_244_353],
            vec![0, 11, 23, 37],
            vec![11, 12, 14, 13],
        );
        let hp = Hp {
            n_embd: 4 * 32,
            ple_ngram: 3,
            ple_per_gram: 2,
            ple_dim: 32,
            ple_eos: 2,
            ple_mult: mult.clone(),
            ple_off: off.clone(),
            ple_vocab: vocab.clone(),
            ..Hp::default()
        };
        let old = Hparams {
            ple_ngram: 3,
            ple_per_gram: 2,
            ple_eos: 2,
            ple_mult: mult,
            ple_off: off,
            ple_vocab: vocab,
        };
        (hp, old)
    }

    #[test]
    fn rows_of_each_token() {
        let (hp, old) = hps();
        let rows = 50;
        let table: Vec<u8> = (0..rows * 34).map(|i| (i * 31 % 251) as u8).collect();
        let w = Wt {
            buf: B(BufRef {
                id: BufId::W(0),
                off: 0,
                len: table.len() as u64,
            }),
            fmt: None,
            ty: pq::Q8_0,
            k: 32,
            rows,
            n_expert: 1,
            rb: 34,
        };
        let toks = [5, 9, 2, 7, 7, 1];
        for p in 0..toks.len() {
            let mut got = vec![0f32; hp.n_embd];
            embed(&hp, &w, &table, &toks, p, &mut got).unwrap();
            let mut ids = Vec::new();
            rows_of(&old, &toks, p, &mut ids);
            let mut want = vec![0f32; hp.n_embd];
            for (h, &r) in ids.iter().enumerate() {
                let r = r as usize;
                pq::dequant_row(
                    pq::Q8_0,
                    &table[r * 34..(r + 1) * 34],
                    &mut want[h * 32..(h + 1) * 32],
                );
            }
            let b = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            assert_eq!(b(&got), b(&want), "token {p}");
        }
    }
}
