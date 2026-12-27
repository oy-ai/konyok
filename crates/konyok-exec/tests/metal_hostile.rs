// SPDX-License-Identifier: Apache-2.0

//! W7-11 ( §3.9; ported from `plugins/konyok-model-deepseek41/tests/metal_hostile.rs`
//! at `810d2b01`, the library now assembled from `MslRegistry`, `konyok_exec::plan::lib::assemble`).
//! Kernels fed hostile values (docs/security.md): NaN router logits/bias must never produce an
//! expert id past the bank, all-NaN logits never a token id past the vocabulary, and a token id
//! past the embedding table never a read past it.
#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

use konyok_exec::metal::buf::Buf;
use konyok_exec::metal::ctx::Ctx;
use konyok_exec::metal::enc::Enc;
use konyok_exec::plan::LibFmts;
use konyok_exec::plan::lib::assemble;

fn ctx() -> Ctx {
    std::hint::black_box(konyok_exec::__konyok_plugin_anchor());
    let mut c = Ctx::new().unwrap();
    c.compile(&assemble("ds", &LibFmts::default())).unwrap();
    c
}

fn put_f32(b: &Buf, v: &[f32]) {
    assert!(v.len() * 4 <= b.len);
    // SAFETY: shared buffer of at least v.len() floats; no GPU work is in flight.
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), b.ptr() as *mut f32, v.len()) };
}

fn put_i32(b: &Buf, v: &[i32]) {
    assert!(v.len() * 4 <= b.len);
    // SAFETY: as put_f32.
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), b.ptr() as *mut i32, v.len()) };
}

fn get_i32(b: &Buf, n: usize) -> Vec<i32> {
    b.read_f32(n).iter().map(|f| f.to_bits() as i32).collect()
}

fn fb(x: f32) -> u64 {
    u64::from(x.to_bits())
}

#[test]
fn router_with_nan_scores_picks_valid_experts() {
    let mut c = ctx();
    for (kernel, e, threads) in [
        ("ds_route", 384usize, 32usize),
        ("ds_route", 512, 32),
        ("ds_route_p", 384, 128),
    ] {
        let k = 6usize;
        for (lgv, biasv) in [(f32::NAN, 0.0f32), (0.5, f32::NAN), (f32::NAN, f32::NAN)] {
            let lg = c.shared(e * 4).unwrap();
            let bias = c.shared(e * 4).unwrap();
            let ids = c.shared(k * 4).unwrap();
            let wts = c.shared(k * 4).unwrap();
            put_f32(&lg, &vec![lgv; e]);
            put_f32(&bias, &vec![biasv; e]);
            put_i32(&ids, &vec![-7; k]);
            let p = c.pso(kernel).unwrap();
            let mut enc = Enc::new(&c, 0);
            enc.dispatch(
                "route",
                &p,
                &[&lg, &bias, &ids, &wts],
                &[e as u64, k as u64, 1, fb(1.5)],
                (1, 1, 1),
                threads,
            );
            enc.finish().unwrap();
            let got = get_i32(&ids, k);
            assert!(
                got.iter().all(|&i| (0..e as i32).contains(&i)),
                "{kernel} E={e}: {got:?}"
            );
            let w = wts.read_f32(k);
            assert!(
                w.iter().all(|x| x.is_finite() || x.is_nan()),
                "{kernel}: {w:?}"
            );
        }
    }
}

#[test]
fn argmax_of_nan_row_is_a_valid_token() {
    let mut c = ctx();
    let n = 5000usize;
    let lg = c.shared(n * 4).unwrap();
    let out = c.shared(4).unwrap();
    put_f32(&lg, &vec![f32::NAN; n]);
    let p = c.pso("ds_argmax").unwrap();
    let mut enc = Enc::new(&c, 0);
    enc.dispatch("argmax", &p, &[&lg, &out], &[n as u64], (1, 1, 1), 1024);
    enc.finish().unwrap();
    let t = get_i32(&out, 1)[0];
    assert!((0..n as i32).contains(&t), "{t}");
}

#[test]
fn embedding_ignores_ids_past_the_table() {
    let mut c = ctx();
    let (n, rows) = (256usize, 2usize);
    let rb = n / 32 * 34;
    let mut tab = vec![0u8; rows * rb + 64];
    for r in 0..rows {
        for b in 0..n / 32 {
            let o = r * rb + b * 34;
            tab[o..o + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for q in 0..32 {
                tab[o + 2 + q] = (r + 1) as u8;
            }
        }
    }
    let tb = c.shared(tab.len()).unwrap();
    // SAFETY: shared buffer of tab.len() bytes, no GPU work in flight.
    unsafe { std::ptr::copy_nonoverlapping(tab.as_ptr(), tb.ptr(), tab.len()) };
    let toks = c.shared(3 * 4).unwrap();
    put_i32(&toks, &[1, i32::MAX, -5]);
    let x = c.shared(3 * n * 4).unwrap();
    let p = c.pso("ds_embed").unwrap();
    let mut enc = Enc::new(&c, 0);
    enc.dispatch(
        "embed",
        &p,
        &[&tb, &toks, &x],
        &[n as u64, rb as u64, 1, rows as u64],
        (1, 3, 1),
        256,
    );
    enc.finish().unwrap();
    let v = x.read_f32(3 * n);
    assert!(v[..n].iter().all(|&f| f == 2.0), "row 1");
    assert!(
        v[n..].iter().all(|&f| f == 1.0),
        "out-of-range ids read row 0"
    );
}
