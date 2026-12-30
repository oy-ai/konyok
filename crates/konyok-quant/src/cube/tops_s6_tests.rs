// SPDX-License-Identifier: Apache-2.0

//! M4-S6e..h accept tests (konyok-m4 §3.1 S6, `q:tensor_ops.rs`): each `<name>_into` writes,
//! into outputs passed in (pre-filled with NaN / 0xFF bytes), the bits its old function
//! (`prepare_x`, `launch_one`, `plain_gemm`, `plain_gemm_many`) writes, on `metal:0` with
//! hand-written MSL (S6f: with Metal 4 tensor ops). They fail on the stubs (`Err(not_yet)`). Off
//! Metal they return early (not a proof). Run: `cargo test -p konyok-quant --lib --features
//! konyok-backend/metal -- s6_`. Do not edit (O-owned).

use super::*;
use burn::tensor::{Int, Tensor, TensorData};
use burn_cubecl::CubeBackend;
use konyok_backend::burn_cubecl;
use konyok_kernel::Rng;

fn metal() -> Option<cubecl::client::Client> {
    let dev = konyok_backend::open(&"metal:0".parse().unwrap()).ok()?;
    let probe = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
    let client = probe.try_into_primitive::<CubeBackend>().ok()?.client;
    runs_msl(&client).then_some(client)
}

fn f32h(client: &cubecl::client::Client, v: &[f32]) -> Handle {
    client.create_from_slice(bytemuck::cast_slice(v))
}

/// `n` bytes of 0xFF (NaN as f32 and f16).
fn junk(client: &cubecl::client::Client, n: usize) -> Handle {
    client.create_from_slice(&vec![0xFFu8; n])
}

fn read(client: &cubecl::client::Client, h: &Handle) -> Vec<u8> {
    client.read_one(h.clone()).unwrap().to_vec()
}

#[test]
fn s6_e_tops_x() {
    let Some(client) = metal() else { return };
    let mut rng = Rng(65);
    let (tokens, k) = (37usize, 512usize);
    let x = f32h(&client, &rng.activations(tokens * k));
    let n = tokens * k;
    for mode in [
        TopsMode::HiLo,
        TopsMode::Half,
        TopsMode::Int8,
        TopsMode::HalfScaled,
    ] {
        let want = prepare_x(&client, mode, &x, tokens, k).unwrap();
        let (na, ni) = match mode {
            TopsMode::HiLo => (4 * n, 4 * tokens),
            TopsMode::Half => (2 * n, 4),
            TopsMode::HalfScaled => (2 * n, 4 * tokens),
            TopsMode::Int8 => (n.next_multiple_of(4), 4 * tokens),
        };
        let (xa, inv) = (junk(&client, na), junk(&client, ni));
        tops_x_into(&client, mode, &x, [tokens, k], &xa, &inv).unwrap();
        assert!(
            read(&client, &xa) == read(&client, &want.xa),
            "tops_x {mode:?}: xa differs"
        );
        if mode != TopsMode::Half {
            assert!(
                read(&client, &inv) == read(&client, &want.inv),
                "tops_x {mode:?}: inv differs"
            );
        }
    }
}

fn gws<'a>(ws: &'a [Handle], outs: &'a [Handle], rows: &[usize], rb: usize) -> Vec<GemmWeight<'a>> {
    outs.iter()
        .enumerate()
        .map(|(i, o)| GemmWeight {
            w: &ws[i],
            out: o,
            rows: rows[i],
            rb,
        })
        .collect()
}

#[test]
fn s6_f_tops_gemm() {
    let Some(client) = metal() else { return };
    if !has_tensor_ops(&client) {
        eprintln!("no Metal 4 tensor ops: skipped (M5+ runs it)");
        return;
    }
    let mut rng = Rng(66);
    let (k, tokens, group) = (512usize, 77usize, 128u32);
    let rb = k / 128 * 34;
    let weight = |rng: &mut Rng, rows: usize| {
        let mut b = rng.bytes(rows * rb + 8);
        for blk in 0..rows * (k / 128) {
            b[blk * 34..blk * 34 + 2].copy_from_slice(
                &half::f16::from_f32(0.01 + 0.02 * rng.unit().abs()).to_le_bytes(),
            );
        }
        client.create_from_slice(&b)
    };
    let rows = [96usize, 160];
    let ws: Vec<Handle> = rows.iter().map(|&r| weight(&mut rng, r)).collect();
    let x = f32h(&client, &rng.activations(tokens * k));
    for mode in [TopsMode::HalfScaled, TopsMode::HiLo] {
        let xp = prepare_x(&client, mode, &x, tokens, k).unwrap();
        let tile = TopsTile::for_shape(rows[0], k);
        for nw in [1usize, 2] {
            let want: Vec<Handle> = rows[..nw]
                .iter()
                .map(|&r| junk(&client, 4 * tokens * r))
                .collect();
            let got: Vec<Handle> = rows[..nw]
                .iter()
                .map(|&r| junk(&client, 4 * tokens * r))
                .collect();
            launch_one(&client, &xp, tile, &gws(&ws, &want, &rows, rb), group).unwrap();
            let w_new = gws(&ws, &got, &rows, rb);
            tops_gemm_into(&client, &xp, tile, &w_new, group).unwrap();
            for i in 0..nw {
                assert!(
                    read(&client, &got[i]) == read(&client, &want[i]),
                    "tops_gemm {mode:?} {nw} weights: weight {i} differs"
                );
            }
        }
    }
}

/// Plain weights of element type `elem` (0 f32, 1 f16, 2 bf16) as bytes.
fn plain(rng: &mut Rng, elem: u32, n: usize) -> Vec<u8> {
    let v = rng.activations(n);
    match elem {
        0 => bytemuck::cast_slice(&v).to_vec(),
        1 => v
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect(),
        _ => v
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
    }
}

#[test]
fn s6_g_plain_gemm() {
    let Some(client) = metal() else { return };
    let mut rng = Rng(67);
    for (elem, rows, k, tokens) in [
        (0u32, 48usize, 520usize, 37usize),
        (1, 64, 512, 9),
        (2, 33, 1024, 70),
    ] {
        let w = client.create_from_slice(&plain(&mut rng, elem, rows * k));
        let x = f32h(&client, &rng.activations(tokens * k));
        let (want, got) = (
            junk(&client, 4 * rows * tokens),
            junk(&client, 4 * rows * tokens),
        );
        plain_gemm(&client, elem, &w, &x, &want, rows, k, tokens).unwrap();
        plain_gemm_into(&client, elem, &w, &x, &got, rows, k, tokens).unwrap();
        assert!(
            read(&client, &got) == read(&client, &want),
            "plain_gemm e{elem} {rows}x{k} t{tokens}: differs"
        );
    }
}

#[test]
fn s6_h_plain_gemm_many() {
    let Some(client) = metal() else { return };
    let mut rng = Rng(68);
    for (elem, k, tokens) in [(2u32, 520usize, 37usize), (0, 512, 9)] {
        let rows = [48usize, 64, 17];
        let ws: Vec<Handle> = rows
            .iter()
            .map(|&r| client.create_from_slice(&plain(&mut rng, elem, r * k)))
            .collect();
        let x = f32h(&client, &rng.activations(tokens * k));
        let want: Vec<Handle> = rows
            .iter()
            .map(|&r| junk(&client, 4 * r * tokens))
            .collect();
        let got: Vec<Handle> = rows
            .iter()
            .map(|&r| junk(&client, 4 * r * tokens))
            .collect();
        let args = |outs: &[Handle]| -> Vec<(Handle, Handle, usize)> {
            (0..3)
                .map(|i| (ws[i].clone(), outs[i].clone(), rows[i]))
                .collect()
        };
        let (aw, ag) = (args(&want), args(&got));
        plain_gemm_many(
            &client,
            elem,
            &aw.iter().map(|a| (&a.0, &a.1, a.2)).collect::<Vec<_>>(),
            &x,
            k,
            tokens,
        )
        .unwrap();
        plain_gemm_many_into(
            &client,
            elem,
            &ag.iter().map(|a| (&a.0, &a.1, a.2)).collect::<Vec<_>>(),
            &x,
            k,
            tokens,
        )
        .unwrap();
        for i in 0..3 {
            assert!(
                read(&client, &got[i]) == read(&client, &want[i]),
                "plain_gemm_many e{elem} t{tokens}: weight {i} differs"
            );
        }
    }
}
