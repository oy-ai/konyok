// SPDX-License-Identifier: Apache-2.0

//! Attention kernels, masks and RoPE against their oracles (task ops).
//!
//! * every registered [`AttentionKernel`] that can run on a test device and claims the profile
//!   equals `attn_reference` within 1e-5 on random shapes, masks, GQA ratios and q_offsets, dense
//!   and paged (shuffled page tables), and on decode over 8k+ cached tokens;
//! * `attn_ggml_cpu` reproduces llama.cpp-hh's CPU flash attention dumps (all three paths);
//! * RoPE (imrope with distinct section positions, NeoX, normal) == `ggml_rope_multi` / `ggml_rope_ext`
//!   dumps within 1e-6; ModernBERT rotary == HF within 1e-6; masks == HF's mask functions exactly;
//!   attention under HF's sliding-window + padding mask == torch SDPA within 1e-5.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::kernels::{Hhop, assert_close, data, host, rel_err, tensor, test_devices};
use konyok_attn::rope::{self, FreqConvention, RopeKind, RopeParams, RopePos};
use konyok_attn::{AttentionKernel, AttentionRegistry, AttnInputs, AttnParams, MaskSpec, PagedKv};
use konyok_backend::BackendCaps;
use konyok_ops::{KernelCtx, NumericsProfile};

fn ctx(caps: BackendCaps, numerics: NumericsProfile) -> KernelCtx {
    KernelCtx { caps, numerics }
}

/// Kernels that run on a device with `caps` under `numerics` (excluding the reference itself).
fn kernels_for(caps: BackendCaps, numerics: NumericsProfile) -> Vec<&'static dyn AttentionKernel> {
    let c = ctx(caps, numerics);
    AttentionRegistry::all()
        .into_iter()
        .filter(|k| k.id() != "attn_reference")
        .filter(|k| !(k.needs_cubecl() && !caps.cubecl_kernels))
        .filter(|k| k.reproduces(numerics) && k.priority(&c).is_some())
        .filter(|k| !(caps.cubecl_kernels && k.id() == "attn_burn"))
        .collect()
}

struct Case {
    batch: usize,
    params: AttnParams,
    seq_q: usize,
    seq_k: usize,
    q_offset: usize,
    mask: MaskSpec,
}

fn cases() -> Vec<Case> {
    let p = |n_head, n_head_kv, head_dim: usize| AttnParams {
        n_head,
        n_head_kv,
        head_dim,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    vec![
        Case {
            batch: 1,
            params: p(24, 4, 256),
            seq_q: 7,
            seq_k: 40,
            q_offset: 33,
            mask: MaskSpec::causal(),
        },
        Case {
            batch: 2,
            params: p(6, 2, 48),
            seq_q: 1,
            seq_k: 77,
            q_offset: 76,
            mask: MaskSpec::causal(),
        },
        Case {
            batch: 1,
            params: p(4, 4, 64),
            seq_q: 70,
            seq_k: 70,
            q_offset: 0,
            mask: MaskSpec::causal(),
        },
        Case {
            batch: 3,
            params: p(4, 4, 32),
            seq_q: 40,
            seq_k: 40,
            q_offset: 0,
            mask: MaskSpec::modernbert_local(16).with_key_lengths(vec![40, 23, 0]),
        },
        Case {
            batch: 2,
            params: p(8, 1, 16),
            seq_q: 30,
            seq_k: 30,
            q_offset: 0,
            mask: MaskSpec::bidirectional().with_key_lengths(vec![30, 11]),
        },
        Case {
            batch: 1,
            params: p(2, 1, 64),
            seq_q: 5,
            seq_k: 50,
            q_offset: 45,
            mask: MaskSpec {
                causal: true,
                sliding_window: Some(9),
                key_lengths: None,
                until: Vec::new(),
            },
        },
    ]
}

fn inputs(c: &Case, dev: &burn::tensor::Device, seed: u32) -> (AttnInputs, [Vec<f32>; 3]) {
    let d = c.params.head_dim;
    let q = data(c.batch * c.params.n_head * c.seq_q * d, seed, 1.0);
    let k = data(c.batch * c.params.n_head_kv * c.seq_k * d, seed + 1, 1.0);
    let v = data(c.batch * c.params.n_head_kv * c.seq_k * d, seed + 2, 1.0);
    let inp = AttnInputs {
        q: tensor(&q, [c.batch, c.params.n_head, c.seq_q, d], dev),
        k: tensor(&k, [c.batch, c.params.n_head_kv, c.seq_k, d], dev),
        v: tensor(&v, [c.batch, c.params.n_head_kv, c.seq_k, d], dev),
        q_offset: c.q_offset,
    };
    (inp, [q, k, v])
}

fn reference(c: &Case, inp: &AttnInputs) -> Vec<f32> {
    let r = konyok_attn::reference::ReferenceAttention;
    let cx = ctx(BackendCaps::default(), NumericsProfile::F32);
    host(r.forward(&c.params, &c.mask, inp.clone(), &cx).unwrap())
}

/// Scatter one sequence's dense K/V `[n_kv, len, d]` into a pool with a shuffled block table.
fn paged(
    k: &[f32],
    v: &[f32],
    n_kv: usize,
    len: usize,
    d: usize,
    page: usize,
    dev: &burn::tensor::Device,
) -> PagedKv {
    let need = len.div_ceil(page);
    let n_pages = need + 3;
    let mut table: Vec<u32> = (0..need).map(|i| ((i * 7 + 2) % n_pages) as u32).collect();
    if n_pages.is_multiple_of(7) {
        table = (0..need).map(|i| (n_pages - 1 - i) as u32).collect();
    }
    let mut kp = vec![f32::NAN; n_pages * n_kv * page * d];
    let mut vp = kp.clone();
    for h in 0..n_kv {
        for t in 0..len {
            let slot = table[t / page] as usize;
            let dst = ((slot * n_kv + h) * page + t % page) * d;
            let src = (h * len + t) * d;
            kp[dst..dst + d].copy_from_slice(&k[src..src + d]);
            vp[dst..dst + d].copy_from_slice(&v[src..src + d]);
        }
    }
    PagedKv {
        page_tokens: page,
        len,
        block_table: table,
        k_pool: tensor(&kp, [n_pages, n_kv, page, d], dev),
        v_pool: tensor(&vp, [n_pages, n_kv, page, d], dev),
        device_table: None,
    }
}

#[test]
fn every_kernel_matches_the_reference() {
    for (name, dev, caps) in test_devices() {
        for numerics in [
            NumericsProfile::F32,
            NumericsProfile::TorchF32,
            NumericsProfile::GgmlCuda,
        ] {
            let kernels = kernels_for(caps, numerics);
            assert!(
                !kernels.is_empty(),
                "{name}: no attention kernel for {numerics:?}"
            );
            for (ci, c) in cases().iter().enumerate() {
                let (inp, [_, k, v]) = inputs(c, &dev, 10 + ci as u32);
                let want = reference(c, &inp);
                for kern in &kernels {
                    let cx = ctx(caps, numerics);
                    let tag = format!("{name}/{}/{numerics:?}/case {ci}", kern.id());
                    let got = host(kern.forward(&c.params, &c.mask, inp.clone(), &cx).unwrap());
                    let e = rel_err(&got, &want);
                    assert!(e <= 1e-5, "{tag}: {e:e}");
                    if c.batch == 1 {
                        let d = c.params.head_dim;
                        let kv = paged(&k, &v, c.params.n_head_kv, c.seq_k, d, 16, &dev);
                        let got = host(
                            kern.forward_paged(
                                &c.params,
                                &c.mask,
                                inp.q.clone(),
                                &kv,
                                c.q_offset,
                                &cx,
                            )
                            .unwrap(),
                        );
                        let e = rel_err(&got, &want);
                        assert!(e <= 1e-5, "{tag} paged: {e:e}");
                    }
                }
            }
        }
    }
}

#[test]
fn bad_shapes_are_errors_for_every_kernel() {
    for (name, dev, caps) in test_devices() {
        for numerics in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
            let mut all = kernels_for(caps, numerics);
            all.push(&konyok_attn::reference::ReferenceAttention);
            for kern in all {
                let c = &cases()[1];
                let cx = ctx(caps, numerics);
                let (inp, _) = inputs(c, &dev, 3);
                let bad_heads = AttnParams {
                    n_head: 5,
                    ..c.params
                };
                assert!(
                    kern.forward(&bad_heads, &c.mask, inp.clone(), &cx).is_err(),
                    "{name}/{}",
                    kern.id()
                );
                let bad_off = AttnInputs {
                    q_offset: 77,
                    ..inp.clone()
                };
                assert!(
                    kern.forward(&c.params, &c.mask, bad_off, &cx).is_err(),
                    "{name}/{}",
                    kern.id()
                );
                let bad_kv = AttnInputs {
                    v: inp.k.clone().narrow(2, 0, 5),
                    ..inp.clone()
                };
                assert!(
                    kern.forward(&c.params, &c.mask, bad_kv, &cx).is_err(),
                    "{name}/{}",
                    kern.id()
                );
                let kv = paged(
                    &data(2 * 77 * 48, 1, 1.0),
                    &data(2 * 77 * 48, 2, 1.0),
                    2,
                    77,
                    48,
                    16,
                    &dev,
                );
                let short = PagedKv {
                    block_table: kv.block_table[..2].to_vec(),
                    ..kv.clone()
                };
                let q1 = inp.q.clone().narrow(0, 0, 1);
                assert!(
                    kern.forward_paged(&c.params, &c.mask, q1.clone(), &short, 76, &cx)
                        .is_err()
                );
                assert!(
                    kern.forward_paged(&c.params, &c.mask, inp.q.clone(), &kv, 76, &cx)
                        .is_err(),
                    "batch 2 q"
                );
            }
        }
    }
}

#[test]
fn decode_over_8k_cached_tokens() {
    let c = Case {
        batch: 1,
        params: AttnParams {
            n_head: 24,
            n_head_kv: 4,
            head_dim: 256,
            scale: 1.0 / 16.0,
        },
        seq_q: 1,
        seq_k: 8300,
        q_offset: 8299,
        mask: MaskSpec::causal(),
    };
    for (name, dev, caps) in test_devices() {
        let (inp, [q, k, v]) = inputs(&c, &dev, 77);
        let want = reference(&c, &inp);
        assert!(want.iter().any(|&x| x.abs() > 1e-3));
        for kern in kernels_for(caps, NumericsProfile::F32) {
            let cx = ctx(caps, NumericsProfile::F32);
            let got = host(kern.forward(&c.params, &c.mask, inp.clone(), &cx).unwrap());
            assert_close(&format!("{name}/{} 8k dense", kern.id()), &got, &want, 1e-5);
            let kv = paged(&k, &v, 4, 8300, 256, 64, &dev);
            let got = host(
                kern.forward_paged(&c.params, &c.mask, inp.q.clone(), &kv, 8299, &cx)
                    .unwrap(),
            );
            assert_close(&format!("{name}/{} 8k paged", kern.id()), &got, &want, 1e-5);
        }
        let r16 = |x: &[f32]| {
            x.iter()
                .map(|&a| half::f16::from_f32(a).to_f32())
                .collect::<Vec<_>>()
        };
        let shape = konyok_attn::validate_inputs(&c.params, &c.mask, &inp).unwrap();
        let want16 = konyok_attn::reference::attention_host(
            &shape,
            c.params.scale,
            &c.mask,
            &q,
            &r16(&k),
            &r16(&v),
        )
        .unwrap();
        let got = konyok_attn::ggml_cpu::flash_attn_ext_host(
            &shape,
            c.params.scale,
            &c.mask,
            &q,
            &k,
            &v,
            4,
        )
        .unwrap();
        let e = rel_err(&got, &want16);
        assert!(e < 2e-3, "{name} ggml split-KV 8k: {e}");
    }
}

#[test]
fn ggml_cpu_kernel_reproduces_llamacpp_flash_attention() {
    let g = Hhop::load("ggml_ops.bin");
    for (case, threads, tol) in [
        ("fa_one_chunk", 1usize, 1e-6f32),
        ("fa_d256_gqa6", 1, 1e-6),
        ("fa_tiled", 1, 1e-6),
        ("fa_split", 1, 1e-6),
        ("fa_split", 4, 1e-6),
    ] {
        let meta = g.get(&format!("{case}.meta"));
        let (q_off, scale, n_head, n_kv_head) = (
            meta[0] as usize,
            meta[1],
            meta[2] as usize,
            meta[3] as usize,
        );
        let d = *g.dims(&format!("{case}.q")).last().unwrap();
        let n_q = g.get(&format!("{case}.q")).len() / (n_head * d);
        let n_kv = g.get(&format!("{case}.k")).len() / (n_kv_head * d);
        let shape = konyok_attn::AttnShape {
            batch: 1,
            n_head,
            n_head_kv: n_kv_head,
            seq_q: n_q,
            seq_k: n_kv,
            head_dim: d,
            q_offset: q_off,
        };
        let out = konyok_attn::ggml_cpu::flash_attn_ext_host(
            &shape,
            scale,
            &MaskSpec::causal(),
            g.get(&format!("{case}.q")),
            g.get(&format!("{case}.k")),
            g.get(&format!("{case}.v")),
            threads,
        )
        .unwrap();
        let want = g.get(&format!("{case}.out_t{threads}"));
        let mut got = vec![0.0f32; out.len()];
        for h in 0..n_head {
            for i in 0..n_q {
                got[(i * n_head + h) * d..(i * n_head + h + 1) * d]
                    .copy_from_slice(&out[(h * n_q + i) * d..(h * n_q + i + 1) * d]);
            }
        }
        let path = konyok_attn::ggml_cpu::fa_path(n_q, n_kv, d, threads);
        assert_close(&format!("{case} t{threads} ({path:?})"), &got, want, tol);
    }
}

fn rope_rows(
    p: &RopeParams,
    conv: FreqConvention,
    x: &[f32],
    d: usize,
    pos_of_row: impl Fn(usize) -> RopePos,
) -> Vec<f32> {
    let mut y = x.to_vec();
    for (r, row) in y.chunks_exact_mut(d).enumerate() {
        rope::rope_ref(p, conv, pos_of_row(r), row).unwrap();
    }
    y
}

#[test]
fn rope_matches_ggml_rope_multi_and_ext() {
    let g = Hhop::load("ggml_ops.bin");
    let x = g.get("rope.x");
    let p4 = g.get("rope.pos4");
    let p1 = g.get("rope.pos1");
    let (n_tok, n_head, d) = (8usize, 4usize, 256usize);
    let tok = |r: usize| r / n_head;
    let imrope = RopeParams::qwen35(64, 1e7, [11, 11, 10, 0]);
    let distinct = |r: usize| -> RopePos { std::array::from_fn(|s| p4[s * n_tok + tok(r)] as i64) };
    let text = |r: usize| rope::text_pos(p1[tok(r)] as i64);
    let tol = 1e-6;
    let y = rope_rows(&imrope, FreqConvention::Ggml, x, d, distinct);
    assert_close(
        "imrope, distinct section positions",
        &y,
        g.get("rope.imrope.y"),
        tol,
    );
    let y = rope_rows(&imrope, FreqConvention::Ggml, x, d, text);
    assert_close(
        "imrope, text positions",
        &y,
        g.get("rope.imrope_text.y"),
        tol,
    );
    let neox = RopeParams {
        kind: RopeKind::Neox,
        ..imrope.clone()
    };
    let y = rope_rows(&neox, FreqConvention::Ggml, x, d, text);
    assert_close("neox", &y, g.get("rope.neox.y"), tol);
    let normal = RopeParams {
        kind: RopeKind::Normal,
        n_rot: 128,
        theta: 1e4,
        freq_scale: 0.5,
    };
    let y = rope_rows(&normal, FreqConvention::Ggml, x, d, text);
    assert_close("normal", &y, g.get("rope.normal.y"), tol);

    for (name, dev, _) in test_devices() {
        let xt = tensor(x, [n_tok, n_head, d], &dev)
            .swap_dims(0, 1)
            .reshape([1, n_head, n_tok, d]);
        let pos: Vec<RopePos> = (0..n_tok).map(|t| distinct(t * n_head)).collect();
        let yt = rope::apply(&imrope, FreqConvention::Ggml, xt, &pos).unwrap();
        let yt = host(yt.reshape([n_head, n_tok, d]).swap_dims(0, 1));
        assert_close(
            &format!("{name} rope::apply imrope"),
            &yt,
            g.get("rope.imrope.y"),
            tol,
        );
    }
}

#[test]
fn modernbert_rope_and_masks_match_hf() {
    let t = Hhop::load("torch_ops.bin");
    let q = t.get("rope.q");
    let pos = t.get("rope.pos");
    for (lt, theta) in [
        ("full_attention", 160_000.0f32),
        ("sliding_attention", 10_000.0),
    ] {
        let p = RopeParams::modernbert(64, theta);
        let y = rope_rows(&p, FreqConvention::Hf, q, 64, |r| {
            rope::text_pos(pos[r] as i64)
        });
        assert_close(
            &format!("modernbert rope {lt}"),
            &y,
            t.get(&format!("rope.{lt}.y")),
            1e-6,
        );
        for (name, dev, _) in test_devices() {
            let positions: Vec<RopePos> = pos.iter().map(|&v| rope::text_pos(v as i64)).collect();
            let yt = rope::apply(
                &p,
                FreqConvention::Hf,
                tensor(q, [1, 1, 140, 64], &dev),
                &positions,
            )
            .unwrap();
            assert_close(
                &format!("{name} modernbert rope::apply {lt}"),
                &host(yt),
                &y,
                1e-6,
            );
        }
    }

    let lens: Vec<usize> = t.get("mask.lens").iter().map(|&v| v as usize).collect();
    let seq = 140;
    for (which, mask) in [
        (
            "mask.full",
            MaskSpec::bidirectional().with_key_lengths(lens.clone()),
        ),
        (
            "mask.local",
            MaskSpec::modernbert_local(128).with_key_lengths(lens.clone()),
        ),
    ] {
        let hf = t.get(which);
        for b in 0..2 {
            for i in 0..seq {
                for j in 0..seq {
                    let want = hf[(b * seq + i) * seq + j] == 1.0;
                    assert_eq!(mask.allows(b, i, j), want, "{which} b{b} q{i} k{j}");
                }
            }
        }
    }

    let mask = MaskSpec::modernbert_local(128).with_key_lengths(lens);
    let params = AttnParams {
        n_head: 1,
        n_head_kv: 1,
        head_dim: 32,
        scale: 32f32.powf(-0.5),
    };
    for (name, dev, caps) in test_devices() {
        let inp = AttnInputs {
            q: tensor(t.get("sdpa.q"), [2, 1, seq, 32], &dev),
            k: tensor(t.get("sdpa.k"), [2, 1, seq, 32], &dev),
            v: tensor(t.get("sdpa.v"), [2, 1, seq, 32], &dev),
            q_offset: 0,
        };
        let mut all = kernels_for(caps, NumericsProfile::TorchF32);
        all.push(&konyok_attn::reference::ReferenceAttention);
        for kern in all {
            let cx = ctx(caps, NumericsProfile::TorchF32);
            let got = host(kern.forward(&params, &mask, inp.clone(), &cx).unwrap());
            assert_close(
                &format!("{name}/{} vs torch sdpa", kern.id()),
                &got,
                t.get("sdpa.y"),
                1e-5,
            );
        }
    }
}
