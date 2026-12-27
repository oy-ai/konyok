// SPDX-License-Identifier: Apache-2.0

//! T02-q35-attn (`src/f/nrk.rs`): the qwen35 fused q/k norm + rope (+ KV append) of the graph
//! path.
//! * `nrk_pair_*` (CPU, any device): `f::nrk::pair` finds, for every `kv_append` of the tiny
//!   qwen35 graph, the q chain `linear → view → rms_norm → rope → attend` and the k `rope` /
//!   `rms_norm` of the same layer, and declines a pair whose ropes differ.
//! * `nrk_fused_*`: `f::nrk::norm_rope_kv` declines (`Ok(None)`) where the fused kernels do not
//!   run (flex, GgmlCpu); on a CubeCL device (`KONYOK_EXEC_DEVICE=metal:0`, `cpu` with cube-cpu) its q
//!   and k equal two `konyok_attn::rope::norm_rope_heads` launches bit for bit.
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use burn::tensor::{Tensor, TensorData};
use common::*;
use konyok_attn::rope::{FreqConvention, HeadLayout, RopeKind, RopeParams};
use konyok_exec::f::nrk::{Pair, norm_rope_kv, pair};
use konyok_ir::ty::{Graph, NodeId};
use konyok_mdf::resolved::{AttrVal, Val};

fn qwen35() -> Graph {
    let (_, r) = resolved("qwen35", &tiny("qwen35", false));
    let mut g = konyok_ir::build::types(&r).unwrap();
    konyok_ir::build::weights(&mut g, &r).unwrap();
    konyok_ir::build::states(&mut g).unwrap();
    g
}

/// The writer of input `k` of node `n`, if it is an op `op`.
fn writer(g: &Graph, n: NodeId, k: usize, op: &str) -> NodeId {
    let v = g.nodes[n as usize].ins[k];
    let w = g.vals[v as usize].src.unwrap();
    assert_eq!(
        g.nodes[w as usize].op, op,
        "{}: input {k}",
        g.nodes[n as usize].name
    );
    w
}

/// The pair the test expects for `kv`, walked here independently of the lift.
fn expected(g: &Graph, kv: NodeId) -> Pair {
    let ver = g.nodes[kv as usize].outs[0];
    let attend = g
        .nodes
        .iter()
        .position(|n| n.op == "attend" && n.ins.get(1) == Some(&ver))
        .unwrap() as NodeId;
    let q_rope = writer(g, attend, 0, "rope");
    let q_norm = writer(g, q_rope, 0, "rms_norm");
    let q_view = writer(g, q_norm, 0, "view");
    let wq = writer(g, q_view, 0, "linear");
    let k_rope = writer(g, kv, 0, "rope");
    let k_norm = writer(g, k_rope, 0, "rms_norm");
    Pair {
        wq,
        q_view,
        q_norm,
        q_rope,
        attend,
        k_norm,
        k_rope,
        kv_append: kv,
    }
}

fn kv_appends(g: &Graph) -> Vec<NodeId> {
    let kv: Vec<NodeId> = (0..g.nodes.len() as NodeId)
        .filter(|&i| g.nodes[i as usize].op == "kv_append")
        .collect();
    assert!(!kv.is_empty(), "tiny qwen35 has full-attention layers");
    kv
}

#[test]
fn nrk_pair_finds_every_attention_layer() {
    let g = qwen35();
    for kv in kv_appends(&g) {
        let got = pair(&g, kv).unwrap();
        assert_eq!(got, Some(expected(&g, kv)), "{}", g.nodes[kv as usize].name);
    }
    let lin = g.nodes.iter().position(|n| n.op == "linear").unwrap() as NodeId;
    assert_eq!(pair(&g, lin).unwrap(), None);
}

#[test]
fn nrk_pair_declines_ropes_that_differ() {
    let g = qwen35();
    let kv = kv_appends(&g)[0];
    let want = expected(&g, kv);
    let mut h = g.clone();
    let attrs = &mut h.nodes[want.q_rope as usize].attrs.0;
    let theta = attrs.iter_mut().find(|(k, _)| k == "theta").unwrap();
    theta.1 = AttrVal::Val(Val::Float(1234.0));
    assert_eq!(pair(&h, kv).unwrap(), None, "q theta != k theta");
    let mut h = g.clone();
    let ins = &mut h.nodes[want.k_rope as usize].ins;
    ins.truncate(1);
    assert_eq!(
        pair(&h, kv).unwrap(),
        None,
        "q rope has pos, k rope has none"
    );
}

fn t2(rows: usize, cols: usize, seed: u64, d: &burn::tensor::Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(seeded(rows * cols, seed, 1.0), [rows, cols]),
        d,
    )
}

#[test]
fn nrk_fused_declines_off_cube_or_equals_the_single_launches() {
    let (d, _) = dev();
    let (t, hq, hk, hd) = (3usize, 4usize, 2usize, 16usize);
    let rope = RopeParams {
        kind: RopeKind::Neox,
        n_rot: hd,
        theta: 10_000.0,
        freq_scale: 1.0,
    };
    let conv = FreqConvention::for_profile(konyok_ops::NumericsProfile::F32);
    let lq = HeadLayout {
        heads: hq,
        head_dim: hd,
        head_stride: 2 * hd,
        head_off: 0,
    };
    let lk = HeadLayout {
        heads: hk,
        head_dim: hd,
        head_stride: hd,
        head_off: 0,
    };
    let (qg, k) = (t2(t, hq * 2 * hd, 1, &d), t2(t, hk * hd, 2, &d));
    let (wq, wk) = (
        t2(1, hd, 3, &d).reshape([hd]),
        t2(1, hd, 4, &d).reshape([hd]),
    );
    let v = t2(t, hk * hd, 5, &d).reshape([t, hk, hd]);
    let got = norm_rope_kv(
        &rope,
        conv,
        (&qg, lq, &wq),
        (&k, lk, &wk),
        &v,
        0..t,
        5,
        1e-6,
        None,
    )
    .unwrap();
    let single = |x: &Tensor<2>, l, w: &Tensor<1>| {
        konyok_attn::rope::norm_rope_heads(&rope, conv, x, l, 0..t, 5, w, 1e-6).unwrap()
    };
    match got {
        None => assert!(
            !konyok_ops::tensor::use_fused(&d, konyok_ops::tensor::Fusion::Rope),
            "declined on a fused device"
        ),
        Some(f) => {
            assert!(!f.kv_done, "no layer: no append");
            let (sq, sk) = (single(&qg, lq, &wq).unwrap(), single(&k, lk, &wk).unwrap());
            let bits = |x: Tensor<4>| -> Vec<u32> {
                x.into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };
            assert_eq!(bits(f.q), bits(sq), "q");
            assert_eq!(bits(f.k), bits(sk), "k");
        }
    }
}

/// T02-q35-wire (`src/f/attn_nrk.rs`): the merged lift `f_attn_nrk` on `seams::P_ATTN_NRK` is
/// registered, lifted, rank 11 (above the split lifts' 10), lead `wq`. Red until the pattern (O)
/// and the lift land. Accept: `cargo test -p konyok-exec --test nrk -- wire`.
#[test]
fn wire_registers_the_merged_lift() {
    link();
    let k = konyok_ir::KernelRegistry::all()
        .into_iter()
        .find(|k| k.id() == "f_attn_nrk")
        .unwrap_or_else(|| panic!("T02-q35-wire: kernel f_attn_nrk is not registered"));
    assert!(k.decl().lifted, "lifted");
    assert_eq!(k.decl().rank, 11, "rank");
    let split = konyok_ir::KernelRegistry::require("f_attn_gated").unwrap();
    assert!(k.decl().rank > split.decl().rank, "wins over f_attn_gated");
}

/// The kernel id of the step covering each `attend` of `g` in the default tiling (the eager
/// kernels `GraphModel::load` picks from, nothing disabled), for decode and prefill.
fn attend_kernels(g: &Graph) -> Vec<&'static str> {
    use konyok_ir::kernel::{Backend, Numerics, SelectCx};
    use konyok_ir::{CallClass, Kernel, KernelRegistry, SeqBucket, TBucket};
    let ks: Vec<&'static dyn Kernel> = KernelRegistry::all()
        .into_iter()
        .filter(|k| k.decl().backend == Backend::Burn && k.decl().numerics == Numerics::Exact)
        .collect();
    let mut got = Vec::new();
    for t in [TBucket::One, TBucket::Many] {
        let cx = SelectCx {
            g,
            class: CallClass {
                t,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            numerics: Numerics::Exact,
            backend: Backend::Burn,
            caps: None,
        };
        let steps = konyok_plan::fuse::tile(g, &ks, &cx, &Default::default()).unwrap();
        for s in &steps {
            if s.m
                .nodes
                .iter()
                .any(|n| g.nodes[n.id as usize].op == "attend")
            {
                got.push(s.kernel.id());
            }
        }
    }
    got
}

/// T02-q35-wire / T02-q3-wire / DY-nrk: every full-attention block of the tiny qwen35 is one
/// `f_attn_nrk` step, of the tiny qwen3 one `f_attn_nrk_plain` step (not the split
/// `f_attn[_gated]` + `f_attn_kv`), of the tiny dory one `f_ngpt_nrk` step (not `f_ngpt_attn` +
/// `f_ngpt_kv`), and the step covers the block's `kv_append` too.
#[test]
fn wire_tiles_every_attention_block() {
    link();
    for (arch, want) in [
        ("qwen35", "f_attn_nrk"),
        ("qwen3", "f_attn_nrk_plain"),
        ("dory", "f_ngpt_nrk"),
    ] {
        let (_, r) = resolved(arch, &tiny(arch, false));
        let mut g = konyok_ir::build::types(&r).unwrap();
        konyok_ir::build::weights(&mut g, &r).unwrap();
        konyok_ir::build::states(&mut g).unwrap();
        let n_att = g.nodes.iter().filter(|n| n.op == "attend").count();
        let got = attend_kernels(&g);
        assert_eq!(
            got.len(),
            2 * n_att,
            "{arch}: one step per attend and class"
        );
        assert!(got.iter().all(|k| *k == want), "{arch}: {got:?}");
    }
}
