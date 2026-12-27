// SPDX-License-Identifier: Apache-2.0

//! Shared blocks: norms, embedding (dense / quantised, after-lookup transform), gated FFN, sites.
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use half::f16;
use konyok_core::SharedBytes;
use konyok_graph::{
    Embedding, EmbeddingTable, GluActivation, GluFfn, GluProj, HadamardExec, LayerNorm,
    LinearSites, RmsNorm, TransformMemo, check_unique_sites,
};
use konyok_loader::transform::InputTransform;
use konyok_quant::{QWeight, QuantRegistry};

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{x} vs {y}");
    }
}

#[test]
fn norms_match_reference_and_reject_bad_widths() {
    let d = dev();
    let x = vals(3 * 8, 1, 2.0);
    let w = vals(8, 2, 1.0);
    let b = vals(8, 3, 0.5);
    let rms = RmsNorm::new(t1(w.clone(), &d), 1e-6).unwrap();
    let mut want = vec![0.0; 24];
    konyok_ops::reference::rms_norm(&x, &w, 1e-6, &mut want).unwrap();
    close(
        &host(rms.forward(t2(x.clone(), 3, 8, &d)).unwrap()),
        &want,
        1e-5,
    );
    assert!(rms.forward(t2(vals(3 * 7, 1, 1.0), 3, 7, &d)).is_err());
    assert!(RmsNorm::new(t1(vec![], &d), 1e-6).is_err());

    let ln = LayerNorm::new(t1(w.clone(), &d), Some(t1(b.clone(), &d)), 1e-5).unwrap();
    konyok_ops::reference::layer_norm(&x, &w, Some(&b), 1e-5, &mut want).unwrap();
    close(
        &host(ln.forward(t2(x.clone(), 3, 8, &d)).unwrap()),
        &want,
        1e-5,
    );
    assert!(ln.forward(t2(vals(6, 1, 1.0), 2, 3, &d)).is_err());
    assert!(LayerNorm::new(t1(w, &d), Some(t1(vec![0.0; 7], &d)), 1e-5).is_err());
}

fn q8_0_table(rows: usize, cols: usize, v: &[f32]) -> (QWeight, Vec<f32>) {
    let mut bytes = Vec::new();
    let mut decoded = Vec::new();
    for blk in v.chunks(32) {
        let amax = blk.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let dsc = amax / 127.0;
        let id = if dsc == 0.0 { 0.0 } else { 1.0 / dsc };
        let dh = f16::from_f32(dsc);
        bytes.extend(dh.to_le_bytes());
        for x in blk {
            let q = (x * id).round() as i8;
            bytes.push(q as u8);
            decoded.push(f32::from(q) * dh.to_f32());
        }
    }
    let w = QWeight {
        name: "token_embd.weight".into(),
        format: QuantRegistry::get("q8_0").unwrap(),
        rows,
        cols,
        host: SharedBytes::from_vec(bytes),
        device: None,
        ternary: false,
    };
    (w, decoded)
}

#[test]
fn embedding_dense_quant_and_inverse_transform() {
    let d = dev();
    let (vocab, width) = (10, 64);
    let table = vals(vocab * width, 5, 1.0);
    let ids = [3u32, 0, 9, 3];
    let mut f = factory(&d);
    let dense = Embedding::new(
        "tok",
        EmbeddingTable::Dense(t2(table.clone(), vocab, width, &d)),
        None,
        f.hadamard_exec(),
        f.hadamard_matrices(),
        &d,
    )
    .unwrap();
    let got = host(dense.forward(&ids).unwrap());
    let want: Vec<f32> = ids
        .iter()
        .flat_map(|&i| table[i as usize * width..(i as usize + 1) * width].to_vec())
        .collect();
    assert_eq!(got, want);
    assert!(dense.forward(&[10]).is_err());
    assert!(dense.forward(&[]).is_err());

    let (qw, decoded) = q8_0_table(vocab, width, &table);
    let signs: Vec<f32> = vals(width, 6, 1.0).iter().map(|v| v.signum()).collect();
    let inv = InputTransform::InverseHadamardAfterLookup {
        block: 32,
        signs: Some(signs.clone()),
    };
    for exec in [HadamardExec::Host, HadamardExec::Dense] {
        let mut mats = konyok_graph::HadamardMatrices::new(&d);
        let q = Embedding::new(
            "tok",
            EmbeddingTable::Quant(qw.clone()),
            Some(inv.clone()),
            exec,
            &mut mats,
            &d,
        )
        .unwrap();
        let got = host(q.forward(&ids).unwrap());
        let mut want: Vec<f32> = ids
            .iter()
            .flat_map(|&i| decoded[i as usize * width..(i as usize + 1) * width].to_vec())
            .collect();
        konyok_ops::hadamard::fwht_blocks(&mut want, 32).unwrap();
        for row in want.chunks_exact_mut(width) {
            for (v, s) in row.iter_mut().zip(&signs) {
                *v *= s;
            }
        }
        close(&got, &want, 1e-5);
        assert!(q.forward(&[u32::MAX]).is_err());
    }
    let pre = InputTransform::Hadamard {
        block: 32,
        signs: None,
        grouped_perm: None,
    };
    let e = |t| {
        Embedding::new(
            "tok",
            EmbeddingTable::Quant(qw.clone()),
            Some(t),
            HadamardExec::Host,
            &mut konyok_graph::HadamardMatrices::new(&d),
            &d,
        )
    };
    assert!(e(pre).is_err());
    assert!(
        e(InputTransform::InverseHadamardAfterLookup {
            block: 48,
            signs: None
        })
        .is_err()
    );
}

#[test]
fn glu_ffn_separate_equals_fused_and_manual() {
    let d = dev();
    let (dm, hid, tokens) = (16, 24, 3);
    let gw = vals(hid * dm, 1, 0.4);
    let uw = vals(hid * dm, 2, 0.4);
    let dw = vals(dm * hid, 3, 0.4);
    let x = vals(tokens * dm, 4, 1.0);
    let mut f = factory(&d);
    let lin = |f: &mut konyok_graph::LinearFactory, site: &str, r, c, w: &[f32]| {
        f.build(konyok_graph::LinearParts {
            site: site.into(),
            weight: f32_weight(site, r, c, w),
            bias: None,
            input_transform: None,
        })
        .unwrap()
    };
    for act in [
        GluActivation::Silu,
        GluActivation::GeluErf,
        GluActivation::GeluTanh,
    ] {
        let sep = GluFfn::new(
            GluProj::Separate {
                gate: Box::new(lin(&mut f, "ffn.gate", hid, dm, &gw)),
                up: Box::new(lin(&mut f, "ffn.up", hid, dm, &uw)),
            },
            lin(&mut f, "ffn.down", dm, hid, &dw),
            act,
        )
        .unwrap();
        let fused = GluFfn::new(
            GluProj::Fused {
                gate_up: Box::new(lin(
                    &mut f,
                    "ffn.wi",
                    2 * hid,
                    dm,
                    &[gw.clone(), uw.clone()].concat(),
                )),
            },
            lin(&mut f, "ffn.wo", dm, hid, &dw),
            act,
        )
        .unwrap();
        let a = host(
            sep.forward(
                t2(x.clone(), tokens, dm, &d),
                &[],
                &mut TransformMemo::new(),
                0,
            )
            .unwrap(),
        );
        let b = host(
            fused
                .forward(
                    t2(x.clone(), tokens, dm, &d),
                    &[],
                    &mut TransformMemo::new(),
                    0,
                )
                .unwrap(),
        );
        close(&a, &b, 1e-5);
        let actf = |v: f64| match act {
            GluActivation::Silu => v / (1.0 + (-v).exp()),
            GluActivation::GeluErf => 0.5 * v * (1.0 + libm::erf(v / std::f64::consts::SQRT_2)),
            GluActivation::GeluTanh => {
                0.5 * v
                    * (1.0
                        + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh())
            }
        };
        for t in 0..tokens {
            let mut mid = vec![0.0f64; hid];
            for (h, m) in mid.iter_mut().enumerate() {
                let (mut g, mut u) = (0.0f64, 0.0f64);
                for c in 0..dm {
                    g += f64::from(gw[h * dm + c]) * f64::from(x[t * dm + c]);
                    u += f64::from(uw[h * dm + c]) * f64::from(x[t * dm + c]);
                }
                *m = actf(g) * u;
            }
            for o in 0..dm {
                let y: f64 = (0..hid).map(|h| f64::from(dw[o * hid + h]) * mid[h]).sum();
                assert!(
                    (y - f64::from(a[t * dm + o])).abs() < 1e-4,
                    "{act:?}: {y} vs {}",
                    a[t * dm + o]
                );
            }
        }
        let names: Vec<String> = sep.linear_sites().into_iter().map(|s| s.site).collect();
        assert_eq!(names, ["ffn.gate", "ffn.up", "ffn.down"]);
        assert_eq!(fused.linear_site("ffn.wi").unwrap().out_features, 2 * hid);
        assert!(fused.linear_site("nope").is_err());
        check_unique_sites(&sep).unwrap();
        assert!(
            sep.forward(
                t2(vals(tokens * 5, 1, 1.0), tokens, 5, &d),
                &[],
                &mut TransformMemo::new(),
                0
            )
            .is_err()
        );
    }
    let bad = GluFfn::new(
        GluProj::Separate {
            gate: Box::new(lin(&mut f, "g", hid, dm, &gw)),
            up: Box::new(lin(&mut f, "u", hid, dm, &uw)),
        },
        lin(&mut f, "d", dm, hid - 1, &dw[..dm * (hid - 1)]),
        GluActivation::Silu,
    );
    assert!(bad.is_err());
    let odd = GluFfn::new(
        GluProj::Fused {
            gate_up: Box::new(lin(&mut f, "wi", 3, dm, &gw[..3 * dm])),
        },
        lin(&mut f, "wo", dm, 1, &dw[..dm]),
        GluActivation::Silu,
    );
    assert!(odd.is_err());
    let dup = vec![
        lin(&mut f, "same", 2, 2, &[0.0; 4]),
        lin(&mut f, "same", 2, 2, &[0.0; 4]),
    ];
    assert!(check_unique_sites(&dup).is_err());
}
