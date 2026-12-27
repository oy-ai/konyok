// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C2: accept test of M4-E07 (`konyok_ir::lower::hoist_transforms`). Local stand-ins for
//! `embed`, `linear` and `hadamard` (konyok-ir cannot link konyok-bricks): only their types matter here.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::{bw, fnode, resolved, via};
use konyok_core::{Error, Plugin, Result};
use konyok_ir::lower::hoist_transforms;
use konyok_ir::ty::{Attrs, HostState, HostVal, HostW, SeqRows, Sig, WTy};
use konyok_ir::{Brick, BrickRegistry, Dim, Graph, VKind, VTy};
use konyok_loader::transform::InputTransform;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::{AttrVal, Val};
use konyok_mdf::schema::Adapter;
use std::collections::BTreeMap;

#[derive(Debug)]
struct L(&'static str);

impl Plugin for L {
    fn id(&self) -> &'static str {
        self.0
    }
}

const W: u32 = 16;

fn act() -> VTy {
    VTy::new(VKind::Act, &[Dim::T, Dim::C(W)])
}

impl Brick for L {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let slot = |slot, shape: &[u64], optional| WTy {
            slot,
            shape: shape.to_vec(),
            optional,
        };
        let (outs, weights) = match (self.0, ins) {
            ("embed", [x]) if x.kind == VKind::Ids => {
                (vec![act()], vec![slot("table", &[64, u64::from(W)], false)])
            }
            ("linear", [x]) if *x == act() => (
                vec![act()],
                vec![slot("w", &[u64::from(W), u64::from(W)], false)],
            ),
            ("hadamard", [x]) if *x == act() => {
                if a.get("block").is_none() {
                    return Err(Error::Format("hadamard: block".into()));
                }
                (vec![act()], vec![slot("signs", &[u64::from(W)], true)])
            }
            _ => return Err(Error::Format(format!("{}: bad inputs", self.0))),
        };
        Ok(Sig {
            outs,
            weights,
            state: None,
        })
    }

    fn eval(
        &self,
        _a: &Attrs,
        _ins: &[HostVal],
        _w: &[Option<HostW<'_>>],
        _st: Option<&mut HostState>,
        _seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        Err(Error::Unsupported("types only".into()))
    }
}

konyok_core::register!(BrickRegistry, L("embed"));
konyok_core::register!(BrickRegistry, L("linear"));
konyok_core::register!(BrickRegistry, L("hadamard"));

/// `via: transform` binds only a registered transform id (`build::weights`).
#[derive(Debug)]
struct T;

impl Plugin for T {
    fn id(&self) -> &'static str {
        "prism_hadamard"
    }
}

impl konyok_loader::transform::WeightTransform for T {
    fn detect(&self, _meta: &konyok_loader::source::Metadata) -> bool {
        false
    }
    fn plan(
        &self,
        _source: &dyn konyok_loader::source::WeightSource,
    ) -> Result<BTreeMap<String, InputTransform>> {
        Ok(BTreeMap::new())
    }
}

konyok_core::register!(konyok_loader::transform::TransformRegistry, T);

/// tokens → embed(tok) → x1; q = linear(x1), k = linear(x1), o = linear(q); head = linear(o).
/// Weights: tok.table, q.w, k.w, o.w, head.w (files `<site>.weight`).
fn model(tf: &[&str]) -> Resolved {
    let nodes = vec![
        fnode("tok", "embed", None, &[0], &[("x", 1)], &[]),
        fnode("q", "linear", Some(0), &[1], &[("q", 2)], &[]),
        fnode("k", "linear", Some(0), &[1], &[("k", 3)], &[]),
        fnode("o", "linear", Some(0), &[2], &[("o", 4)], &[]),
        fnode("head", "linear", None, &[4], &[("logits", 5)], &[]),
    ];
    let ws = [
        ("tok", "table", 64),
        ("q", "w", W),
        ("k", "w", W),
        ("o", "w", W),
        ("head", "w", W),
    ]
    .iter()
    .enumerate()
    .map(|(i, &(site, slot, rows))| {
        let b = bw(i, slot, site, &[u64::from(rows), u64::from(W)]);
        if tf.contains(&site) {
            via(b, vec![Adapter::Transform("prism_hadamard".into())])
        } else {
            b
        }
    })
    .collect();
    resolved(nodes, ws, vec![])
}

fn graph(r: &Resolved) -> Graph {
    let mut g = konyok_ir::build::types(r).unwrap();
    konyok_ir::build::weights(&mut g, r).unwrap();
    g
}

fn had(block: usize, perm: Option<(usize, usize, usize)>) -> InputTransform {
    InputTransform::Hadamard {
        block,
        signs: Some(vec![1.0; W as usize]),
        grouped_perm: perm,
    }
}

fn int(a: &Attrs, k: &str) -> Option<i64> {
    match a.get(k) {
        Some(AttrVal::Val(Val::Int(v))) => Some(*v),
        _ => None,
    }
}

fn ops(g: &Graph) -> Vec<String> {
    g.nodes
        .iter()
        .map(|n| format!("{}:{}", n.op, n.name))
        .collect()
}

#[test]
fn no_transform_no_change() {
    let r = model(&[]);
    let g = graph(&r);
    assert_eq!(hoist_transforms(&g, &r, &BTreeMap::new()).unwrap(), g);
}

#[test]
fn shared_input_one_node() {
    let r = model(&["q", "k"]);
    let g = graph(&r);
    let t = BTreeMap::from([
        ("q.weight".to_string(), had(8, None)),
        ("k.weight".to_string(), had(8, None)),
    ]);
    let h = hoist_transforms(&g, &r, &t).unwrap();
    let o = ops(&h);
    assert_eq!(o.len(), 6, "{o:?}");
    assert_eq!(o[0], "embed:tok");
    assert!(o[1].starts_with("hadamard:"), "{o:?}");
    assert_eq!(&o[2..], ["linear:q", "linear:k", "linear:o", "linear:head"]);
    let hn = &h.nodes[1];
    assert_eq!(hn.ins, vec![1]);
    assert_eq!(int(&hn.attrs, "block"), Some(8));
    assert!(hn.attrs.get("perm").is_none());
    let hv = hn.outs[0];
    assert!(
        hv as usize >= g.vals.len(),
        "the new value takes a fresh id"
    );
    assert_eq!(h.vals[hv as usize].src, Some(1));
    assert_eq!(h.nodes[2].ins, vec![hv]);
    assert_eq!(h.nodes[3].ins, vec![hv]);
    assert_eq!(h.nodes[4].ins, g.nodes[3].ins, "o reads q unchanged");
    assert_eq!(hn.w, vec![g.nodes[1].w[0]]);
    assert_eq!(h.vals[2].src, Some(2));
    assert_eq!(h.logits, g.logits);
}

#[test]
fn different_transforms_two_nodes_and_perm() {
    let r = model(&["q", "k"]);
    let g = graph(&r);
    let t = BTreeMap::from([
        ("q.weight".to_string(), had(8, None)),
        ("k.weight".to_string(), had(4, Some((4, 2, 2)))),
    ]);
    let h = hoist_transforms(&g, &r, &t).unwrap();
    let hs: Vec<_> = h.nodes.iter().filter(|n| n.op == "hadamard").collect();
    assert_eq!(hs.len(), 2, "{:?}", ops(&h));
    let p = hs
        .iter()
        .find(|n| int(&n.attrs, "block") == Some(4))
        .unwrap();
    assert_eq!(
        p.attrs.get("perm"),
        Some(&AttrVal::Val(Val::List(vec![
            Val::Int(4),
            Val::Int(2),
            Val::Int(2)
        ])))
    );
    let t1 = BTreeMap::from([("q.weight".to_string(), had(8, Some((8, 2, 1))))]);
    let r1 = model(&["q"]);
    let h1 = hoist_transforms(&graph(&r1), &r1, &t1).unwrap();
    assert!(h1.nodes.iter().all(|n| n.attrs.get("perm").is_none()));
}

#[test]
fn inverse_after_embed() {
    let r = model(&["tok"]);
    let g = graph(&r);
    let t = BTreeMap::from([(
        "tok.weight".to_string(),
        InputTransform::InverseHadamardAfterLookup {
            block: 16,
            signs: None,
        },
    )]);
    let h = hoist_transforms(&g, &r, &t).unwrap();
    let o = ops(&h);
    assert_eq!(o[0], "embed:tok");
    assert!(o[1].starts_with("hadamard:"), "{o:?}");
    let hn = &h.nodes[1];
    assert_eq!(hn.ins, vec![1]);
    assert_eq!(
        hn.attrs.get("inverse"),
        Some(&AttrVal::Val(Val::Bool(true)))
    );
    let hv = hn.outs[0];
    assert_eq!(h.nodes[2].ins, vec![hv], "q reads the rotated rows");
    assert_eq!(h.nodes[3].ins, vec![hv], "k reads the rotated rows");
}

#[test]
fn transform_without_via_is_ignored() {
    let r = model(&[]);
    let g = graph(&r);
    let t = BTreeMap::from([("q.weight".to_string(), had(8, None))]);
    assert_eq!(hoist_transforms(&g, &r, &t).unwrap(), g);
}
