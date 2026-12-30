// SPDX-License-Identifier: Apache-2.0

//! Shared test helpers of konyok-ir and konyok-plan (included by path): test bricks, a hand-built
//! `Resolved`, and hand-built graphs.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{Error, GgmlType, Plugin, Result};
use konyok_ir::ty::{Attrs, HostState, HostVal, HostW, SeqRows, StateKind, WTy};
use konyok_ir::{Brick, BrickRegistry, Dim, Graph, Node, Sig, VKind, VTy, Value};
use konyok_mdf::resolved::{
    AttrVal, BoundWeight, FlatNode, HParams, Segment, StateDecl, StateTy, TensorTy, Val,
};
use konyok_mdf::schema::{Adapter, Family, Round};
use konyok_mdf::{Resolved, resolved::Spec};

/// `t_embed` ids → act[T,dim], table[vocab,dim]; `t_linear` act[..,I] → act[T,out], w[out,I],
/// b?[out]; `t_norm` act → act, g[last]; `t_glu`, `t_add` (act, act) equal → act; `t_kv`,
/// `t_attend`: act (, act) → act with kv state; `t_conv`: act → act, recurrent state.
#[derive(Debug)]
pub struct TBrick(pub &'static str);

impl Plugin for TBrick {
    fn id(&self) -> &'static str {
        self.0
    }
}

pub fn int(a: &Attrs, k: &str) -> Result<u32> {
    match a.get(k) {
        Some(AttrVal::Val(Val::Int(v))) => {
            u32::try_from(*v).map_err(|_| Error::Format(format!("attr {k} out of range")))
        }
        _ => Err(Error::Format(format!("attr {k} missing"))),
    }
}

fn last(t: &VTy) -> Result<u64> {
    match t.dims.last() {
        Some(Dim::C(c)) => Ok(u64::from(*c)),
        _ => Err(Error::Format("last dim must be constant".into())),
    }
}

fn act(t: &VTy) -> Result<&VTy> {
    if t.kind == VKind::Act {
        Ok(t)
    } else {
        Err(Error::Format(format!("expected act, got {:?}", t.kind)))
    }
}

pub fn act_t(w: u32) -> VTy {
    VTy::new(VKind::Act, &[Dim::T, Dim::C(w)])
}

fn sig(outs: Vec<VTy>, weights: Vec<WTy>, state: Option<StateKind>) -> Sig {
    Sig {
        outs,
        weights,
        state,
    }
}

fn w(slot: &'static str, shape: &[u64], optional: bool) -> WTy {
    WTy {
        slot,
        shape: shape.to_vec(),
        optional,
    }
}

impl Brick for TBrick {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let one = || -> Result<&VTy> {
            match ins {
                [x] => act(x),
                _ => Err(Error::Format(format!("{} takes 1 input", self.0))),
            }
        };
        let two = || -> Result<&VTy> {
            match ins {
                [x, y] if act(x)? == act(y)? => Ok(x),
                [_, _] => Err(Error::Format(format!("{}: input types differ", self.0))),
                _ => Err(Error::Format(format!("{} takes 2 inputs", self.0))),
            }
        };
        match self.0 {
            "t_embed" => {
                let (v, d) = (int(a, "vocab")?, int(a, "dim")?);
                match ins {
                    [x] if x.kind == VKind::Ids => Ok(sig(
                        vec![act_t(d)],
                        vec![w("table", &[v.into(), d.into()], false)],
                        None,
                    )),
                    _ => Err(Error::Format("t_embed takes ids".into())),
                }
            }
            "t_linear" => {
                let i = last(one()?)?;
                let o = int(a, "out")?;
                Ok(sig(
                    vec![act_t(o)],
                    vec![w("w", &[o.into(), i], false), w("b", &[o.into()], true)],
                    None,
                ))
            }
            "t_norm" => {
                let x = one()?;
                Ok(sig(vec![x.clone()], vec![w("g", &[last(x)?], false)], None))
            }
            "t_glu" | "t_add" => Ok(sig(vec![two()?.clone()], vec![], None)),
            "t_pos" => match ins {
                [x] if x.kind == VKind::Pos => Ok(sig(vec![act_t(8)], vec![], None)),
                _ => Err(Error::Format("t_pos takes pos".into())),
            },
            "t_kv" => Ok(sig(vec![one()?.clone()], vec![], Some(StateKind::Kv))),
            "t_attend" => Ok(sig(vec![two()?.clone()], vec![], Some(StateKind::Kv))),
            "t_conv" => Ok(sig(
                vec![one()?.clone()],
                vec![],
                Some(StateKind::Recurrent),
            )),
            _ => Err(Error::Internal("unknown test brick".into())),
        }
    }

    fn eval(
        &self,
        _a: &Attrs,
        _ins: &[HostVal],
        _w: &[Option<HostW<'_>>],
        _st: Option<&mut HostState>,
        _seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        Err(Error::Unsupported("test brick".into()))
    }
}

konyok_core::register!(BrickRegistry, TBrick("t_embed"));
konyok_core::register!(BrickRegistry, TBrick("t_linear"));
konyok_core::register!(BrickRegistry, TBrick("t_norm"));
konyok_core::register!(BrickRegistry, TBrick("t_glu"));
konyok_core::register!(BrickRegistry, TBrick("t_add"));
konyok_core::register!(BrickRegistry, TBrick("t_kv"));
konyok_core::register!(BrickRegistry, TBrick("t_attend"));
konyok_core::register!(BrickRegistry, TBrick("t_conv"));
konyok_core::register!(BrickRegistry, TBrick("t_pos"));

/// A flat node: ins by SSA id, outs as (name, SSA id), integer attrs.
pub fn fnode(
    id: &str,
    op: &str,
    layer: Option<u32>,
    ins: &[u32],
    outs: &[(&str, u32)],
    attrs: &[(&str, i64)],
) -> FlatNode {
    FlatNode {
        id: id.into(),
        op: op.into(),
        segment: if layer.is_some() {
            Segment::Layers
        } else {
            Segment::Pre
        },
        layer,
        kind: layer.map(|_| "dense".to_string()),
        scope: String::new(),
        ins: ins.iter().map(|v| format!("v{v}")).collect(),
        outs: outs.iter().map(|(n, _)| n.to_string()).collect(),
        in_vals: ins.to_vec(),
        out_vals: outs.iter().map(|(_, v)| *v).collect(),
        attrs: attrs
            .iter()
            .map(|(k, v)| (k.to_string(), AttrVal::Val(Val::Int(*v))))
            .collect(),
        weights: vec![],
        state: None,
    }
}

/// `n` with state id `s`.
pub fn with_state(mut n: FlatNode, s: &str) -> FlatNode {
    n.state = Some(s.into());
    n
}

/// A bound weight with an f32 file of `shape` named after the site.
pub fn bw(node: usize, slot: &str, site: &str, shape: &[u64]) -> BoundWeight {
    BoundWeight {
        node,
        slot: slot.into(),
        site: site.into(),
        layer: None,
        src: "main".into(),
        declared: format!("{site}.weight"),
        file: Some(format!("{site}.weight")),
        ty: Some(TensorTy {
            shape: shape.to_vec(),
            ggml: GgmlType::F32,
        }),
        optional: false,
        fallback: None,
        via: vec![],
    }
}

/// An optional weight that is absent from the file.
pub fn absent(node: usize, slot: &str, site: &str) -> BoundWeight {
    BoundWeight {
        file: None,
        ty: None,
        optional: true,
        ..bw(node, slot, site, &[])
    }
}

pub fn via(mut b: BoundWeight, a: Vec<Adapter>) -> BoundWeight {
    b.via = a;
    b
}

pub fn kv(id: &str, layer: u32, heads: u64, dim: u64, round: Option<Round>) -> StateDecl {
    StateDecl {
        id: id.into(),
        layer: Some(layer),
        ty: StateTy::Kv { heads, dim, round },
    }
}

pub fn rec(id: &str, layer: u32, window: u64, cells: u64) -> StateDecl {
    StateDecl {
        id: id.into(),
        layer: Some(layer),
        ty: StateTy::Recurrent { window, cells },
    }
}

pub fn resolved(
    nodes: Vec<FlatNode>,
    weights: Vec<BoundWeight>,
    states: Vec<StateDecl>,
) -> Resolved {
    Resolved {
        id: "test".into(),
        family: Family::CausalLm,
        rev: 1,
        hparams: HParams::default(),
        kinds: vec![],
        nodes,
        weights,
        states,
        applied: vec![],
        sha256: String::new(),
        spec: Spec::DEFAULT,
        preprocess: None,
        taps: None,
    }
}

/// embed(64 × 8) → norm → linear(out 8, layer 0) → linear(out 64) = logits.
pub fn tiny() -> Resolved {
    let nodes = vec![
        fnode(
            "tok",
            "t_embed",
            None,
            &[0],
            &[("x", 1)],
            &[("vocab", 64), ("dim", 8)],
        ),
        fnode("norm", "t_norm", Some(0), &[1], &[("h", 2)], &[]),
        fnode("q", "t_linear", Some(0), &[2], &[("x", 3)], &[("out", 8)]),
        fnode(
            "head",
            "t_linear",
            None,
            &[3],
            &[("logits", 4)],
            &[("out", 64)],
        ),
    ];
    resolved(nodes, vec![], vec![])
}

/// A node with an empty signature (patterns and readers only look at op and values).
pub fn gnode(op: &'static str, name: &str, ins: &[u32], outs: &[u32]) -> Node {
    Node {
        op,
        name: name.into(),
        layer: None,
        ins: ins.to_vec(),
        outs: outs.to_vec(),
        attrs: Attrs::default(),
        sig: sig(vec![], vec![], None),
        w: vec![],
        state_id: None,
        state: None,
    }
}

/// A node with weight slots (all unbound) and an optional state need.
pub fn snode(name: &str, slots: &[(&'static str, &[u64], bool)], st: Option<StateKind>) -> Node {
    let mut n = gnode("t_any", name, &[], &[]);
    n.sig.weights = slots.iter().map(|(s, sh, o)| w(s, sh, *o)).collect();
    n.sig.state = st;
    n.w = vec![None; slots.len()];
    n
}

/// Values `0..n_vals`: `%0` = tokens `ids[T]`, the rest `act[T,8]`, writers from `nodes`.
pub fn graph(n_vals: u32, nodes: Vec<Node>) -> Graph {
    let mut vals: Vec<Value> = (0..n_vals)
        .map(|v| Value {
            ty: if v == 0 {
                VTy::new(VKind::Ids, &[Dim::T])
            } else {
                act_t(8)
            },
            src: None,
        })
        .collect();
    for (i, n) in nodes.iter().enumerate() {
        for &o in &n.outs {
            vals[o as usize].src = Some(i as u32);
        }
    }
    Graph {
        nodes,
        vals,
        states: vec![],
        state_slots: vec![],
        logits: None,
        taps: None,
    }
}

/// The FFN graph of the pattern and tiling tests:
/// ```text
/// n0 t_embed tok   %0 -> %1      n4 t_glu  glu  %3,%4 -> %5
/// n1 t_norm  norm  %1 -> %2      n5 t_linear down %5 -> %6
/// n2 t_linear gate %2 -> %3      n6 t_add  res  %1,%6 -> %7
/// n3 t_linear up   %2 -> %4      n7 t_norm norm2 %7 -> %8
/// ```
pub fn ffn() -> Graph {
    graph(
        9,
        vec![
            gnode("t_embed", "tok", &[0], &[1]),
            gnode("t_norm", "norm", &[1], &[2]),
            gnode("t_linear", "gate", &[2], &[3]),
            gnode("t_linear", "up", &[2], &[4]),
            gnode("t_glu", "glu", &[3, 4], &[5]),
            gnode("t_linear", "down", &[5], &[6]),
            gnode("t_add", "res", &[1, 6], &[7]),
            gnode("t_norm", "norm2", &[7], &[8]),
        ],
    )
}

pub fn err_text<T: std::fmt::Debug>(r: Result<T>) -> String {
    r.expect_err("expected an error").to_string()
}
