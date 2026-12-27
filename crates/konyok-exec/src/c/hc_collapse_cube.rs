// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Cube rule `c_hc_collapse_cube`, pattern `cube::rules::STREAM_COLLAPSE` (the `RULES` row of
//! `hc_collapse_cube`): the low-rank hyper-connection collapse (`hc_collapse`, `kind: lowrank`,
//! Qwen4's four streams) as one launch of `ops.hc_collapse_lowrank`
//! (`konyok-ops/src/dev/hc_collapse_lowrank.rs`), the portable `#[cube]` kernel every CubeCL
//! device runs (CUDA, Vulkan, cube-cpu). Off Metal: the Metal plan runs the MSL kernels of
//! `mk/q_hc*.rs`.
//!
//! Summation order (`Numerics::Exact`, deterministic on a device): per row and stream, unit `u`
//! of the cube sums `x²` over the columns `u, u + units, …` in increasing order; the unit sums
//! are added by `plane_sum` per plane, then the plane sums in plane order (devices with plane
//! operations), or in unit order (devices without); the scale is `1 / sqrt(total / E + eps)`.
//! Each output column adds the streams in stream order, `((x · scale) · norm) · gate` per term,
//! starting from zero, then multiplies by `1 / L`: `Brick::eval`'s order, so a result differs from
//! the brick only through the sums of squares.
//!
//! Args `[tokens, streams, n, mix, eps, lane = 0]`: `tokens` is the step's rows, or the wanted
//! rows when the streams come from `select_rows` (the output head's collapse); the rest are fixed
//! at load. Bufs `[x, mix, w.norm, collapse]`, the output last.

use crate::cube::rules::{self, STREAM_COLLAPSE};
use crate::cube::{CubeLoader, Form};
use crate::eager::cx::{float, node, weight};
use konyok_backend::DeviceKind;
use konyok_core::{DType, Error, Result};
use konyok_ir::kernel::{BufId, Encoder, LoadCx, Prep};
use konyok_ir::ty::Graph;
use konyok_ir::{Dim, Match, SelectCx, ValId};
use konyok_kernel::launch::LaunchRegistry;
use konyok_mdf::resolved::AttrVal;

cube_rule! {
    RULE = "hc_collapse_cube", STREAM_COLLAPSE, rules::R_SINGLE, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher.
const LAUNCH: &str = "ops.hc_collapse_lowrank";
/// The `RulePrep::args` role that marks streams read from `select_rows` (`[1]`): the launch then
/// covers the step's wanted rows, not all of its rows.
const SELECTED: &str = "rows.selected";

/// Every input in F32.
fn accepts(_k: &K, _m: &Match, _input: ValId) -> &'static [Form] {
    &[Form::F32]
}

/// The value the match binds to `name`.
fn bind(m: &Match, name: &str) -> Option<ValId> {
    m.vals
        .iter()
        .find(|(bound, _)| *bound == name)
        .map(|(_, v)| *v)
}

/// The load-time args `[streams, n, mix, eps, lane = 0]` of a `kind: lowrank` collapse whose
/// streams `x` are `a[T, L, E]` and whose mix is `a[T, M]`.
fn args_of(g: &Graph, m: &Match) -> Option<Vec<u32>> {
    let root = node(g, m.root).ok()?;
    if !matches!(root.attrs.get("kind"), Some(AttrVal::Lit(kind)) if kind == "lowrank") {
        return None;
    }
    let dims = |v: ValId| g.vals.get(v as usize).map(|val| val.ty.dims.as_slice());
    let [Dim::T, Dim::C(streams), Dim::C(n)] = dims(bind(m, "x")?)? else {
        return None;
    };
    let [Dim::T, Dim::C(mix)] = dims(bind(m, "mix")?)? else {
        return None;
    };
    let eps = if root.attrs.get("norm_eps").is_some() {
        float(&root.attrs, "norm_eps").ok()? as f32
    } else {
        1e-6
    };
    Some(vec![*streams, *n, *mix, eps.to_bits(), 0])
}

/// Whether the rows of value `v` are the wanted rows of the call: it comes from `select_rows`,
/// directly or through nodes whose first row-indexed input does (the executor's row rule).
fn selected(g: &Graph, v: ValId) -> bool {
    let mut cur = v;
    loop {
        let src = g.vals.get(cur as usize).and_then(|val| val.src);
        let Some(producer) = src.and_then(|id| node(g, id).ok()) else {
            return false;
        };
        if producer.op == "select_rows" {
            return true;
        }
        let rows = |input: ValId| {
            g.vals
                .get(input as usize)
                .is_some_and(|val| val.ty.dims.first() == Some(&Dim::T))
        };
        match producer
            .ins
            .iter()
            .copied()
            .find(|&input| input < cur && rows(input))
        {
            Some(input) => cur = input,
            None => return false,
        }
    }
}

fn guard(_k: &K, m: &Match, select: &SelectCx<'_>) -> bool {
    let Some(caps) = select.caps else {
        return false;
    };
    if caps.kind == DeviceKind::Metal {
        return false;
    }
    let Some(args) = args_of(select.g, m) else {
        return false;
    };
    let has_norm = node(select.g, m.root)
        .is_ok_and(|producer| weight(producer, "norm").is_ok_and(|w| w.is_some()));
    let mut a = vec![1];
    a.extend(args);
    has_norm && LaunchRegistry::get(LAUNCH).is_some_and(|l| l.describe(&a, caps).is_some())
}

fn prepare(_k: &K, m: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let args = args_of(load.g, m).ok_or_else(|| {
        Error::Internal(format!(
            "hc_collapse_cube: node {} is not a lowrank collapse of a[T, L, E]",
            m.root
        ))
    })?;
    let g = load.g;
    let root = node(g, m.root)?;
    let (Some(x), Some(mix)) = (bind(m, "x"), bind(m, "mix")) else {
        return Err(Error::Internal(
            "hc_collapse_cube: `x` or `mix` is not bound".into(),
        ));
    };
    let out = *root.outs.first().ok_or_else(|| {
        Error::Internal(format!(
            "hc_collapse_cube: node {} has no output",
            root.name
        ))
    })?;
    let norm = weight(root, "norm")?.ok_or_else(|| {
        Error::Internal(format!(
            "hc_collapse_cube: node {} has no norm weight",
            root.name
        ))
    })?;
    let c = load.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("hc_collapse_cube: the load context is not a CubeLoader".into())
    })?;
    let bufs = vec![
        ("x", BufId::Val(x, 0)),
        ("mix", BufId::Val(mix, 0)),
        ("w.norm", c.dense(norm, DType::F32)?),
        ("collapse", BufId::Val(out, 0)),
    ];
    let args = vec![(LAUNCH, args), (SELECTED, vec![u32::from(selected(g, x))])];
    Ok(rules::RulePrep {
        bufs,
        args,
        tuned: Vec::new(),
    }
    .into_prep())
}

fn emit(_k: &K, _m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let (nt, wanted) = (e.step().nt, e.step().want.len());
    let r = rules::RulePrep::of(p)?;
    let tokens = if r.args_of(SELECTED) == [1] {
        wanted
    } else {
        nt
    };
    let a: Vec<u32> = std::iter::once(tokens as u32)
        .chain(r.args_of(LAUNCH).iter().copied())
        .collect();
    let roles = ["x", "mix", "w.norm", "collapse"];
    let bufs = roles
        .map(|role| r.buf(role))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    rules::launch(e, LAUNCH, &a, &bufs, 1 << (roles.len() - 1))
}
