// SPDX-License-Identifier: Apache-2.0

//! Cube rule `c_hc_post_cube`, Qwen4's hyper-connection stream update (`hc_post` with
//! `kind: lowrank`) on every CubeCL device but Metal, through the portable launcher
//! `ops.hc_post_lowrank` (`crates/konyok-ops/src/dev/hc_post_lowrank.rs`).
//!
//! Pattern: one `hc_post` node (x `[T, L, E]`, y `[T, E]`, mix `[T, L*E + L]`), rank
//! [`rules::R_SINGLE`], [`Numerics::Exact`](konyok_ir::kernel::Numerics::Exact),
//! [`Backend::Cube`](konyok_ir::kernel::Backend::Cube). Guard: device caps known, not a Metal
//! device (the Metal plan keeps the MSL kernels, which fuse this update into `q_hc_pre`), the
//! node's `kind` is `lowrank`, and the mix width is `L*E + L`.
//!
//! Summation order: per output element `x[t, s, c] + (y[t, c] * mix[t, L*E + s])`, the same
//! order as the reference brick's `o += c * p`; no reduction, so the result does not depend on
//! the launch shape. The backend compiler may contract the multiply-add into one fused
//! multiply-add (one rounding instead of two): on cube-cpu that differs from the brick by at
//! most 1.2e-7 absolute at `[2, 4, 2048]` (`tests/c_hc_post.rs`).
//!
//! Launch: `[tokens, streams, width]` with `tokens` the step's rows, bufs `[x, y, mix, out]`,
//! `out` written.

use crate::cube::{CubeLoader, Form, rules};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{BufId, Encoder, LoadCx, Prep};
use konyok_ir::{Dim, Graph, Match, Pat, SelectCx, ValId};
use konyok_mdf::resolved::AttrVal;

/// The launcher, args `[tokens, streams, width]`, bufs `[x, y, mix, out]`.
const LAUNCHER: &str = "ops.hc_post_lowrank";

/// The buffer roles in the launcher's order; the last one (`post`, the node's output) is written.
const ROLES: [&str; 4] = ["x", "y", "mix", "post"];

/// `hc_post(x, y, mix)`.
const STREAM_UPDATE: Pat = Pat::Op {
    brick: "hc_post",
    args: &[Pat::Any("x"), Pat::Any("y"), Pat::Any("mix")],
    bind: "post",
    export: false,
};

/// `(streams, width)` of a lowrank `hc_post` match: `kind: lowrank`, x `[T, L, E]` and mix
/// `[T, L*E + L]`; `None` for any other form.
fn shape(graph: &Graph, hit: &Match) -> Option<(u32, u32)> {
    let root = crate::eager::cx::node(graph, hit.root).ok()?;
    if !matches!(root.attrs.get("kind"), Some(AttrVal::Lit(kind)) if kind == "lowrank") {
        return None;
    }
    let dims = |name: &str| {
        let value = hit
            .vals
            .iter()
            .find_map(|(bind, value)| (*bind == name).then_some(*value))?;
        Some(graph.vals[value as usize].ty.dims.as_slice())
    };
    let (Some([Dim::T, Dim::C(streams), Dim::C(width)]), Some([Dim::T, Dim::C(mix)])) =
        (dims("x"), dims("mix"))
    else {
        return None;
    };
    let full = streams.checked_mul(*width)?.checked_add(*streams)?;
    (*mix == full).then_some((*streams, *width))
}

cube_rule! {
    RULE = "hc_post_cube", STREAM_UPDATE, rules::R_SINGLE, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

fn guard(_rule: &K, hit: &Match, select: &SelectCx<'_>) -> bool {
    let Some(caps) = select.caps else {
        return false;
    };
    caps.kind != konyok_backend::DeviceKind::Metal && !caps.msl && shape(select.g, hit).is_some()
}

fn prepare(_rule: &K, hit: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let graph = load.g;
    let (streams, width) = shape(graph, hit)
        .ok_or_else(|| Error::Internal("hc_post_cube: not a lowrank hc_post".into()))?;
    if !load.x.is::<CubeLoader>() {
        return Err(Error::Internal(
            "hc_post_cube: the load context is not a CubeLoader".into(),
        ));
    }
    let root = crate::eager::cx::node(graph, hit.root)?;
    let mut bufs = Vec::with_capacity(ROLES.len());
    for role in ROLES {
        let value = if role == "post" {
            root.outs.first().copied()
        } else {
            hit.vals
                .iter()
                .find_map(|(bind, value)| (*bind == role).then_some(*value))
        };
        let value = value.ok_or_else(|| {
            Error::Internal(format!("hc_post_cube: node {} has no `{role}`", root.name))
        })?;
        bufs.push((role, BufId::Val(value, 0)));
    }
    let prep = rules::RulePrep {
        bufs,
        args: vec![(LAUNCHER, vec![streams, width])],
        tuned: Vec::new(),
    };
    Ok(prep.into_prep())
}

fn emit(_rule: &K, _hit: &Match, prep: &Prep, encoder: &mut dyn Encoder) -> Result<()> {
    let prep = rules::RulePrep::of(prep)?;
    let &[streams, width] = prep.args_of(LAUNCHER) else {
        return Err(Error::Internal("hc_post_cube: no load-time args".into()));
    };
    let tokens = u32::try_from(encoder.step().nt)
        .map_err(|_| Error::Internal("hc_post_cube: step rows exceed u32".into()))?;
    let bufs = ROLES.map(|role| prep.buf(role));
    let bufs = bufs.into_iter().collect::<Result<Vec<_>>>()?;
    let written = 1 << (ROLES.len() - 1);
    rules::launch(encoder, LAUNCHER, &[tokens, streams, width], &bufs, written)
}

fn accepts(_rule: &K, _hit: &Match, _input: ValId) -> &'static [Form] {
    &[Form::F32]
}
