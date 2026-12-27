// SPDX-License-Identifier: Apache-2.0

//! Cube rule `c_index_cube`, pattern `cube::rules::PAT_INDEX_POOL`: the pool variant of `index`
//! (qwen4exp QSA) as one `ops.index_pool` launch — per row (one cube per row) the query per head,
//! the pooled keys, the scores and the kept pools, `Numerics::Exact`: sequential reductions in
//! index order, rope from the caller-supplied cos/sin tables. The launcher's args and bufs are the
//! "Launcher `ops.index_pool`" paragraph of `konyok_ops/src/dev/index_pool.rs`.
//!
//! Every match declines today: the kernel reads the raw-key history through the node's `Rows`
//! state, which the Cube run cannot bind yet (`cube/exec.rs`: `StateTy::Rows` is `Unsupported`,
//! and the call's keys would still need appending to it), and the plan sizes no cos/sin table in
//! the kernel's `[position · halves + frequency]` layout, no scratch row and no score output for
//! the launch. `guard` says exactly that; the kernel is exercised by `tests/c_index.rs` against
//! the brick.

use crate::cube::rules::{self, PAT_INDEX_POOL};
use crate::cube::{CubeLoader, Form};
use crate::eager::cx::{float, int, node, weight};
use konyok_core::{DType, Error, Result};
use konyok_ir::kernel::{BufId, Encoder, LoadCx, Prep};
use konyok_ir::{Dim, Match, SelectCx, ValId};
use konyok_kernel::launch::LaunchRegistry;
use konyok_mdf::resolved::StateTy;

cube_rule! {
    RULE = "index_cube", PAT_INDEX_POOL, rules::R_SINGLE + rules::R_INCUMBENT, konyok_ir::kernel::Numerics::Exact, konyok_ir::kernel::Backend::Cube;
}

/// The launcher of the row (`konyok-ops/src/dev/index_pool.rs`): bufs
/// `[input, state, query_weight, query_norm, key_norm, cos_table, sin_table, scratch, out_ids,
/// out_scores]`, args `[rows, width, dim, heads, pool, top_k, n_rot, pos0, score_w, eps, scale,
/// pool_inverse, dim_float]`; `rows`, `pos0` and `score_w` are the step's, the rest is fixed at
/// load.
const LAUNCHER: &str = "ops.index_pool";

/// Whether the Cube run binds `Rows` states: `cube/exec.rs` refuses them (`StateTy::Rows` is
/// `Unsupported`), so [`guard`] declines every match until that lands and the plan islands `index`.
const CUBE_BINDS_ROW_STATES: bool = false;

/// The pool variant of `index` (`pool` present and non-zero) and the launcher's `describe` Some
/// for the match's shapes, off Metal (`caps.msl`: the hand-MSL `q_idx_*` / `q_topk_keep` kernels
/// keep `index` there; `None` caps: false). The kernel reads the raw-key history through the
/// node's `Rows` state (any other state declines), which the Cube run cannot bind yet
/// ([`CUBE_BINDS_ROW_STATES`]): every match declines until row states land. `rows` and `pos0`
/// only have to be valid for the launcher's answer (as in the other rules).
fn guard(_rule: &K, hit: &Match, context: &SelectCx<'_>) -> bool {
    let Some(caps) = context.caps else {
        return false;
    };
    if caps.msl {
        return false;
    }
    let graph = context.g;
    let Ok(root) = node(graph, hit.root) else {
        return false;
    };
    let attr = |name: &str| {
        int(&root.attrs, name)
            .ok()
            .and_then(|value| usize::try_from(value).ok())
    };
    let Some(pool) = attr("pool") else {
        return false;
    };
    if pool == 0 {
        return false;
    }
    let Some(state) = root.state else {
        return false;
    };
    let Some(entry) = graph.states.get(state as usize) else {
        return false;
    };
    let StateTy::Rows { .. } = entry.ty else {
        return false;
    };
    let Some(heads) = attr("heads") else {
        return false;
    };
    let Some(dim) = attr("dim") else {
        return false;
    };
    let Some(top_count) = attr("top_k") else {
        return false;
    };
    let Some(rot_count) = attr("n_rot") else {
        return false;
    };
    let Some((_, hidden)) = hit.vals.iter().find(|(name, _)| *name == "hidden") else {
        return false;
    };
    let Some(Dim::C(width)) = graph.vals[*hidden as usize].ty.dims.last() else {
        return false;
    };
    let args = [
        1,
        *width,
        dim as u32,
        heads as u32,
        pool as u32,
        top_count as u32,
        rot_count as u32,
        0,
        1,
        0,
        0,
        0,
        0,
    ];
    CUBE_BINDS_ROW_STATES
        && LaunchRegistry::get(LAUNCHER)
            .is_some_and(|launcher| launcher.describe(&args, caps).is_some())
}

/// The weights as dense f32, the load-time args and the tuner's knobs. `rows`, `pos0` and
/// `score_w` are placeholders; `emit` replaces them with the step's.
fn prepare(_rule: &K, hit: &Match, loader: &mut LoadCx<'_>) -> Result<Prep> {
    let graph = loader.g;
    let root = node(graph, hit.root)?;
    let attr_usize = |name: &str| -> Result<usize> {
        usize::try_from(int(&root.attrs, name)?)
            .map_err(|_| Error::Internal(format!("index_cube: {name} does not fit usize")))
    };
    let pool = attr_usize("pool")?;
    let heads = attr_usize("heads")?;
    let dim = attr_usize("dim")?;
    let top_count = attr_usize("top_k")?;
    let rot_count = attr_usize("n_rot")?;
    let hidden = hit
        .vals
        .iter()
        .find(|(name, _)| *name == "hidden")
        .map(|(_, value)| *value)
        .ok_or_else(|| Error::Internal("index_cube: no `hidden` binding".into()))?;
    let width = match graph.vals[hidden as usize].ty.dims.last() {
        Some(Dim::C(width)) => *width,
        _ => {
            return Err(Error::Internal(format!(
                "index_cube: value {hidden} is not [T, N]"
            )));
        }
    };
    let state = root
        .state
        .ok_or_else(|| Error::Internal("index_cube: the node has no state".into()))?;
    let selection = *root
        .outs
        .first()
        .ok_or_else(|| Error::Internal(format!("index_cube: node {} has no output", root.name)))?;
    let cube_loader = loader.x.downcast_mut::<CubeLoader>().ok_or_else(|| {
        Error::Internal("index_cube: the load context is not a CubeLoader".into())
    })?;
    let dense = |dense_loader: &mut CubeLoader, slot: &str| -> Result<BufId> {
        let weight_id = weight(root, slot)?
            .ok_or_else(|| Error::Internal(format!("index_cube: no weight {slot}")))?;
        dense_loader.dense(weight_id, DType::F32)
    };
    let query_weight = dense(cube_loader, "q")?;
    let query_norm = dense(cube_loader, "qn")?;
    let key_norm = dense(cube_loader, "kn")?;
    let eps = float(&root.attrs, "eps")? as f32;
    let scale = 1.0 / (dim as f32).sqrt();
    let pool_inverse = 1.0 / pool as f32;
    let dim_float = dim as f32;
    let args: Vec<u32> = vec![
        1,
        width,
        dim as u32,
        heads as u32,
        pool as u32,
        top_count as u32,
        rot_count as u32,
        0,
        1,
        eps.to_bits(),
        scale.to_bits(),
        pool_inverse.to_bits(),
        dim_float.to_bits(),
    ];
    let tuned = {
        let launcher = LaunchRegistry::get(LAUNCHER)
            .ok_or_else(|| Error::Internal(format!("index_cube: no launcher {LAUNCHER}")))?;
        launcher.tune(&args, &mut *cube_loader.tuner)?
    };
    let bufs = vec![
        ("input", BufId::Val(hidden, 0)),
        ("state", BufId::State(state, 0)),
        ("w.q", query_weight),
        ("w.qn", query_norm),
        ("w.kn", key_norm),
        ("out_ids", BufId::Val(selection, 0)),
    ];
    Ok(rules::RulePrep {
        bufs,
        args: vec![(LAUNCHER, args)],
        tuned: vec![(LAUNCHER, tuned)],
    }
    .into_prep())
}

/// The launch needs four buffers the plan does not size yet: the cos/sin tables in the kernel's
/// `[position · halves + frequency]` layout, the scratch row workspace, the score output, and the
/// `Rows` state binding the Cube run refuses (`cube/exec.rs`). `guard` declines every match until
/// they land; this is the explicit failure if it is bypassed. The args it would emit:
/// `[e.step().nt, ..fixed.., e.step().p0, (p0 + nt) / pool, ..fixed..]`.
fn emit(_rule: &K, _hit: &Match, prep: &Prep, _encoder: &mut dyn Encoder) -> Result<()> {
    let _ = rules::RulePrep::of(prep)?;
    Err(Error::Unsupported(
        "index_cube: the plan sizes no rope table, scratch row or score output for the launch"
            .into(),
    ))
}

fn accepts(_rule: &K, _hit: &Match, _input: ValId) -> &'static [Form] {
    &[Form::F32]
}
