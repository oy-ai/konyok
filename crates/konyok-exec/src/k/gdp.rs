// SPDX-License-Identifier: Apache-2.0

//! The `gdp` kernel: per sequence the columns of `c` are cut into `v` (all steps), `k` (all
//! steps) and `q`, each key head is repeated `Hv/Hk` times next to itself, and the best registered
//! GDP kernel for the device runs with the raw gates and `l2_eps: Some(eps)` (it L2-normalises q
//! and k itself); the state is written back in the dims it was read. Output `A2 [T, Hv·dv]`.
//!
//! The `concat` kernel of the same block: the two or more inputs of a `concat` node joined along
//! their last axis, in input order (the `concat` brick's eval); the kernel reads them as
//! two-dimensional tensors.

use crate::eager::cx::cache_slot;
use crate::eager::prelude::*;
use crate::f::kv_q8::cat_rows;
use crate::f::shared::prepared;
use konyok_gdn::gdp::{select_gdp, GdpGates, GdpInputs, GdpKernel, GdpShape};
use konyok_ir::Pat;

eager_kernels! {
    GDP_KERNEL = "k_gdp", single("gdp", 3), 0, false, None;
    CONCATENATE_KERNEL = "k_concat", PAT_CONCATENATE, 0, false, None;
}

/// `concat` with two or more inputs (the brick's contract), joined along the last axis.
const PAT_CONCATENATE: Pat = Pat::Op {
    brick: "concat",
    args: &[Pat::Any("in0"), Pat::Any("in1"), Pat::Rest],
    bind: "concat",
    export: false,
};

/// The geometry of one `gdp` node: the value and key streams' heads and head dims, and the number
/// of delta-rule steps per token.
struct Spec {
    value_heads: usize,
    key_heads: usize,
    key_dim: usize,
    value_dim: usize,
    steps: usize,
}

impl Spec {
    /// The five attrs of the brick (the brick's `eval` checks them).
    fn read(attrs: &Attrs) -> Result<Spec> {
        Ok(Spec {
            value_heads: int(attrs, "v_heads")? as usize,
            key_heads: int(attrs, "k_heads")? as usize,
            key_dim: int(attrs, "k_dim")? as usize,
            value_dim: int(attrs, "v_dim")? as usize,
            steps: int(attrs, "steps")? as usize,
        })
    }
}

struct Pre {
    kernel: &'static dyn GdpKernel,
    dt: Tensor<1>,
    a: Tensor<1>,
}

/// The `gdp` kernel takes every match; the `concat` kernel takes a match only where no device
/// profile is consulted (`SelectCx::caps`, the eager tiling), so a plan that reads the profile
/// leaves the `concat` node uncovered.
fn guard(kernel: &K, _matched: &Match, select: &SelectCx<'_>) -> bool {
    kernel.id != CONCATENATE_KERNEL.id || select.caps.is_none()
}

fn prepare(k: &K, m: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    if k.id == CONCATENATE_KERNEL.id {
        return Ok(Prep(Box::new(())));
    }
    let n = node(load.g, m.root)?;
    let spec = Spec::read(&n.attrs)?;
    let l = loader(load)?;
    let kernel = select_gdp(&l.kctx, l.kernel_force.get("gdp").map(String::as_str))?;
    let dt = weight(n, "dt")?.ok_or_else(|| Error::Format("k_gdp: weight dt".into()))?;
    let a = weight(n, "a")?.ok_or_else(|| Error::Format("k_gdp: weight a".into()))?;
    Ok(Prep(Box::new(Pre {
        kernel,
        dt: l.vec1(dt, spec.value_heads)?,
        a: l.vec1(a, spec.value_heads)?,
    })))
}

fn run(k: &K, m: &Match, p: &Prep, ctx: &mut RunCx<'_, '_>) -> Result<Ran> {
    if k.id == CONCATENATE_KERNEL.id {
        return join(ctx, m);
    }
    let prep: &Pre = prepared(p, "k_gdp")?;
    let n = node(ctx.g, m.root)?;
    let Spec {
        value_heads,
        key_heads,
        key_dim,
        value_dim,
        steps,
    } = Spec::read(&n.attrs)?;
    let epsilon = float(&n.attrs, "eps").unwrap_or(1e-6) as f32;
    let slot = cache_slot(ctx.g, n)?;
    let mut px = parts(ctx)?;
    let c = px.input(n, 0)?.a2()?;
    let alpha = px.input(n, 1)?.a2()?;
    let beta = px.input(n, 2)?.a2()?;
    let value_span = steps * value_heads * value_dim;
    let key_span = key_heads * key_dim;
    let width = value_span + (steps + 1) * key_span;
    let repeat = value_heads / key_heads;
    let mut outs = Vec::with_capacity(px.pass.seqs.len());
    for (i, s) in px.pass.seqs.iter().enumerate() {
        let rows = s.rows.clone();
        let len = rows.len();
        let (window, state) = match px.pass.recurrent(i, slot)? {
            Some((window, state))
                if state.dims().iter().product::<usize>()
                    == value_heads * value_dim * key_dim =>
            {
                (window, state)
            }
            _ => {
                return Err(Error::Internal(format!(
                    "k_gdp: no recurrent state at slot {slot}"
                )));
            }
        };
        let state_dims = state.dims();
        let v = c
            .clone()
            .slice([rows.clone(), 0..value_span])
            .reshape([1, len, steps, value_heads, value_dim]);
        let k = c
            .clone()
            .slice([rows.clone(), value_span..value_span + steps * key_span])
            .reshape([1, len, steps, key_heads, 1, key_dim])
            .expand([1, len, steps, key_heads, repeat, key_dim])
            .reshape([1, len, steps, value_heads, key_dim]);
        let q = c
            .clone()
            .slice([rows.clone(), width - key_span..width])
            .reshape([1, len, key_heads, 1, key_dim])
            .expand([1, len, key_heads, repeat, key_dim])
            .reshape([1, len, value_heads, key_dim]);
        let gates = GdpGates::Raw {
            alpha: alpha
                .clone()
                .slice([rows.clone(), 0..value_heads])
                .reshape([1, len, value_heads]),
            beta: beta
                .clone()
                .slice([rows, 0..steps * value_heads])
                .reshape([1, len, steps, value_heads]),
            dt_bias: prep.dt.clone(),
            a: prep.a.clone(),
        };
        let sh = GdpShape {
            key_dim,
            value_dim,
            key_heads: value_heads,
            value_heads,
            householder: steps,
        };
        let inputs = GdpInputs {
            q,
            k,
            v,
            gates,
            state: state.reshape([1, value_heads, value_dim, key_dim]),
            l2_eps: Some(epsilon),
        };
        let (o, new_state) = prep.kernel.forward(&sh, inputs, &px.pass.kctx)?;
        px.pass
            .set_recurrent(i, slot, (window, new_state.reshape(state_dims)))?;
        outs.push(o.reshape([len, value_heads * value_dim]));
    }
    px.output(n, 0, Dyn::A2(cat_rows(outs)?))?;
    Ok(Ran::Done)
}

/// The inputs of the `concat` node joined along their last axis, in input order; every input is
/// read as a two-dimensional tensor and the join is along axis one.
fn join(ctx: &mut RunCx<'_, '_>, m: &Match) -> Result<Ran> {
    let mut px = parts(ctx)?;
    let n = node(px.g, m.root)?;
    let mut columns = Vec::with_capacity(n.ins.len());
    for index in 0..n.ins.len() {
        columns.push(px.input(n, index)?.a2()?);
    }
    let joined = Tensor::cat(columns, 1);
    px.output(n, 0, Dyn::A2(joined))?;
    Ok(Ran::Done)
}
