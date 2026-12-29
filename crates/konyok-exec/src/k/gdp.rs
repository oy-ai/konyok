// SPDX-License-Identifier: Apache-2.0

//! The `gdp` kernel: per sequence the columns of `c` are cut into `v` (all steps), `k` (all
//! steps) and `q`, each key head is repeated `Hv/Hk` times next to itself, and the best registered
//! GDP kernel for the device runs with the raw gates and `l2_eps: Some(eps)` (it L2-normalises q
//! and k itself); the state is written back in the dims it was read. Output `A2 [T, Hv·dv]`.

use crate::eager::cx::cache_slot;
use crate::eager::prelude::*;
use crate::f::kv_q8::cat_rows;
use crate::f::shared::prepared;
use konyok_gdn::gdp::{select_gdp, GdpGates, GdpInputs, GdpKernel, GdpShape};

eager_kernels! {
    GDP_KERNEL = "k_gdp", single("gdp", 3), 0, false, None;
}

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

fn guard(_k: &K, _m: &Match, _ctx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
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
    let _ = k;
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