// SPDX-License-Identifier: Apache-2.0

//! Task K11 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `gdn(c, alpha, beta)` → per sequence the q/k/v split, the q/k L2 norm and `GdnKernel::forward`
//! on the SSM part of the state (the delta-rule part of `layers.rs:836–960`), the state written
//! back and, in a verify chain, recorded per position. Output `A2 [T, Gv·d]`. Kernel selected as
//! `model.rs:267`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test k_gdn`
//! passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts, loader}`.

use crate::eager::prelude::*;
use crate::eager::cx::cache_slot;
use konyok_gdn::{GdnGates, GdnInputs, GdnKernel, GdnRegistry, GdnShape};

eager_kernels! {
    K_GDN = "k_gdn", single("gdn", 3), 0, false, None;
}

struct Pre {
    kernel: &'static dyn GdnKernel,
    dt: Tensor<1>,
    a: Tensor<1>,
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let nv = int(&n.attrs, "v_heads")? as usize;
    let (dt, a) = (weight(n, "dt")?, weight(n, "a")?);
    let l = loader(ld)?;
    let kernel = konyok_ops::select(
        GdnRegistry::all(),
        &l.kctx,
        l.kernel_force.get("gdn").map(String::as_str),
    )?;
    let [Some(dt), Some(a)] = [dt, a] else {
        return Err(Error::Format("k_gdn: weights dt and a are required".into()));
    };
    let (dt, a) = (l.vec1(dt, nv)?, l.vec1(a, nv)?);
    Ok(Prep(Box::new(Pre { kernel, dt, a })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_gdn: foreign prep".into()))?;
    let g = cx.g;
    let n = node(g, m.root)?;
    let (nk, nv, d) = (
        int(&n.attrs, "k_heads")? as usize,
        int(&n.attrs, "v_heads")? as usize,
        int(&n.attrs, "d")? as usize,
    );
    let eps = float(&n.attrs, "eps").unwrap_or(1e-6) as f32;
    let slot = cache_slot(g, n)?;
    let mut px = parts(cx)?;
    let (c, alpha, beta) = (
        px.input(n, 0)?.a2()?,
        px.input(n, 1)?.a2()?,
        px.input(n, 2)?.a2()?,
    );
    let pass = &mut px.pass;
    let mut outs = Vec::with_capacity(pass.seqs.len());
    for (i, s) in pass.seqs.iter().enumerate() {
        let (rows, len) = (s.rows.clone(), s.rows.len());
        let (window, state) = pass
            .recurrent(i, slot)?
            .filter(|(_, st)| st.dims().iter().product::<usize>() == nv * d * d)
            .ok_or_else(|| Error::Internal(format!("k_gdn: no recurrent state at slot {slot}")))?;
        let conv = c.clone().slice([rows.clone(), 0..2 * nk * d + nv * d]);
        let qk = conv
            .clone()
            .slice([0..len, 0..2 * nk * d])
            .reshape([len * 2 * nk, d]);
        let qk = pass.ops.l2_norm(qk, d, eps)?.reshape([len, 2 * nk, d]);
        let q = qk.clone().narrow(1, 0, nk).reshape([1, len, nk, d]);
        let kk = qk.narrow(1, nk, nk).reshape([1, len, nk, d]);
        let v = conv.narrow(1, 2 * nk * d, nv * d).reshape([1, len, nv, d]);
        let gates = GdnGates::Raw {
            alpha: alpha
                .clone()
                .slice([rows.clone(), 0..nv])
                .reshape([1, len, nv]),
            beta: beta.clone().slice([rows, 0..nv]).reshape([1, len, nv]),
            dt_bias: pre.dt.clone(),
            a: pre.a.clone(),
        };
        let sh = GdnShape {
            d_state: d,
            n_k_heads: nk,
            n_v_heads: nv,
            d_conv: window.dims()[0] + 1,
        };
        let inputs = GdnInputs {
            q,
            k: kk,
            v,
            gates,
            state: state.reshape([1, nv, d, d]),
        };
        let (o, new_state) = pre.kernel.forward(&sh, inputs, &pass.kctx)?;
        let new_state = new_state.reshape([nv, d, d]);
        pass.set_recurrent(i, slot, (window, new_state))?;
        outs.push(o.reshape([len, nv * d]));
    }
    let o = if outs.len() == 1 {
        outs.remove(0)
    } else {
        Tensor::cat(outs, 0)
    };
    px.output(n, 0, Dyn::A2(o))?;
    Ok(Ran::Done)
}
