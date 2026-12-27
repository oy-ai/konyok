// SPDX-License-Identifier: Apache-2.0

//! Task K02 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `linear` → `konyok_graph::Linear::forward(x, parts.adapters_for(rows), memo, cx::memo_key(ins[0]))`
//! (prepare: `Loader::linear_b` of slots `w` and `b` (V12-03 / V12-08: the bias, with any `split`
//! `via` of either); a `transform`
//! stays inside its `Linear` until M4). Output `A2 [T, out]`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_linear` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.

use crate::eager::prelude::*;
use crate::eager::cx::memo_key;
use konyok_graph::Linear;
use std::sync::Arc;

eager_kernels! {
    K_LINEAR = "k_linear", single("linear", 1), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let wi = weight(n, "w")?.ok_or_else(|| Error::Internal("k_linear: `w` unbound".into()))?;
    let bi = weight(n, "b")?;
    Ok(Prep(Box::new(loader(ld)?.linear_b(wi, bi)?)))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let l =
        p.0.downcast_ref::<Arc<Linear>>()
            .ok_or_else(|| Error::Internal("k_linear: foreign prep".into()))?;
    let n = node(cx.g, m.root)?;
    let mut px = parts(cx)?;
    let x = px.input(n, 0)?.a2()?;
    let key = memo_key(n.ins[0]);
    let ad = px.adapters_for(x.dims()[0]).to_vec();
    let y = l.forward(x, &ad, px.pass.memo, key)?;
    px.output(n, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
