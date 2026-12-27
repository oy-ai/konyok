// SPDX-License-Identifier: Apache-2.0

//! Task K06 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`): `view`
//! → `x.reshape([T, heads, stride]).narrow(2, off, width)` (`layers.rs:369–378`), output `A3 [T,
//! heads, width]`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_view` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.

use crate::eager::prelude::*;

eager_kernels! {
    K_VIEW = "k_view", single("view", 1), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = (k, m, ld);
    Ok(Prep(Box::new(())))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = (k, p);
    let mut pa = parts(cx)?;
    let g = pa.g;
    let n = node(g, m.root)?;
    let x = pa.input(n, 0)?.a2()?;
    let [t, w] = x.dims();
    let heads = int(&n.attrs, "heads")? as usize;
    let opt = |key: &str| -> Result<Option<usize>> {
        Ok(match n.attrs.get(key) {
            Some(_) => Some(int(&n.attrs, key)? as usize),
            None => None,
        })
    };
    let stride = opt("stride")?.unwrap_or(w / heads);
    let off = opt("off")?.unwrap_or(0);
    let width = opt("width")?.unwrap_or(stride - off);
    let out = x.reshape([t, heads, stride]).narrow(2, off, width);
    pa.output(n, 0, Dyn::A3(out))?;
    Ok(Ran::Done)
}
