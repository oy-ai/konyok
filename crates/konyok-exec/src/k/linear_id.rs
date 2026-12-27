// SPDX-License-Identifier: Apache-2.0

//! Task K13 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `linear_id(x, sel)` → the host-routed reference (`moe.rs:400–437`): rows grouped by expert,
//! `ExpertBank::view` (F13) + its kernel's matmul, results back in pick order. `x` is `[T, I]`
//! (every pick reads the row) or `[T, K, I]`; output `A3 [T, K, out]`. Prepare: `Loader::bank`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_linear_id` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.

use crate::eager::prelude::*;
use crate::seams::ExpertBank;
use burn::tensor::Int;
use std::sync::Arc;

eager_kernels! {
    K_LINEAR_ID = "k_linear_id", single("linear_id", 2), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let wi = weight(node(ld.g, m.root)?, "bank")?
        .ok_or_else(|| Error::Format("linear_id: no bank weight".into()))?;
    Ok(Prep(Box::new(loader(ld)?.bank(wi)?)))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let b =
        p.0.downcast_ref::<Arc<ExpertBank>>()
            .ok_or_else(|| Error::Internal("linear_id: prep of another kernel".into()))?;
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let sel = pa.input(n, 1)?.sel()?.clone();
    let x = match pa.input(n, 0)? {
        Dyn::A3(t) if t.dims()[1] == sel.k => {
            let [a, kk, w] = t.dims();
            t.clone().reshape([a * kk, w])
        }
        d => d.a2()?,
    };
    let [tn, wd] = x.dims();
    let (x, per_pick) = if tn * sel.k == sel.ids.len() && wd != b.cols && wd == sel.k * b.cols {
        (x.reshape([tn * sel.k, b.cols]), true)
    } else {
        let pp = tn == sel.ids.len() && sel.k > 1;
        (x, pp)
    };
    let t = sel.ids.len() / sel.k;
    let dev = x.device();
    let mut by_e: Vec<Vec<usize>> = vec![Vec::new(); b.n_expert];
    for (z, &id) in sel.ids.iter().enumerate() {
        by_e.get_mut(id as usize)
            .ok_or_else(|| {
                Error::InvalidInput(format!("linear_id: expert {id} of {}", b.n_expert))
            })?
            .push(z);
    }
    let mut parts_: Vec<Tensor<2>> = Vec::new();
    let mut order: Vec<usize> = Vec::with_capacity(sel.ids.len());
    for (ex, zs) in by_e.iter().enumerate().filter(|(_, z)| !z.is_empty()) {
        let rows: Vec<i32> = zs
            .iter()
            .map(|&z| if per_pick { z } else { z / sel.k } as i32)
            .collect();
        let xe = x.clone().select(
            0,
            Tensor::<1, Int>::from_data(TensorData::new(rows, [zs.len()]), &dev),
        );
        let w = b.kernel.prepare(b.view(ex)?, &dev)?;
        parts_.push(b.kernel.matmul(&w, xe, &pa.pass.kctx)?);
        order.extend(zs);
    }
    let mut inv = vec![0i32; order.len()];
    for (i, &z) in order.iter().enumerate() {
        inv[z] = i as i32;
    }
    let y = Tensor::cat(parts_, 0)
        .select(
            0,
            Tensor::<1, Int>::from_data(TensorData::new(inv, [t * sel.k]), &dev),
        )
        .reshape([t, sel.k, b.rows]);
    pa.output(n, 0, Dyn::A3(y))?;
    Ok(Ran::Done)
}
