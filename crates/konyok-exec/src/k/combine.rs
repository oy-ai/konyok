// SPDX-License-Identifier: Apache-2.0

//! Task K14 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `combine(y, sel)` → `Σ_s w[t, s] · y[t, s]` in slot order (`moe.rs:438–448`). Output `A2 [T,
//! O]`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_combine` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.
//!
//! KX-combine (M2b DB2): attr `experts` with a bound `scale[experts]` weights each pick by
//! `w[t,k] · scale[id[t,k]]` (f32) before the sum, as the brick (`bricks/combine.rs`; konyok-quant
//! `cube/moe.rs::combine`). The guard refuses other attrs.

use crate::eager::prelude::*;

eager_kernels! {
    K_COMBINE = "k_combine", single("combine", 2), 0, false, None;
}

/// The per-expert scale (`None` without a bound `scale`).
struct Pre {
    scale: Option<Vec<f32>>,
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    node(cx.g, m.root).is_ok_and(|n| n.attrs.0.iter().all(|(k, _)| k == "experts"))
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let scale = match (
        n.attrs.get("experts"),
        n.sig.weights.iter().any(|w| w.slot == "scale"),
    ) {
        (Some(_), true) => match weight(n, "scale")? {
            Some(wi) => Some(loader(ld)?.dense(wi, int(&n.attrs, "experts")? as usize)?),
            None => None,
        },
        _ => None,
    };
    Ok(Prep(Box::new(Pre { scale })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_combine: foreign prep".into()))?;
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let y = match pa.input(n, 0)? {
        Dyn::A3(t) => {
            let [a, kk, o] = t.dims();
            t.clone().reshape([a * kk, o])
        }
        d => d.a2()?,
    };
    let sel = pa.input(n, 1)?.sel()?;
    let (t, kk) = (sel.w.dims()[0], sel.k);
    let [rows, o] = y.dims();
    if rows != t * kk {
        return Err(Error::Internal(format!(
            "combine: {rows} picks for {t} tokens × {kk} slots"
        )));
    }
    let w = match &pre.scale {
        None => sel.w.clone(),
        Some(sc) => {
            let f: Vec<f32> = sel
                .ids
                .iter()
                .map(|&id| {
                    sc.get(id as usize)
                        .copied()
                        .ok_or_else(|| Error::Format(format!("combine: expert {id} beyond scale")))
                })
                .collect::<Result<_>>()?;
            sel.w.clone() * Tensor::<2>::from_data(TensorData::new(f, [t, kk]), &sel.w.device())
        }
    };
    let weighted = y.reshape([t, kk, o]) * w.reshape([t, kk, 1]);
    let mut acc = weighted.clone().slice([0..t, 0..1, 0..o]).reshape([t, o]);
    for s in 1..kk {
        acc = acc
            + weighted
                .clone()
                .slice([0..t, s..s + 1, 0..o])
                .reshape([t, o]);
    }
    pa.output(n, 0, Dyn::A2(acc))?;
    Ok(Ran::Done)
}
