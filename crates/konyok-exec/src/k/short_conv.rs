// SPDX-License-Identifier: Apache-2.0

//! Task K10 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `short_conv(c)` (`act: silu`) → per sequence `ShortConvKernel::forward` on the window of
//! `caches[seq.slot].state(cx::cache_slot)` (the conv part of `layers.rs:836–960`); writes the new
//! window back with the state's current SSM part (`gdn` reads it next). Kernel selected as
//! `model.rs:268–272`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_short_conv` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.

use crate::eager::prelude::*;
use crate::eager::cx::cache_slot;
use konyok_gdn::ShortConvKernel;

eager_kernels! {
    K_SHORT_CONV = "k_short_conv", single("short_conv", 1), 0, false, None;
}

struct Pre {
    kernel: &'static dyn ShortConvKernel,
    w: Tensor<2>,
    taps: usize,
    silu: bool,
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let taps = int(&n.attrs, "taps")? as usize;
    let silu = n.attrs.get("act").is_some() && text(&n.attrs, "act")? == "silu";
    let c = n
        .sig
        .weights
        .first()
        .and_then(|w| w.shape.first())
        .copied()
        .unwrap_or(0) as usize;
    let wi = weight(n, "k")?.ok_or_else(|| Error::Format("short_conv: weight k".into()))?;
    let ld = loader(ld)?;
    let w = ld.vec1(wi, c * taps)?.reshape([c, taps]);
    let force = ld.kernel_force.get("short_conv").map(String::as_str);
    let kernel = konyok_gdn::select_short_conv(&ld.kctx, force)?;
    Ok(Prep(Box::new(Pre {
        kernel,
        w,
        taps,
        silu,
    })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_short_conv: foreign prep".into()))?;
    let g = cx.g;
    let n = node(g, m.root)?;
    let slot = cache_slot(g, n)?;
    let cells = match n
        .state
        .and_then(|s| g.states.get(s as usize))
        .map(|s| &s.ty)
    {
        Some(konyok_mdf::resolved::StateTy::Recurrent { cells, .. }) => *cells as usize,
        _ => return Err(Error::Internal("k_short_conv: no recurrent state".into())),
    };
    let mut px = parts(cx)?;
    let x = px.input(n, 0)?.a2()?;
    let (c, taps, device) = (x.dims()[1], pre.taps, x.device());
    let mut outs = Vec::with_capacity(px.pass.seqs.len());
    for (index, s) in px.pass.seqs.iter().enumerate() {
        let (window, ssm) = match px.pass.recurrent(index, slot)? {
            Some((w, ssm)) if w.dims() == [taps - 1, c] => (w, ssm),
            Some((w, _)) => {
                return Err(Error::Internal(format!(
                    "k_short_conv: cached window {:?}, want [{}, {c}]",
                    w.dims(),
                    taps - 1
                )));
            }
            None => (
                Tensor::zeros([taps - 1, c], &device),
                Tensor::zeros([1, 1, cells], &device),
            ),
        };
        let xs = x
            .clone()
            .slice([s.rows.clone(), 0..c])
            .reshape([1, s.rows.len(), c]);
        let (y, nw) = pre.kernel.forward(
            xs,
            window.reshape([1, taps - 1, c]),
            pre.w.clone(),
            &px.pass.kctx,
        )?;
        px.pass
            .set_recurrent(index, slot, (nw.reshape([taps - 1, c]), ssm))?;
        outs.push(y.reshape([s.rows.len(), c]));
    }
    let y = Tensor::cat(outs, 0);
    let y = if pre.silu { px.pass.ops.silu(y)? } else { y };
    px.output(n, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
