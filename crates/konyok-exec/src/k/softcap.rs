// SPDX-License-Identifier: Apache-2.0

//! Task KX-softcap (H, M2b): `softcap` → `cap · tanh(x / cap)` (gemma4 `lib.rs::logits`).
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! kx_softcap` passes; `guard` refuses an attr the kernel does not implement. Work through
//! `crate::eager::cx::{parts, loader}`.

use crate::eager::prelude::*;
use crate::eager::lightops::OpsMode;
use konyok_ops::tensor::to_host;

eager_kernels! {
    K_SOFTCAP = "k_softcap", single("softcap", 1), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let c = float(&node(ld.g, m.root)?.attrs, "cap")? as f32;
    Ok(Prep(Box::new(c)))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let c =
        *p.0.downcast_ref::<f32>()
            .ok_or_else(|| Error::Internal("softcap: prep is not a cap".into()))?;
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let x = pa.input(n, 0)?.a2()?;
    let y = match pa.pass.ops.mode {
        OpsMode::Ggml => {
            let (dims, device) = (x.dims(), x.device());
            let ys: Vec<f32> = to_host(x)?.iter().map(|&v| c * (v / c).tanh()).collect();
            Tensor::from_data(TensorData::new(ys, dims), &device)
        }
        OpsMode::Tensor => x.div_scalar(c).tanh().mul_scalar(c),
    };
    pa.output(n, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
