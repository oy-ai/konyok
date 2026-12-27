// SPDX-License-Identifier: Apache-2.0

//! Task 5E03 (H, konyok-m5m6 §2.3), template T-K: `adapt` (brick B21, `konyok_bricks::bricks::adapt`)
//! on burn tensors: `pad` = `cat` with zeros, `slice` = `slice` / `narrow` of the last dim, lanes
//! expand = `repeat`; lanes collapse runs as a host loop under `NumericsProfile::GgmlCpu` (the
//! brick's summation order, bit-equal), else on the device.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_adapt` passes (kernel = `Brick::eval` on flex); the declarations and `guard` stay. Work
//! through `crate::eager::cx::{parts, loader}`.

use crate::eager::prelude::*;
use konyok_ops::NumericsProfile;

eager_kernels! {
    K_ADAPT = "k_adapt", single("adapt", 1), 0, false, None;
}

fn guard(_k: &K, _m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = (k, m, ld);
    Ok(Prep(Box::new(())))
}

fn bad(msg: String) -> Error {
    Error::Format(format!("k_adapt: {msg}"))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = (k, p);
    let mut pa = parts(cx)?;
    let g = pa.g;
    let n = node(g, m.root)?;
    let kind = text(&n.attrs, "kind")?;
    let to = usize::try_from(int(&n.attrs, "to")?).map_err(|_| bad("to < 0".into()))?;
    let ggml = pa.pass.kctx.numerics == NumericsProfile::GgmlCpu;
    let out = match (kind, pa.input(n, 0)?) {
        ("pad", Dyn::A2(x)) => {
            let [t, w] = x.dims();
            let z = Tensor::<2>::zeros(
                [
                    t,
                    to.checked_sub(w)
                        .ok_or_else(|| bad(format!("pad {w} to {to}")))?,
                ],
                &x.device(),
            );
            Dyn::A2(Tensor::cat(vec![x.clone(), z], 1))
        }
        ("pad", Dyn::A3(x)) => {
            let [t, l, w] = x.dims();
            let z = Tensor::<3>::zeros(
                [
                    t,
                    l,
                    to.checked_sub(w)
                        .ok_or_else(|| bad(format!("pad {w} to {to}")))?,
                ],
                &x.device(),
            );
            Dyn::A3(Tensor::cat(vec![x.clone(), z], 2))
        }
        ("slice", Dyn::A2(x)) => Dyn::A2(x.clone().narrow(1, 0, to)),
        ("slice", Dyn::A3(x)) => Dyn::A3(x.clone().narrow(2, 0, to)),
        ("lanes", Dyn::A2(x)) => {
            let [t, w] = x.dims();
            Dyn::A3(x.clone().reshape([t, 1, w]).repeat_dim(1, to))
        }
        ("lanes", Dyn::A3(x)) if to == 1 => {
            let [t, l, w] = x.dims();
            if ggml {
                let v = konyok_ops::tensor::to_host(x.clone())?;
                let inv = 1.0 / l as f32;
                let mut o = Vec::with_capacity(t * w);
                for tok in v.chunks(l * w) {
                    for c in 0..w {
                        let mut s = tok[c];
                        for j in 1..l {
                            s += tok[j * w + c];
                        }
                        o.push(s * inv);
                    }
                }
                Dyn::A2(Tensor::from_data(TensorData::new(o, [t, w]), &x.device()))
            } else {
                Dyn::A2(
                    x.clone()
                        .sum_dim(1)
                        .reshape([t, w])
                        .mul_scalar(1.0 / l as f32),
                )
            }
        }
        (k, _) => return Err(bad(format!("kind {k} to {to} on this input"))),
    };
    pa.output(n, 0, out)?;
    Ok(Ran::Done)
}
