// SPDX-License-Identifier: Apache-2.0

//! Task KX-lerp (H, M2b): `lerp(x, f)` → `x + (f − x) · α`, α = `fn(s · mul)` (weight `s`
//! broadcast per row; attrs `mul` and `fn` = `id` | `sq` | `abs`) or the attr `t` without `s`
//! (konyok-ops `tensor.rs::ngpt_residual`). `guard` refuses any other attr.

use crate::eager::prelude::*;
use konyok_ir::ty::Node;

eager_kernels! {
    K_LERP = "k_lerp", single("lerp", 2), 0, false, None;
}

#[derive(Clone, Copy)]
enum Fun {
    Id,
    Sq,
    Abs,
}

/// What the attrs ask for: α = `fun(s · mul)` with the weight, else α = `t`.
enum Spec {
    Weight { mul: f64, fun: Fun },
    Scalar(f64),
}

struct Pre {
    s: Option<Tensor<1>>,
    spec: Spec,
}

fn spec(n: &Node) -> Result<Spec> {
    let a = &n.attrs;
    if let Some((k, _)) =
        a.0.iter()
            .find(|(k, _)| !matches!(k.as_str(), "t" | "mul" | "fn"))
    {
        return Err(Error::Unsupported(format!("k_lerp: attr {k:?}")));
    }
    let has = |k: &str| a.get(k).is_some();
    if weight(n, "s")?.is_some() {
        if has("t") {
            return Err(Error::Unsupported("k_lerp: `t` with the weight `s`".into()));
        }
        let fun = match if has("fn") { text(a, "fn")? } else { "id" } {
            "id" => Fun::Id,
            "sq" => Fun::Sq,
            "abs" => Fun::Abs,
            o => return Err(Error::Unsupported(format!("k_lerp: fn {o:?}"))),
        };
        let mul = if has("mul") { float(a, "mul")? } else { 1.0 };
        Ok(Spec::Weight { mul, fun })
    } else {
        if has("mul") || has("fn") {
            return Err(Error::Unsupported(
                "k_lerp: `mul` and `fn` need the weight `s`".into(),
            ));
        }
        Ok(Spec::Scalar(float(a, "t")?))
    }
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    node(cx.g, m.root).and_then(spec).is_ok()
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let n = node(g, m.root)?;
    let spec = spec(n)?;
    let s = match weight(n, "s")? {
        Some(wi) if matches!(spec, Spec::Weight { .. }) => {
            let width = n
                .sig
                .weights
                .iter()
                .find(|w| w.slot == "s")
                .and_then(|w| w.shape.first().copied())
                .unwrap_or(0);
            Some(loader(ld)?.vec1(wi, width as usize)?)
        }
        _ => None,
    };
    Ok(Prep(Box::new(Pre { s, spec })))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_lerp: foreign prep".into()))?;
    let g = cx.g;
    let n = node(g, m.root)?;
    let mut px = parts(cx)?;
    let x = px.input(n, 0)?.a2()?;
    let f = px.input(n, 1)?.a2()?;
    let d = f - x.clone();
    let y = match (&pre.spec, &pre.s) {
        (Spec::Weight { mul, fun }, Some(s)) => {
            let (sw, w) = (s.dims()[0], x.dims()[1]);
            if sw == 0 || w % sw != 0 {
                return Err(Error::Format(format!(
                    "k_lerp: `s` has {sw} values, rows {w}"
                )));
            }
            let a = s.clone().mul_scalar(*mul as f32);
            let a = match fun {
                Fun::Id => a,
                Fun::Sq => a.clone() * a,
                Fun::Abs => a.abs(),
            };
            x + d * a.unsqueeze::<2>().repeat_dim(1, w / sw)
        }
        (Spec::Scalar(t), _) => x + d.mul_scalar(*t as f32),
        (Spec::Weight { .. }, None) => return Err(Error::Internal("k_lerp: no weight".into())),
    };
    px.output(n, 0, Dyn::A2(y))?;
    Ok(Ran::Done)
}
