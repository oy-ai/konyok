// SPDX-License-Identifier: Apache-2.0

//! Task K05 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`): `add`
//! → `a + b`; `scale` → `x · fn(s · mul)` (weight `s` cycled over `over` values, i.e. broadcast
//! along the rows; no `s`: `x · fn(mul)`); `id` → the input value unchanged. Task KX-ew (M2b):
//! the `scale` attrs `over`, `mul` (default 1) and `fn` (`id` | `sq` | `abs` | `softplus`, default
//! `id`); any other attr is refused by `guard`. Task V14-02 (3v): `by` (a number or `sqrt_width`,
//! √ of the last dim) and the weight `b[W]`: `y = (x·by − b)·fn(s·mul)` (brick `scale`, V14-01).
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test k_ew`
//! passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts, loader}`.

use crate::eager::prelude::*;

eager_kernels! {
    K_ADD = "k_add", single("add", 2), 0, false, None;
    K_SCALE = "k_scale", single("scale", 1), 0, false, None;
    K_ID = "k_id", single("id", 1), 0, false, None;
}

/// The attrs of a `scale` node this kernel implements (`over`, `mul`, `fn` in id | sq | abs |
/// softplus, `by`).
fn scale_ok(a: &Attrs) -> bool {
    a.0.iter().all(|(k, v)| match k.as_str() {
        "over" => matches!(v, AttrVal::Val(Val::Int(_))),
        "mul" => matches!(v, AttrVal::Val(Val::Int(_) | Val::Float(_))),
        "fn" => matches!(v, AttrVal::Lit(s) | AttrVal::Val(Val::Str(s)) if matches!(s.as_str(), "id" | "sq" | "abs" | "softplus")),
        "by" => match v {
            AttrVal::Val(Val::Int(i)) => *i != 0,
            AttrVal::Val(Val::Float(f)) => *f != 0.0 && f.is_finite(),
            AttrVal::Lit(s) | AttrVal::Val(Val::Str(s)) => s == "sqrt_width",
            _ => false,
        },
        _ => false,
    })
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    match node(cx.g, m.root) {
        Ok(n) => n.op != "scale" || scale_ok(&n.attrs),
        Err(_) => false,
    }
}

/// The attrs of a `scale` node: `mul` and `fn`, and its `s` (`over` values) when present.
struct Args {
    mul: f32,
    f: String,
    s: Option<Tensor<1>>,
    /// `by`: a number, or `None` for `sqrt_width` (√ of the input's last dim); absent = 1.
    by: Option<Option<f32>>,
    /// `b[W]`, W the last dim.
    b: Option<Tensor<1>>,
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let mut a = Args {
        mul: 1.0,
        f: "id".into(),
        s: None,
        by: None,
        b: None,
    };
    if n.op == "scale" {
        if !scale_ok(&n.attrs) {
            return Err(Error::Unsupported(
                "scale: attrs beyond over, mul, fn".into(),
            ));
        }
        if n.attrs.get("mul").is_some() {
            a.mul = float(&n.attrs, "mul")? as f32;
        }
        if n.attrs.get("fn").is_some() {
            a.f = text(&n.attrs, "fn")?.to_string();
        }
        if let Some(wi) = weight(n, "s")? {
            let over = n
                .sig
                .weights
                .iter()
                .find(|w| w.slot == "s")
                .and_then(|w| w.shape.first());
            let over = over.map_or(1, |&o| o as usize);
            a.s = Some(loader(ld)?.vec1(wi, over)?);
        }
        a.by = match n.attrs.get("by") {
            None => None,
            Some(AttrVal::Lit(_) | AttrVal::Val(Val::Str(_))) => Some(None),
            Some(_) => Some(Some(float(&n.attrs, "by")? as f32)),
        };
        if let Some(wi) = weight(n, "b")? {
            let w = n
                .sig
                .weights
                .iter()
                .find(|w| w.slot == "b")
                .and_then(|w| w.shape.first())
                .map_or(1, |&o| o as usize);
            a.b = Some(loader(ld)?.vec1(wi, w)?);
        }
    }
    Ok(Prep(Box::new(a)))
}

/// `fn(v)` for `fn` in id | sq | abs | softplus.
fn apply(f: &str, s: Tensor<1>) -> Result<Tensor<1>> {
    Ok(match f {
        "id" => s,
        "sq" => s.clone() * s,
        "abs" => s.abs(),
        "softplus" => burn::tensor::activation::softplus(s, 1.0),
        o => return Err(Error::Unsupported(format!("scale: fn {o:?}"))),
    })
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let a =
        p.0.downcast_ref::<Args>()
            .ok_or_else(|| Error::Internal("ew: prep of another kernel".into()))?;
    let mut pa = parts(cx)?;
    let n = node(pa.g, m.root)?;
    let out = match n.op {
        "add" => Dyn::A2(pa.input(n, 0)?.a2()?.add(pa.input(n, 1)?.a2()?)),
        "id" => pa.input(n, 0)?.clone(),
        "scale" => {
            let xd = pa.input(n, 0)?;
            let last = match xd {
                Dyn::A3(t) => t.dims()[2],
                _ => xd.a2()?.dims()[1],
            };
            let x = pre(xd.a2()?, a, last)?;
            Dyn::A2(scale(x, a)?)
        }
        o => return Err(Error::Internal(format!("ew: op {o:?}"))),
    };
    pa.output(n, 0, out)?;
    Ok(Ran::Done)
}

/// V14-02. `x·by − b` (`b` cycled over the last dim `last`); neither: `x` as is.
fn pre(x: Tensor<2>, a: &Args, last: usize) -> Result<Tensor<2>> {
    let by = a.by.map(|v| v.unwrap_or((last as f32).sqrt()));
    let x = match by {
        Some(v) => x.mul_scalar(v),
        None => x,
    };
    let Some(b) = &a.b else {
        return Ok(x);
    };
    let [t, w] = x.dims();
    if b.dims()[0] != last || last == 0 || !w.is_multiple_of(last) {
        return Err(Error::Format(format!(
            "scale: b has {} values, last dim {last}",
            b.dims()[0]
        )));
    }
    Ok(x.reshape([t * (w / last), last])
        .sub(b.clone().reshape([1, last]))
        .reshape([t, w]))
}

/// `x · fn(s · mul)`, `s` cycled over its values along the flattened row (`[T, W]`, `W` a multiple
/// of `over`); without `s`, `x · fn(mul)`.
fn scale(x: Tensor<2>, a: &Args) -> Result<Tensor<2>> {
    let Some(s) = &a.s else {
        let alpha = match a.f.as_str() {
            "id" => a.mul,
            "sq" => a.mul * a.mul,
            "abs" => a.mul.abs(),
            "softplus" => konyok_ops::reference::softplus_one(a.mul),
            o => return Err(Error::Unsupported(format!("scale: fn {o:?}"))),
        };
        return Ok(x.mul_scalar(alpha));
    };
    let [t, w] = x.dims();
    let over = s.dims()[0];
    if over == 0 || !w.is_multiple_of(over) {
        return Err(Error::Format(format!(
            "scale: s has {over} values, row has {w}"
        )));
    }
    let alpha = apply(&a.f, s.clone().mul_scalar(a.mul))?;
    Ok(x.reshape([t * (w / over), over])
        .mul(alpha.reshape([1, over]))
        .reshape([t, w]))
}
