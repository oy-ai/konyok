// SPDX-License-Identifier: Apache-2.0

//! Task B07-glu (T-B, H): brick `glu`; accept `cargo test -p konyok-bricks --test b_glu`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (g, u) → a, both of one type (the activated half first). Attrs: `fn` swiglu | geglu |
//! geglu_tanh (required). Eval: `konyok_ops::reference::{swiglu(g, u), geglu_erf(g, u), geglu_tanh(g, u)}`.
//! Reference: konyok-ops `tensor.rs::glu`.
//! DB2 attr `merged: true` (BX-glu): one input `a[T,(K,)2W]` → `a[T,(K,)W]`; the first half of
//! each row is the activated one (`GluProj::Fused`, gemma4 `ffn_gate_up_exps`).
//! Attr `clamp` (N07 re-spec; swiglu only; a number, default 0 = off): when `clamp > 1e-6`,
//! `g = min(g, clamp)` (upper bound only) and `u = clamp(u, -clamp, clamp)` before
//! `silu(g) · u`; at or below 1e-6 no clamp (the engines' `lim > 1e-6`). Same math in all three
//! engines at 4c1df10: ds:model.rs:881–887 (experts `{a}.swiglu_clamp_exp[il]`, shared expert
//! `{a}.swiglu_clamp_shexp[il]`, ds:hparams.rs:246–247), ds:metal/msl.rs:1140, 2118, 2254, 2377;
//! hy:model.rs:337–341 (experts only, `{a}.swiglu_clamp_exp` per layer, default 0,
//! hy:hparams.rs:115; the shared expert is unclamped, model.rs:381); dspark
//! ds:metal/dspark.rs:299–300 (`dflash.swiglu_clamp_exp`, `dflash.swiglu_clamp_shexp` falling back
//! to the exp array) on the same MSL kernels.

use crate::attr::prelude::*;
use konyok_ir::ty::{Dim, VKind};

use crate::attr::{bad, f32s, flag, kinds, need, num, only, row, word};

#[derive(Debug)]
pub struct Glu;

const FNS: &[&str] = &["swiglu", "geglu", "geglu_tanh"];

impl Plugin for Glu {
    fn id(&self) -> &'static str {
        "glu"
    }
}

/// The `clamp` attr as the active limit (`None` = off: absent or `<= 1e-6`); swiglu only.
fn clamp(a: &Attrs, f: &str) -> Result<Option<f32>> {
    match num(a, "clamp")? {
        Some(_) if f != "swiglu" => {
            Err(bad(format!("glu: attr `clamp` with fn {f} (swiglu only)")))
        }
        Some(c) if (c as f32) > 1e-6 => Ok(Some(c as f32)),
        _ => Ok(None),
    }
}

impl Brick for Glu {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["fn", "merged", "clamp"])?;
        let f = need(word(a, "fn", FNS)?, "fn")?;
        clamp(a, f)?;
        let merged = flag(a, "merged")?.unwrap_or(false);
        if merged {
            kinds("glu", ins, &[VKind::Act])?;
        } else {
            kinds("glu", ins, &[VKind::Act, VKind::Act])?;
            if ins[0] != ins[1] {
                return Err(bad(format!(
                    "glu: inputs {:?} and {:?} differ",
                    ins[0], ins[1]
                )));
            }
        }
        row(&ins[0])?;
        let mut out = ins[0].clone();
        if merged {
            let Some(Dim::C(w)) = out.dims.last_mut() else {
                return Err(bad("glu: merged input wants a constant last dim"));
            };
            if *w % 2 != 0 {
                return Err(bad(format!("glu: merged last dim {w} is odd")));
            }
            *w /= 2;
        }
        Ok(Sig {
            outs: vec![out],
            weights: vec![],
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let _ = (w, st, seqs);
        let f = need(word(a, "fn", FNS)?, "fn")?;
        let lim = clamp(a, f)?;
        let merged = flag(a, "merged")?.unwrap_or(false);
        let (shape, mut g, mut u): (Vec<usize>, Vec<f32>, Vec<f32>) = if merged {
            let [x] = ins else {
                return Err(bad("glu: merged wants one input"));
            };
            let (shape, x) = f32s(x)?;
            let w2 = *shape.last().ok_or_else(|| bad("glu: scalar input"))?;
            if w2 % 2 != 0 {
                return Err(bad(format!("glu: merged last dim {w2} is odd")));
            }
            let half = w2 / 2;
            let g = x
                .chunks(w2)
                .flat_map(|r| r[..half].iter().copied())
                .collect();
            let u = x
                .chunks(w2)
                .flat_map(|r| r[half..].iter().copied())
                .collect();
            let mut shape = shape.to_vec();
            if let Some(last) = shape.last_mut() {
                *last = half;
            }
            (shape, g, u)
        } else {
            let [g, u] = ins else {
                return Err(bad("glu: want two inputs"));
            };
            let (shape, g) = f32s(g)?;
            let (_, u) = f32s(u)?;
            (shape.to_vec(), g.to_vec(), u.to_vec())
        };
        if let Some(lim) = lim {
            g.iter_mut().for_each(|v| *v = v.min(lim));
            u.iter_mut().for_each(|v| *v = v.clamp(-lim, lim));
        }
        let mut out = vec![0.0; g.len()];
        match f {
            "swiglu" => konyok_ops::reference::swiglu(&g, &u, &mut out)?,
            "geglu" => konyok_ops::reference::geglu_erf(&g, &u, &mut out)?,
            _ => konyok_ops::reference::geglu_tanh(&g, &u, &mut out)?,
        }
        Ok(vec![HostVal::F32 { shape, data: out }])
    }
}

konyok_core::register!(BrickRegistry, Glu);
