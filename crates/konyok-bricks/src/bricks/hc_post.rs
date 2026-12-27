// SPDX-License-Identifier: Apache-2.0

//! Task B17f-hc_post (T-B, H): brick `hc_post`; accept `cargo test -p konyok-bricks --test b_hc_post`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (x a[T,L,E], y a[T,E], mix a[T,M]) -> a[T,L,E]. No attrs. M = 2L+L^2 (sinkhorn): out[d] = post[d]*y +
//! sum_s comb[d + L*s]*x[s]; M = 2L (indep): out[d] = x[d] + post[d]*y. Attr `kind=lowrank` (N07 re-spec, q
//! MSL `q_hc_pre` with `post`): M = L*E+L ([gate | post]), out[d] = x[d] + post[d]*y with post at L*E.

use crate::attr::{bad, f32s, kinds, only, row, ty, word};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct HcPost;

impl Plugin for HcPost {
    fn id(&self) -> &'static str {
        "hc_post"
    }
}

/// `(L, E, M, where post starts for the x + post*y form)` of (x a[T,L,E], y a[T,E], mix a[T,M]):
/// M = 2L+L^2 (sinkhorn, None), 2L (indep, L) or with kind=lowrank L*E+L (L*E).
fn check(a: &Attrs, ins: &[VTy]) -> Result<(usize, usize, usize, Option<usize>)> {
    only(a, &["kind"])?;
    let low = word(a, "kind", &["lowrank"])?.is_some();
    kinds("hc_post", ins, &[VKind::Act; 3])?;
    let (x, y, m) = (row(&ins[0])?, row(&ins[1])?, row(&ins[2])?);
    match (&x[..], &y[..], &m[..]) {
        (&[l, e], &[ye], &[mw]) if l > 0 && e > 0 && ye == e => {
            let (l, e, mw) = (l as usize, e as usize, mw as usize);
            if low && mw == l * e + l {
                Ok((l, e, mw, Some(l * e)))
            } else if !low && mw == 2 * l {
                Ok((l, e, mw, Some(l)))
            } else if !low && mw == 2 * l + l * l {
                Ok((l, e, mw, None))
            } else {
                Err(bad(format!(
                    "hc_post: mix width {mw}, want 2L or 2L+L^2, or L*E+L with kind=lowrank (L = {l})"
                )))
            }
        }
        _ => Err(bad("hc_post: want x a[T,L,E], y a[T,E], mix a[T,M]")),
    }
}

impl Brick for HcPost {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        check(a, ins)?;
        Ok(Sig {
            outs: vec![ins[0].clone()],
            weights: vec![],
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        _: &[Option<HostW<'_>>],
        _: Option<&mut HostState>,
        _: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let [x, y, mix] = ins else {
            return Err(bad("hc_post: want three inputs"));
        };
        let ((xs, res), (_, cur), (_, mix)) = (f32s(x)?, f32s(y)?, f32s(mix)?);
        let tys: Vec<VTy> = ins
            .iter()
            .map(|v| f32s(v).map(|(s, _)| s.iter().map(|&d| u32::try_from(d).unwrap_or(u32::MAX))))
            .map(|s| s.map(|s| ty(VKind::Act, &s.skip(1).collect::<Vec<_>>())))
            .collect::<Result<_>>()?;
        let (hc, n, m, post) = check(a, &tys)?;
        let nt = xs[0];
        if res.len() != nt * hc * n || cur.len() != nt * n || mix.len() != nt * m {
            return Err(bad("hc_post: rows of x, y and mix disagree"));
        }
        let mut out = vec![0f32; nt * hc * n];
        if let Some(po) = post {
            out.copy_from_slice(res);
            for t in 0..nt {
                for h in 0..hc {
                    let p = mix[t * m + po + h];
                    let xh = &mut out[(t * hc + h) * n..(t * hc + h + 1) * n];
                    xh.iter_mut()
                        .zip(&cur[t * n..(t + 1) * n])
                        .for_each(|(o, c)| *o += c * p);
                }
            }
            return Ok(vec![HostVal::F32 {
                shape: xs.to_vec(),
                data: out,
            }]);
        }
        for t in 0..nt {
            for d in 0..hc {
                let p = mix[t * m + hc + d];
                let o = &mut out[(t * hc + d) * n..(t * hc + d + 1) * n];
                for (o, c) in o.iter_mut().zip(&cur[t * n..(t + 1) * n]) {
                    *o = c * p;
                }
                for s in 0..hc {
                    let cm = mix[t * m + 2 * hc + d + hc * s];
                    let r = &res[(t * hc + s) * n..(t * hc + s + 1) * n];
                    for (o, r) in o.iter_mut().zip(r) {
                        *o += r * cm;
                    }
                }
            }
        }
        Ok(vec![HostVal::F32 {
            shape: xs.to_vec(),
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, HcPost);
