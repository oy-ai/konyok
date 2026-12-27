// SPDX-License-Identifier: Apache-2.0

//! Task B17e-hc_collapse (T-B, H): brick `hc_collapse`; accept `cargo test -p konyok-bricks --test b_hc_collapse`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (x a[T,L,E], mix a[T,M]) -> a[T,E], the pre-weighted sum of the streams; or x alone with `lane` (0..L, required
//! then) -> a copy of that stream; `lane` also takes a mix (2L or 2L+L^2) and ignores it (N07 re-spec 2: ds layer
//! 0, `ds_hc_pre_norm` mode 0 binds the attention mix and reads stream 0). M is 2L or 2L+L^2 (pre is the first L
//! values). `kind=lowrank` (q MSL `q_hc_pre` + `q_hc_upmix`; N07 re-spec): mix M = L*E+L ([gate | post]) or L*E
//! ([gate], hc_mix `post=false`, the heads), weight
//! `norm[L*E]`, attr `norm_eps` > 0 (default 1e-6, lowrank only): xn_s = rms_norm(x_s) * norm_s per stream,
//! out = (1/L) * sum_s xn_s * gate_s.

use crate::attr::{bad, f32s, int, num, only, row, ty, weight, word};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct HcCollapse;

impl Plugin for HcCollapse {
    fn id(&self) -> &'static str {
        "hc_collapse"
    }
}

/// One lane, the pre-weighted sum, or the lowrank gated sum (its rms eps).
#[derive(Clone, Copy)]
enum Form {
    Lane(usize),
    Pre,
    Lowrank(f32),
}

/// The streams `[L, E]` of `x` and the form (a lane with no mix, else by `kind` and the mix width M).
fn check(a: &Attrs, ins: &[VTy]) -> Result<(u32, u32, Form)> {
    only(a, &["lane", "kind", "norm_eps"])?;
    let low = word(a, "kind", &["lowrank"])?.is_some();
    let eps = match num(a, "norm_eps")? {
        Some(_) if !low => return Err(bad("hc_collapse: `norm_eps` is for kind=lowrank")),
        Some(v) if v > 0.0 => v as f32,
        Some(v) => return Err(bad(format!("hc_collapse: norm_eps = {v}: want > 0"))),
        None => 1e-6,
    };
    let x = ins.first().ok_or_else(|| bad("hc_collapse: no input"))?;
    let [l, e] = row(x)?[..] else {
        return Err(bad(format!("hc_collapse: x {x:?}, want a[T,L,E]")));
    };
    if x.kind != VKind::Act || l == 0 || e == 0 {
        return Err(bad(format!("hc_collapse: x {x:?}, want a[T,L,E]")));
    }
    let lane = int(a, "lane", 0, i64::from(l) - 1)?;
    let le = u64::from(l) * u64::from(e);
    match (lane, &ins[1..]) {
        (Some(_), _) if low => Err(bad(
            "hc_collapse: `lane` and kind=lowrank exclude each other",
        )),
        (None, [m]) if low && m.kind == VKind::Act => match row(m)?[..] {
            [w] if [le + u64::from(l), le].contains(&u64::from(w)) => {
                Ok((l, e, Form::Lowrank(eps)))
            }
            _ => Err(bad(format!(
                "hc_collapse: mix {m:?}, want a[T,L*E+L] or a[T,L*E]"
            ))),
        },
        (Some(k), []) => Ok((l, e, Form::Lane(k as usize))),
        (lane, [m]) if m.kind == VKind::Act => {
            let (l2, sq) = (u64::from(l) * 2, u64::from(l) * u64::from(l));
            match row(m)?[..] {
                [w] if u64::from(w) == l2 || u64::from(w) == l2 + sq => match lane {
                    Some(k) => Ok((l, e, Form::Lane(k as usize))),
                    None => Ok((l, e, Form::Pre)),
                },
                _ => Err(bad(format!(
                    "hc_collapse: mix {m:?}, want a[T,2L] or a[T,2L+L^2]"
                ))),
            }
        }
        _ => Err(bad("hc_collapse: want (x, mix) or x with `lane`")),
    }
}

impl Brick for HcCollapse {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let (l, e, form) = check(a, ins)?;
        let weights = match form {
            Form::Lowrank(_) => vec![WTy {
                slot: "norm",
                shape: vec![u64::from(l) * u64::from(e)],
                optional: false,
            }],
            _ => vec![],
        };
        Ok(Sig {
            outs: vec![ty(VKind::Act, &[e])],
            weights,
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        _: Option<&mut HostState>,
        _: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let (shape, x) = f32s(ins.first().ok_or_else(|| bad("hc_collapse: no input"))?)?;
        let &[nt, hc, n] = shape else {
            return Err(bad(format!(
                "hc_collapse: x shape {shape:?}, want [T, L, E]"
            )));
        };
        let tys: Vec<VTy> = ins
            .iter()
            .map(|v| {
                f32s(v).map(|(s, _)| {
                    s.iter()
                        .map(|&d| u32::try_from(d).unwrap_or(u32::MAX))
                        .collect::<Vec<_>>()
                })
            })
            .map(|s| s.map(|s| ty(VKind::Act, s.get(1..).unwrap_or(&[]))))
            .collect::<Result<_>>()?;
        let (_, _, form) = check(a, &tys)?;
        if x.len() != nt * hc * n {
            return Err(bad("hc_collapse: x data and shape disagree"));
        }
        if let Form::Lane(k) = form {
            let out = (0..nt).flat_map(|t| x[(t * hc + k) * n..(t * hc + k + 1) * n].to_vec());
            return Ok(vec![HostVal::F32 {
                shape: vec![nt, n],
                data: out.collect(),
            }]);
        }
        let (ms, pre) = f32s(&ins[1])?;
        let m = ms[1];
        if ms[0] != nt || pre.len() != nt * m {
            return Err(bad("hc_collapse: x and mix sizes disagree"));
        }
        if let Form::Lowrank(eps) = form {
            let norm = match w {
                [Some(nw)] if nw.shape == [(hc * n) as u64] => weight(nw)?,
                _ => return Err(bad("hc_collapse: kind=lowrank wants weight norm[L*E]")),
            };
            return Ok(vec![HostVal::F32 {
                shape: vec![nt, n],
                data: lowrank(x, pre, &norm, [nt, hc, n, m], eps),
            }]);
        }
        let mut out = vec![0f32; nt * n];
        for t in 0..nt {
            let o = &mut out[t * n..(t + 1) * n];
            for h in 0..hc {
                let w = pre[t * m + h];
                let xs = &x[(t * hc + h) * n..(t * hc + h + 1) * n];
                if h == 0 {
                    for (o, v) in o.iter_mut().zip(xs) {
                        *o = v * w;
                    }
                } else {
                    for (o, v) in o.iter_mut().zip(xs) {
                        *o += v * w;
                    }
                }
            }
        }
        Ok(vec![HostVal::F32 {
            shape: vec![nt, n],
            data: out,
        }])
    }
}

/// q MSL: `q_hc_pre` (per-stream rms norm times `norm`), `q_hc_upmix` (cur = (1/L) sum_s xn_s * gate_s);
/// the gate is the first L*E values of the mix row, after the sigmoid.
fn lowrank(x: &[f32], mix: &[f32], norm: &[f32], [nt, hc, n, m]: [usize; 4], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; nt * n];
    for t in 0..nt {
        let o = &mut out[t * n..(t + 1) * n];
        for s in 0..hc {
            let xr = &x[(t * hc + s) * n..(t * hc + s + 1) * n];
            let ss: f32 = xr.iter().map(|v| v * v).sum();
            let sc = 1.0 / (ss / n as f32 + eps).sqrt();
            let g = &mix[t * m + s * n..t * m + (s + 1) * n];
            for i in 0..n {
                o[i] += (xr[i] * sc) * norm[s * n + i] * g[i];
            }
        }
        o.iter_mut().for_each(|v| *v *= 1.0 / hc as f32);
    }
    out
}

konyok_core::register!(BrickRegistry, HcCollapse);
