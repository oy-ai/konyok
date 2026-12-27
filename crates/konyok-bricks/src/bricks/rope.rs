// SPDX-License-Identifier: Apache-2.0

//! Task B10-rope (T-B, H): brick `rope`; accept `cargo test -p konyok-bricks --test b_rope`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,H,D] (, pos ids[T,4]) → a[T,H,D]. Attrs: `kind` neox | normal | multi | imrope (default
//! neox; imrope = multi with interleaved sections); `n_rot` even, 2..=D (default D); `theta` > 0
//! (default 10000); `sections` 1 to 4 ints ≥ 0, padded with 0 to 4, sum in 1..=n_rot/2: required for
//! multi / imrope, refused otherwise. `freqs` (bool, default false): `true` adds the required weight
//! `freqs[n_rot/2]` (not for multi / imrope); the angle of pair `i` at position `p` is
//! `p · theta^(−2i/n_rot) / freqs[i]`, in f64, then cos / sin in f32 (gemma4 `lib.rs::Rope`).
//! M3 (B10x): `off` 0..=D−n_rot (default 0): the rotated dims are `off..off+n_rot` of each head;
//! `inverse` (bool): the angle's sign flips; kind `grid` (opset-1 amendment, ggml GGML_ROPE_TYPE_VISION,
//! ds:vision/msl.rs `v_rope`): NeoX pairs `(i, i + n_rot/2)`, `sections` (summing to n_rot/2) contiguous
//! as `multi`, pair `i` with index `k` inside section `s` turns by `pos[s] · theta^(−2k/(n_rot/2))` in
//! f32: konyok-attn `RopeKind::Grid` (the one implementation; the brick only maps attrs); the pos input is
//! required; `yarn` = factor, beta_fast, beta_slow, n_ctx_orig (factor > 0,
//! beta_fast > beta_slow > 0, n_ctx_orig ≥ 1): YaRN with ext_factor 1 and freq_scale 1/factor, its magnitude
//! cancelled. `inverse` and `yarn` are neox / normal only and not with `freqs`; they rotate by ds:rope.rs
//! `Rope::{cache, apply}` (ggml `rope_yarn`). The pos input may be `ids[T,4]` or `pos[T,4]`.
//! Eval: every head of row `r` rotated by `konyok_attn::rope::rope_ref(&RopeParams { kind, n_rot,
//! theta, freq_scale: 1.0 }, FreqConvention::Hf, pos, head)` (`freqs`: by the angle above); `pos` = row `r` of the pos input, else
//! the text position `pos0 + (r − rows.start)` of the sequence holding `r` (a row in no sequence is an
//! error). Reference: konyok-attn `rope.rs::{apply, cos_sin}`.

use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams, RopePos, rope_ref, text_pos};
use crate::attr::prelude::*;

use crate::attr::{bad, f32s, flag, int, ints, kinds, num, only, row, u32s, weight, word};

const KINDS: &[&str] = &["neox", "normal", "multi", "imrope", "grid"];

/// Kind `grid`: its sections must cover the `n_rot/2` pairs.
fn grid(p: &RopeParams) -> Result<bool> {
    match &p.kind {
        RopeKind::Grid { sections } => {
            if sections.iter().sum::<u32>() as usize != p.n_rot / 2 {
                return Err(bad(format!(
                    "attr `sections` = {sections:?}: kind grid wants a sum of {}",
                    p.n_rot / 2
                )));
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The rope of heads of width `d`: attrs checked, `RopeParams` and the `freqs` flag built.
fn params(a: &Attrs, d: u32) -> Result<(RopeParams, bool)> {
    only(
        a,
        &[
            "kind", "n_rot", "theta", "sections", "freqs", "off", "inverse", "yarn",
        ],
    )?;
    let n_rot = int(a, "n_rot", 0, i64::from(d))?.unwrap_or(i64::from(d));
    if n_rot < 2 || n_rot % 2 != 0 {
        return Err(bad(format!(
            "attr `n_rot` = {n_rot}: want an even number in 2..={d}"
        )));
    }
    let theta = num(a, "theta")?.unwrap_or(10_000.0);
    if theta <= 0.0 {
        return Err(bad(format!("attr `theta` = {theta}: want a number > 0")));
    }
    let sections = ints(a, "sections", 0, i64::from(u32::MAX))?;
    let kind = match (word(a, "kind", KINDS)?.unwrap_or("neox"), sections) {
        ("neox", None) => RopeKind::Neox,
        ("normal", None) => RopeKind::Normal,
        (k @ ("neox" | "normal"), Some(_)) => {
            return Err(bad(format!("attr `sections`: not for kind {k}")));
        }
        (k, None) => return Err(bad(format!("attr `sections`: required for kind {k}"))),
        (k, Some(list)) => {
            if list.len() > 4 {
                return Err(bad("attr `sections`: at most 4 values"));
            }
            let mut s = [0u32; 4];
            for (slot, v) in s.iter_mut().zip(list) {
                *slot = u32::try_from(v).map_err(|_| bad("attr `sections`: value too large"))?;
            }
            let total: u64 = s.iter().map(|&x| u64::from(x)).sum();
            if total == 0 || total > (n_rot / 2) as u64 {
                return Err(bad(format!(
                    "attr `sections` = {s:?}: want a sum in 1..={}",
                    n_rot / 2
                )));
            }
            if k == "grid" {
                RopeKind::Grid { sections: s }
            } else {
                RopeKind::Multi {
                    sections: s,
                    interleaved: k == "imrope",
                }
            }
        }
    };
    let freqs = flag(a, "freqs")?.unwrap_or(false);
    if freqs && matches!(kind, RopeKind::Multi { .. } | RopeKind::Grid { .. }) {
        return Err(bad("attr `freqs`: not for kind multi / imrope / grid"));
    }
    let p = RopeParams {
        kind,
        n_rot: n_rot as usize,
        theta: theta as f32,
        freq_scale: 1.0,
    };
    Ok((p, freqs))
}

/// The M3 attrs: `(off, inverse, yarn)`, checked against the rope `p` of heads of width `d`.
fn ext(a: &Attrs, d: u32, p: &RopeParams, freqs: bool) -> Result<(usize, bool, Option<[f32; 4]>)> {
    let off = int(a, "off", 0, i64::from(d))?.unwrap_or(0) as usize;
    if off + p.n_rot > d as usize {
        return Err(bad(format!("attr `off` = {off}: off + n_rot exceeds {d}")));
    }
    let inverse = flag(a, "inverse")?.unwrap_or(false);
    let yarn = match a.get("yarn") {
        None => None,
        Some(AttrVal::Val(Val::List(vs))) if vs.len() == 4 => {
            let mut y = [0f32; 4];
            for (o, v) in y.iter_mut().zip(vs) {
                *o = match v {
                    Val::Int(i) => *i as f32,
                    Val::Float(f) if f.is_finite() => *f as f32,
                    _ => return Err(bad("attr `yarn`: want 4 numbers")),
                };
            }
            let [f, bf, bs, ctx] = y;
            if f <= 0.0 || bs <= 0.0 || bf <= bs || ctx < 1.0 || ctx.fract() != 0.0 {
                return Err(bad(format!(
                    "attr `yarn` = {y:?}: want factor > 0, beta_fast > beta_slow > 0, n_ctx_orig >= 1"
                )));
            }
            Some(y)
        }
        Some(_) => {
            return Err(bad(
                "attr `yarn`: want factor, beta_fast, beta_slow, n_ctx_orig",
            ));
        }
    };
    if (inverse || yarn.is_some())
        && (freqs || matches!(p.kind, RopeKind::Multi { .. } | RopeKind::Grid { .. }))
    {
        return Err(bad(
            "attrs `inverse`, `yarn`: neox / normal only, not with `freqs`",
        ));
    }
    Ok((off, inverse, yarn))
}

/// ds:rope.rs `corr_dim` (4c1df10).
fn corr_dim(n_dims: usize, n_ctx_orig: i32, n_rot: f32, base: f32) -> f32 {
    n_dims as f32 * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

/// ds:rope.rs `Rope::new` + `Rope::cache`: `(cos, sin)` per pair at position `p`; `yarn` = None is
/// ext_factor 0, freq_scale 1; `sin_sign` −1 = inverse.
fn yarn_cache(
    n_dims: usize,
    base: f32,
    yarn: Option<[f32; 4]>,
    p: i64,
    sin_sign: f32,
) -> Vec<(f32, f32)> {
    let [factor, beta_fast, beta_slow, n_ctx_orig] = yarn.unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let (freq_scale, ext_factor) = if yarn.is_some() {
        (1.0 / factor, 1.0)
    } else {
        (1.0, 0.0)
    };
    let attn_factor = if ext_factor == 0.0 {
        1.0
    } else {
        1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln())
    };
    let mut corr = [0f32; 2];
    if yarn.is_some() {
        let start = corr_dim(n_dims, n_ctx_orig as i32, beta_fast, base).floor();
        let end = corr_dim(n_dims, n_ctx_orig as i32, beta_slow, base).ceil();
        corr = [start.max(0.0), end.min((n_dims - 1) as f32)];
    }
    let theta_scale = base.powf(-2.0 / n_dims as f32);
    let mut theta = p as f32;
    let mut out = Vec::with_capacity(n_dims / 2);
    for i0 in (0..n_dims).step_by(2) {
        let theta_extrap = theta;
        let theta_interp = freq_scale * theta_extrap;
        let mut th = theta_interp;
        let mut mscale = attn_factor;
        if ext_factor != 0.0 {
            let y = ((i0 / 2) as f32 - corr[0]) / (corr[1] - corr[0]).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let ramp_mix = ramp * ext_factor;
            th = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
        }
        out.push((th.cos() * mscale, th.sin() * mscale * sin_sign));
        theta *= theta_scale;
    }
    out
}

/// Neox / normal rotation of one head with the per-pair divisor `ff` (gemma4 `Rope`): the angle is
/// `pos · theta^(−2i/n_rot) / ff[i]` in f64, cos / sin in f32.
fn rotate_freqs(p: &RopeParams, theta: f64, ff: &[f32], pos: i64, x: &mut [f32]) {
    let half = p.n_rot / 2;
    for (i, &fi) in ff.iter().enumerate() {
        let inv = theta.powf(-2.0 * i as f64 / p.n_rot as f64);
        let ang = pos as f64 * inv / f64::from(fi);
        let (c, s) = (ang.cos() as f32, ang.sin() as f32);
        let (a, b) = match p.kind {
            RopeKind::Normal => (2 * i, 2 * i + 1),
            _ => (i, i + half),
        };
        let (x0, x1) = (x[a], x[b]);
        x[a] = x0 * c - x1 * s;
        x[b] = x0 * s + x1 * c;
    }
}

#[derive(Debug)]
pub struct Rope;

impl Plugin for Rope {
    fn id(&self) -> &'static str {
        "rope"
    }
}

impl Brick for Rope {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let want: &[VKind] = match ins.len() {
            1 => &[VKind::Act],
            2 if ins[1].kind == VKind::Pos => &[VKind::Act, VKind::Pos],
            2 => &[VKind::Act, VKind::Ids],
            _ => return Err(bad("rope: inputs a[, ids]")),
        };
        kinds("rope", ins, want)?;
        let dims = row(&ins[0])?;
        let &[_, d] = dims.as_slice() else {
            return Err(bad(format!("rope: {:?} is not [T, H, D]", ins[0])));
        };
        if ins.len() == 2 && ins[1].dims.as_slice() != [Dim::T, Dim::C(4)] {
            return Err(bad("rope: pos must be ids[T, 4]"));
        }
        let (p, freqs) = params(a, d)?;
        ext(a, d, &p, freqs)?;
        if grid(&p)? && ins.len() != 2 {
            return Err(bad("rope: kind grid needs the pos input"));
        }
        let weights = if freqs {
            vec![WTy {
                slot: "freqs",
                shape: vec![(p.n_rot / 2) as u64],
                optional: false,
            }]
        } else {
            Vec::new()
        };
        Ok(Sig {
            outs: vec![ins[0].clone()],
            weights,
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
        let _ = st;
        let (x, pos) = match ins {
            [x] => (x, None),
            [x, p] => (x, Some(p)),
            _ => return Err(bad("rope: inputs a[, ids]")),
        };
        let (shape, data) = f32s(x)?;
        let &[t, h, d] = shape else {
            return Err(bad(format!("rope: shape {shape:?} is not [T, H, D]")));
        };
        let d32 = u32::try_from(d).map_err(|_| bad("rope: head dim too large"))?;
        let (p, freqs) = params(a, d32)?;
        let (off, inverse, yarn) = ext(a, d32, &p, freqs)?;
        grid(&p)?;
        let ff = match w.first().and_then(Option::as_ref) {
            Some(wv) if freqs => {
                let ff = weight(wv)?;
                if ff.len() != p.n_rot / 2 {
                    return Err(bad(format!(
                        "rope: freqs has {} values, want {}",
                        ff.len(),
                        p.n_rot / 2
                    )));
                }
                Some(ff)
            }
            None if freqs => return Err(bad("rope: freqs weight missing")),
            _ => None,
        };
        let theta = num(a, "theta")?.unwrap_or(10_000.0);
        let pos: Vec<RopePos> = match pos {
            None => (0..t)
                .map(|r| {
                    let s = seqs
                        .iter()
                        .find(|s| s.rows.contains(&r))
                        .ok_or_else(|| bad(format!("rope: row {r} is in no sequence")))?;
                    Ok(text_pos((s.pos0 + r - s.rows.start) as i64))
                })
                .collect::<Result<_>>()?,
            Some(p) => {
                let (ps, pv) = u32s(p)?;
                if ps != [t, 4] {
                    return Err(bad(format!("rope: pos shape {ps:?} is not [{t}, 4]")));
                }
                pv.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| c.map(i64::from))
                    .collect()
            }
        };
        let mut out = data.to_vec();
        let half = p.n_rot / 2;
        for (i, head) in out.chunks_mut(d).enumerate() {
            let head = &mut head[off..];
            match &ff {
                Some(ff) => rotate_freqs(&p, theta, ff, pos[i / h][0], head),
                None if inverse || yarn.is_some() => {
                    let sign = if inverse { -1.0 } else { 1.0 };
                    let c = yarn_cache(p.n_rot, p.theta, yarn, pos[i / h][0], sign);
                    for (j, &(c, s)) in c.iter().enumerate() {
                        let (a, b) = match p.kind {
                            RopeKind::Normal => (2 * j, 2 * j + 1),
                            _ => (j, j + half),
                        };
                        let (x0, x1) = (head[a], head[b]);
                        head[a] = x0 * c - x1 * s;
                        head[b] = x0 * s + x1 * c;
                    }
                }
                None => rope_ref(&p, FreqConvention::Hf, pos[i / h], head)?,
            }
        }
        Ok(vec![HostVal::F32 {
            shape: shape.to_vec(),
            data: out,
        }])
    }
}

konyok_core::register!(BrickRegistry, Rope);
