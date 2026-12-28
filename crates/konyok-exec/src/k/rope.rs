// SPDX-License-Identifier: Apache-2.0

//! Task K07 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`): `rope`
//! → per sequence `LightOps::rope` on the head-major rows at positions `text_pos(pos0 + j)`
//! (`layers.rs:509–513`); `RopeParams` from attrs as `model.rs:273–282` (`multi` →
//! `RopeParams::qwen35(n_rot, theta, sections)`, `neox`, `normal`). Output token-major `A3 [T, H,
//! D]`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_rope` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.
//!
//! KX-rope (M2b DB2): `freqs: true` (weight `freqs[n_rot/2]`): the angle of pair i is
//! `pos · theta^(−2i/n_rot) / freqs[i]` in f64, cos / sin in f32, as the brick (`bricks/rope.rs`
//! `rotate_freqs`, gemma4 `g4:lib.rs:332–339`), neox or normal pairing. Kinds as the brick:
//! `multi` = contiguous sections, `imrope` = interleaved (qwen35); for the text positions of this
//! kernel both give the same angles. The guard refuses what this kernel does not do: `off`,
//! `inverse`, `yarn`, kind `grid` (a pos input: `k_rope_pos`), other attrs.

use crate::eager::prelude::*;
use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams, text_pos};

eager_kernels! {
    K_ROPE = "k_rope", single("rope", 1), 0, false, None;
}

/// A `freqs` device table: positions, device, cos, sin (`[positions · n_rot/2]`).
type FreqTable = (usize, burn::tensor::Device, Tensor<1>, Tensor<1>);

/// The per-pair divisors of `freqs: true` (`None` without), and their device tables (R03-pos).
struct Pre {
    freqs: Option<Vec<f32>>,
    tables: std::sync::Mutex<Vec<FreqTable>>,
}

/// Whether a `rope` node's attrs turn on `freqs: true`: the angle of pair i is then divided by
/// the learned divisor `freqs[i]`.
pub(crate) fn freqs_on(a: &Attrs) -> bool {
    matches!(a.get("freqs"), Some(AttrVal::Val(Val::Bool(true))))
}

fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    node(cx.g, m.root).is_ok_and(|n| {
        let a = &n.attrs;
        let known = a.0.iter().all(|(k, v)| match k.as_str() {
            "kind" | "n_rot" | "theta" | "sections" | "freqs" => true,
            "off" => matches!(v, AttrVal::Val(Val::Int(0))),
            "inverse" => matches!(v, AttrVal::Val(Val::Bool(false))),
            _ => false,
        });
        let multi = matches!(text(a, "kind"), Ok("multi" | "imrope"));
        known && params(a).is_ok() && !(multi && freqs_on(a))
    })
}

/// `model.rs:273-282`: `imrope` (the MDF name) is the qwen35 interleaved mrope
/// (`RopeParams::qwen35`), `multi` the contiguous sections of the brick (for text positions both
/// give the same angles), `neox` and `normal` plain pairs.
fn params(a: &Attrs) -> Result<RopeParams> {
    let n_rot = int(a, "n_rot")? as usize;
    let theta = float(a, "theta")? as f32;
    let sections = |k: &str| -> Result<[u32; 4]> {
        let Some(AttrVal::Val(Val::List(vs))) = a.get("sections") else {
            return Err(Error::Format(format!(
                "rope `{k}`: attr `sections` missing"
            )));
        };
        let mut s = [0u32; 4];
        for (o, v) in s.iter_mut().zip(vs) {
            *o = v.as_f64().map_or(0, |x| x as u32);
        }
        Ok(s)
    };
    let kind = match text(a, "kind")? {
        "neox" => RopeKind::Neox,
        "normal" => RopeKind::Normal,
        "imrope" => return Ok(RopeParams::qwen35(n_rot, theta, sections("imrope")?)),
        "multi" => RopeKind::Multi {
            sections: sections("multi")?,
            interleaved: false,
        },
        k => return Err(Error::Unsupported(format!("rope kind {k:?}"))),
    };
    Ok(RopeParams {
        kind,
        n_rot,
        theta,
        freq_scale: 1.0,
    })
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let freqs = if freqs_on(&n.attrs) {
        let half = int(&n.attrs, "n_rot")? as usize / 2;
        let wi = weight(n, "freqs")?
            .ok_or_else(|| Error::Format("rope: freqs weight missing".into()))?;
        Some(loader(ld)?.dense(wi, half)?)
    } else {
        None
    };
    Ok(Prep(Box::new(Pre {
        freqs,
        tables: std::sync::Mutex::new(Vec::new()),
    })))
}

/// The `freqs` angles of positions `pos0 .. pos0 + len`, `[len · n_rot/2]` row-major (the brick's
/// `rotate_freqs`: f64 angle, f32 cos / sin).
fn freq_angles(rp: &RopeParams, ff: &[f32], pos0: usize, len: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rp.n_rot / 2;
    let (mut cos, mut sin) = (
        Vec::with_capacity(len * half),
        Vec::with_capacity(len * half),
    );
    for p in pos0..pos0 + len {
        for (i, &fi) in ff.iter().enumerate() {
            let inv = f64::from(rp.theta).powf(-2.0 * i as f64 / rp.n_rot as f64);
            let ang = p as f64 * inv / f64::from(fi);
            cos.push(ang.cos() as f32);
            sin.push(ang.sin() as f32);
        }
    }
    (cos, sin)
}

/// `freqs`: `x [1, h, len, d]` at positions `pos0..` rotated with the per-pair divisors `ff` (the
/// brick's `rotate_freqs`: f64 angle, f32 cos / sin; neox or normal pairing).
fn rotate_freqs(rp: &RopeParams, ff: &[f32], x: Tensor<4>, pos0: usize) -> Tensor<4> {
    let len = x.dims()[2];
    let half = rp.n_rot / 2;
    let (cos, sin) = freq_angles(rp, ff, pos0, len);
    let dev = x.device();
    let ct = Tensor::<4>::from_data(TensorData::new(cos, [1, 1, len, half]), &dev);
    let st = Tensor::<4>::from_data(TensorData::new(sin, [1, 1, len, half]), &dev);
    rotate_by(rp, x, ct, st)
}

/// R03-pos: [`rotate_freqs`] of one decode token in a step being recorded or replayed: the angle
/// row is gathered on the device at the step buffer's position from a table of every position
/// (built once per node and device with [`freq_angles`], so the same bits), not uploaded from the
/// host, where a recording would keep it. `None` outside such a step.
fn rotate_freqs_step(
    pre: &Pre,
    rp: &RopeParams,
    ff: &[f32],
    x: &Tensor<4>,
    pos0: usize,
) -> Result<Option<Tensor<4>>> {
    if x.dims()[2] != 1 || !konyok_ops::graph::persistent() {
        return Ok(None);
    }
    let dev = x.device();
    let Some(step) = konyok_ops::step::active(&dev, pos0) else {
        return Ok(None);
    };
    let half = rp.n_rot / 2;
    let need = (pos0 + 1).max(konyok_attn::rope::reserved_positions());
    let mut tables = pre
        .tables
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let found = tables
        .iter()
        .find(|t| t.0 >= need && t.1 == dev)
        .map(|t| (t.2.clone(), t.3.clone()));
    let (c, sn) = match found {
        Some(t) => t,
        None => {
            let n = need.next_power_of_two().max(4096);
            let (cos, sin) = freq_angles(rp, ff, 0, n);
            let c = Tensor::<1>::from_data(TensorData::new(cos, [n * half]), &dev);
            let sn = Tensor::<1>::from_data(TensorData::new(sin, [n * half]), &dev);
            tables.push((n, dev.clone(), c.clone(), sn.clone()));
            (c, sn)
        }
    };
    let n = c.dims()[0] / half;
    let idx = step.narrow(0, konyok_ops::step::POS, 1);
    let row = |t: Tensor<1>| {
        t.reshape([n, half])
            .select(0, idx.clone())
            .reshape([1, 1, 1, half])
    };
    Ok(Some(rotate_by(rp, x.clone(), row(c), row(sn))))
}

/// The rotation of `x [b, h, len, d]` by the angles `ct`, `st` (`[1, 1, len, n_rot/2]`).
fn rotate_by(rp: &RopeParams, x: Tensor<4>, ct: Tensor<4>, st: Tensor<4>) -> Tensor<4> {
    let [b, h, len, d] = x.dims();
    let half = rp.n_rot / 2;
    let rot = x.clone().narrow(3, 0, rp.n_rot);
    let normal = matches!(rp.kind, RopeKind::Normal);
    let (x0, x1) = if normal {
        let r = rot.reshape([b, h, len * half, 2]);
        (
            r.clone().narrow(3, 0, 1).reshape([b, h, len, half]),
            r.narrow(3, 1, 1).reshape([b, h, len, half]),
        )
    } else {
        (rot.clone().narrow(3, 0, half), rot.narrow(3, half, half))
    };
    let y0 = x0.clone() * ct.clone() - x1.clone() * st.clone();
    let y1 = x0 * st + x1 * ct;
    let rotated = if normal {
        Tensor::cat(
            vec![
                y0.reshape([b, h, len * half, 1]),
                y1.reshape([b, h, len * half, 1]),
            ],
            3,
        )
        .reshape([b, h, len, rp.n_rot])
    } else {
        Tensor::cat(vec![y0, y1], 3)
    };
    if rp.n_rot == d {
        rotated
    } else {
        Tensor::cat(vec![rotated, x.narrow(3, rp.n_rot, d - rp.n_rot)], 3)
    }
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_rope: foreign prep".into()))?;
    let mut pa = parts(cx)?;
    let g = pa.g;
    let n = node(g, m.root)?;
    let rp = params(&n.attrs)?;
    let Dyn::A3(x) = pa.input(n, 0)?.clone() else {
        return Err(Error::Internal("rope: input is not [T, H, D]".into()));
    };
    let [t, h, d] = x.dims();
    let mut outs = Vec::new();
    for s in pa.pass.seqs {
        let len = s.rows.len();
        let pos: Vec<_> = (s.pos0..s.pos0 + len).map(|p| text_pos(p as i64)).collect();
        let xs = x.clone().narrow(0, s.rows.start, len).swap_dims(0, 1);
        let xs = xs.reshape([1, h, len, d]);
        let ys = if let Some(ff) = &pre.freqs {
            match rotate_freqs_step(pre, &rp, ff, &xs, s.pos0)? {
                Some(y) => y,
                None => rotate_freqs(&rp, ff, xs, s.pos0),
            }
        } else if matches!(rp.kind, RopeKind::Normal) {
            crate::eager::lightops::rope_tensor(
                &rp,
                FreqConvention::for_profile(pa.pass.ops.profile),
                xs,
                &pos,
            )?
        } else {
            pa.pass.ops.rope(&rp, xs, &pos)?
        };
        outs.push(ys.reshape([h, len, d]).swap_dims(0, 1));
    }
    if outs.iter().map(|o| o.dims()[0]).sum::<usize>() != t {
        return Err(Error::Internal("rope: rows outside every sequence".into()));
    }
    pa.output(n, 0, Dyn::A3(Tensor::cat(outs, 0)))?;
    Ok(Ran::Done)
}

/// The `RopeParams` of a `rope` node's attrs (the replay key: `crate::replay`, R02).
pub(crate) fn rope_params(a: &Attrs) -> Result<RopeParams> {
    params(a)
}
