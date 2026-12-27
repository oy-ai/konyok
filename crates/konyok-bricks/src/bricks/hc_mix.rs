// SPDX-License-Identifier: Apache-2.0

//! Task B17a-hc_mix (T-B, H): brick `hc_mix`; accept `cargo test -p konyok-bricks --test b_hc_mix`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! a[T,L,E] -> mix a[T,M], the three parts of a hyper-connection mix side by side. Attrs: `kind` sinkhorn |
//! indep | lowrank (default sinkhorn); `iters` 1..=64 (sinkhorn, required there, refused elsewhere);
//! `eps` > 0 (added to the gates, default 1e-6); `norm_eps` > 0 (rms eps of the flattened streams,
//! default 1e-6); `mag` > 0 (indep post gain, default 1; refused elsewhere); `rank` >= 1 (lowrank,
//! required there, refused elsewhere). Weights: sinkhorn `fn[(2+L)L, L*E]`, `base[(2+L)L]`, `scale[3]`,
//! mix = [pre(L) | post(L) | comb(L*L)], M = 2L+L^2; indep `fn[2L, L*E]`, `base[2L]`, `scale[2]`, mix = [pre | post];
//! lowrank (q MSL `q_hc_pre`, `q_hc_pre_dn`, `q_hc_upmix`; N07 re-spec) `norm[L*E]`, `down[rank, L*E]`,
//! `up[L*E, rank]`, `inject[L, L*E]`, mix = [gate (L*E, after the sigmoid) | post (L) = 2 sigmoid(inj / L)],
//! M = L*E+L (`norm_eps` is the per-stream rms eps there; `eps` unused). `eval` dispatches to
//! `hc_mix_sinkhorn` (B17b), `hc_mix_indep` (B17c), `hc_mix_lowrank` (B17d). Lowrank `post=false` (N07 re-spec 2:
//! the qwen4exp output and MTP heads, `inject: None`, the MSL's `do_inj = 0`): no `inject` weight, mix = [gate],
//! M = L*E (the head's collapse only; no hc_post follows). `post` is refused for the other kinds.

use crate::attr::{bad, f32s, flag, int, kinds, num, only, row, ty, weight, word};
use crate::attr::prelude::*;

#[derive(Debug)]
pub struct HcMix;

impl Plugin for HcMix {
    fn id(&self) -> &'static str {
        "hc_mix"
    }
}

/// The mix variant (`kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Sinkhorn,
    Indep,
    Lowrank,
}

/// The checked attrs of one `hc_mix` node.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cfg {
    pub kind: Kind,
    pub iters: usize,
    pub eps: f32,
    pub norm_eps: f32,
    pub mag: f32,
    /// Lowrank: the post part (the `inject` weight) is computed.
    pub post: bool,
    pub rank: usize,
}

const ATTRS: &[&str] = &["kind", "iters", "eps", "norm_eps", "mag", "rank", "post"];

fn positive(a: &Attrs, k: &str, default: f64) -> Result<f32> {
    match num(a, k)? {
        None => Ok(default as f32),
        Some(v) if v > 0.0 => Ok(v as f32),
        Some(v) => Err(bad(format!("hc_mix: attr `{k}` = {v}: want > 0"))),
    }
}

/// Reads and checks the attrs (kind-specific ones are required or refused per kind).
pub(crate) fn cfg(a: &Attrs) -> Result<Cfg> {
    only(a, ATTRS)?;
    let kind = match word(a, "kind", &["sinkhorn", "indep", "lowrank"])? {
        None | Some("sinkhorn") => Kind::Sinkhorn,
        Some("indep") => Kind::Indep,
        _ => Kind::Lowrank,
    };
    let iters = int(a, "iters", 1, 64)?;
    let rank = int(a, "rank", 1, i64::from(u32::MAX))?;
    let has_mag = a.get("mag").is_some();
    let (eps, norm_eps, mag) = (
        positive(a, "eps", 1e-6)?,
        positive(a, "norm_eps", 1e-6)?,
        positive(a, "mag", 1.0)?,
    );
    let refuse = |k: &str| Err(bad(format!("hc_mix: attr `{k}` is not for kind {kind:?}")));
    let need = |k: &str| Err(bad(format!("hc_mix: kind {kind:?} needs attr `{k}`")));
    let (iters, rank) = match (kind, iters, rank) {
        (Kind::Sinkhorn, None, _) => return need("iters"),
        (Kind::Lowrank, _, None) => return need("rank"),
        (Kind::Sinkhorn | Kind::Indep, _, Some(_)) => return refuse("rank"),
        (Kind::Indep | Kind::Lowrank, Some(_), _) => return refuse("iters"),
        (Kind::Sinkhorn, Some(i), None) => (i as usize, 0),
        (Kind::Indep, None, None) => (0, 0),
        (Kind::Lowrank, None, Some(r)) => (0, r as usize),
    };
    if has_mag && kind != Kind::Indep {
        return refuse("mag");
    }
    let post = flag(a, "post")?;
    if post.is_some() && kind != Kind::Lowrank {
        return refuse("post");
    }
    let post = post.unwrap_or(true);
    Ok(Cfg {
        kind,
        iters,
        eps,
        norm_eps,
        mag,
        rank,
        post,
    })
}

/// The signature for streams `[L, E]`.
fn sig(c: &Cfg, l: u32, e: u32) -> Result<Sig> {
    let over = || bad("hc_mix: sizes overflow");
    let (l, e, r) = (u64::from(l), u64::from(e), c.rank as u64);
    let d = l.checked_mul(e).ok_or_else(over)?;
    let nm = l.checked_add(2).and_then(|v| v.checked_mul(l));
    let nm = nm.ok_or_else(over)?;
    let (m, s): (u64, Vec<(&'static str, [u64; 2])>) = match c.kind {
        Kind::Sinkhorn => (
            nm,
            vec![("fn", [nm, d]), ("base", [nm, 0]), ("scale", [3, 0])],
        ),
        Kind::Indep => (
            2 * l,
            vec![("fn", [2 * l, d]), ("base", [2 * l, 0]), ("scale", [2, 0])],
        ),
        Kind::Lowrank if c.post => (
            d.checked_add(l).ok_or_else(over)?,
            vec![
                ("norm", [d, 0]),
                ("down", [r, d]),
                ("up", [d, r]),
                ("inject", [l, d]),
            ],
        ),
        Kind::Lowrank => (d, vec![("norm", [d, 0]), ("down", [r, d]), ("up", [d, r])]),
    };
    let weights = s.into_iter().map(|(slot, sh)| WTy {
        slot,
        shape: sh.into_iter().filter(|&v| v != 0).collect(),
        optional: false,
    });
    let m = u32::try_from(m).map_err(|_| over())?;
    Ok(Sig {
        outs: vec![ty(VKind::Act, &[m])],
        weights: weights.collect(),
        state: None,
    })
}

/// The streams `[L, E]` of the one input type.
fn streams(ins: &[VTy]) -> Result<(u32, u32)> {
    kinds("hc_mix", ins, &[VKind::Act])?;
    match row(&ins[0])?[..] {
        [l, e] if l > 0 && e > 0 => Ok((l, e)),
        _ => Err(bad(format!("hc_mix: want a[T,L,E], got {:?}", ins[0]))),
    }
}

/// One checked `eval` call: attrs, the input `[T, L, E]` and the weights decoded in slot order.
pub(crate) struct Prep<'a> {
    pub c: Cfg,
    pub t: usize,
    pub l: usize,
    pub e: usize,
    pub x: &'a [f32],
    pub w: Vec<Vec<f32>>,
}

/// Checks `eval`'s arguments against the signature of the input's type and decodes the weights.
pub(crate) fn prep<'a>(
    a: &Attrs,
    ins: &'a [HostVal],
    ws: &[Option<HostW<'_>>],
) -> Result<Prep<'a>> {
    let c = cfg(a)?;
    let [x] = ins else {
        return Err(bad("hc_mix: want one input"));
    };
    let (shape, x) = f32s(x)?;
    let &[t, l, e] = shape else {
        return Err(bad(format!(
            "hc_mix: input shape {shape:?}, want [T, L, E]"
        )));
    };
    let (Ok(lu @ 1..), Ok(eu @ 1..)) = (u32::try_from(l), u32::try_from(e)) else {
        return Err(bad("hc_mix: stream sizes empty or overflowing"));
    };
    let s = sig(&c, lu, eu)?;
    if ws.len() != s.weights.len() {
        return Err(bad(format!(
            "hc_mix: {} weights, want {}",
            ws.len(),
            s.weights.len()
        )));
    }
    let mut w = Vec::with_capacity(ws.len());
    for (got, want) in ws.iter().zip(&s.weights) {
        let got = got
            .as_ref()
            .ok_or_else(|| bad(format!("hc_mix: weight `{}` missing", want.slot)))?;
        if got.shape != want.shape.as_slice() {
            return Err(bad(format!(
                "hc_mix: weight `{}` shape {:?}, want {:?}",
                want.slot, got.shape, want.shape
            )));
        }
        w.push(weight(got)?);
    }
    Ok(Prep { c, t, l, e, x, w })
}

impl Brick for HcMix {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let c = cfg(a)?;
        let (l, e) = streams(ins)?;
        sig(&c, l, e)
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        match cfg(a)?.kind {
            Kind::Sinkhorn => super::hc_mix_sinkhorn::eval(a, ins, w, st, seqs),
            Kind::Indep => super::hc_mix_indep::eval(a, ins, w, st, seqs),
            Kind::Lowrank => super::hc_mix_lowrank::eval(a, ins, w, st, seqs),
        }
    }
}

konyok_core::register!(BrickRegistry, HcMix);
