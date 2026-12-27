// SPDX-License-Identifier: Apache-2.0

//! Task B19a-index (T-B, H): brick `index`; accept `cargo test -p konyok-bricks --test b_index`.
//! Refusals in `infer` are `Error::Format` (helpers in `crate::attr`; unknown attrs refused).
//!
//! (qr a[T,Rq], x a[T,E]) -> idx[T,K]; state `Rows`; keys=own adds k a[T,dim]. Attrs: `heads`, `dim`, `top_k`, `ratio` (rows per
//! `ratio` positions, default 1), `row_w` (state row width, default dim), `off` (key offset in a row, default 0, off+dim <= row_w), `n_rot`
//! (even, 0 = no rope of q, default 0), `theta`, `cand_bs` + `cand_blocks` (both or neither), `keys` rows | own (own only with k), `pool` >= 1
//! (keys=own only). Weights `q[heads*dim, Rq]`, `proj[heads, E]`. Host idx value: u32 [T, 1+K] = count, then picked rows ascending
//! (padding u32::MAX). `eval` dispatches to `index_topk` (B19b), `index_keys` (B19c), `index_pool` (B19d).
//! Candidate blocks (keys=rows only; N07 re-spec): a node with `cand_bs` + `cand_blocks` and no `cand` input is the
//! source: its scores are not restricted and it exports a second output `picks` idx[T,cand_blocks] (u32 [T, 1+nb]:
//! count, block ids ascending; count 0 = no restriction), which may stay unbound. A node with a third input `cand`
//! idx[T,cand_blocks] (the source layer's picks) restricts its scores to those blocks.
//! Pools (keys=own + `pool`, qwen4exp QSA; N07 re-spec): inputs (x a[T,E], raw keys k a[T,dim]); weights `q[heads*dim, E]`,
//! `qn[dim]`, `kn[dim]` (no `proj`); attr `eps` (RMSNorm, default 1e-6, pool only); `top_k >= pool`; output idx[T, top_k/pool]:
//! the kept pools (count, pool ids ascending). `n_rot` ropes the FIRST n_rot dims here (NeoX), the last ones elsewhere.
//! Cross-layer rows (keys=rows; N07 re-spec): an optional last input `rows` ids[1], the version value of the `kv_compress`
//! (any layer) whose `Rows` state this node reads (the executor binds `st` to that state; ds index layers that are not KV
//! sources read the KV source's rows). `yarn` (keys=rows, n_rot > 0): the q rope is YaRN as the `rope` brick's attr.
//! `sel` (bool, keys=rows, off > 0; N07 re-spec): one more output `sel` a[T, top_k, off], last: outputs [idx, picks?, sel?].
//! Row t slot s = the first `off` values (the kv latent, not the key) of state row idx[t][1+s]; zero past the count.

use crate::attr;
use crate::attr::prelude::*;

const ATTRS: &[&str] = &[
    "heads",
    "dim",
    "top_k",
    "ratio",
    "row_w",
    "off",
    "n_rot",
    "theta",
    "cand_bs",
    "cand_blocks",
    "keys",
    "pool",
    "eps",
    "yarn",
    "sel",
];

#[derive(Debug)]
pub struct Index;

impl Plugin for Index {
    fn id(&self) -> &'static str {
        "index"
    }
}

/// The checked attrs of one `index` node (shared with the variant files).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Params {
    pub(crate) heads: usize,
    pub(crate) dim: usize,
    pub(crate) top_k: usize,
    pub(crate) ratio: usize,
    pub(crate) row_w: usize,
    pub(crate) off: usize,
    pub(crate) n_rot: usize,
    pub(crate) theta: f32,
    /// `(cand_bs, cand_blocks)`.
    pub(crate) cand: Option<(usize, usize)>,
    /// keys=own: the brick keeps its own key rows (from the third input).
    pub(crate) own: bool,
    /// keys=own: rows averaged per pooled key (`None` = not given).
    pub(crate) pool: Option<usize>,
    /// keys=own + pool: the RMSNorm eps of the pooled keys and the index queries.
    pub(crate) eps: f32,
    /// keys=rows: also output `sel` a[T, top_k, off] (the first `off` values of each picked row).
    pub(crate) sel: bool,
}

impl Params {
    pub(crate) fn of(a: &Attrs) -> Result<Params> {
        attr::only(a, ATTRS)?;
        let heads = attr::need(attr::int(a, "heads", 1, 1024)?, "heads")? as usize;
        let dim = attr::need(attr::int(a, "dim", 1, 65536)?, "dim")? as usize;
        let top_k = attr::need(attr::int(a, "top_k", 1, 1 << 24)?, "top_k")? as usize;
        let ratio = attr::int(a, "ratio", 1, 1024)?.unwrap_or(1) as usize;
        let row_w = attr::int(a, "row_w", 1, 1 << 20)?.map_or(dim, |v| v as usize);
        let off = attr::int(a, "off", 0, 1 << 20)?.unwrap_or(0) as usize;
        if off + dim > row_w {
            return Err(attr::bad(format!(
                "index: off {off} + dim {dim} > row_w {row_w}"
            )));
        }
        let n_rot = attr::int(a, "n_rot", 0, 65536)?.unwrap_or(0) as usize;
        if !n_rot.is_multiple_of(2) || n_rot > dim {
            return Err(attr::bad(format!(
                "index: n_rot {n_rot}: want even and <= dim {dim}"
            )));
        }
        let theta = attr::num(a, "theta")?.unwrap_or(10000.0);
        if theta <= 0.0 {
            return Err(attr::bad(format!("index: theta {theta}: want > 0")));
        }
        let cand = match (
            attr::int(a, "cand_bs", 1, 1 << 20)?,
            attr::int(a, "cand_blocks", 1, 1 << 20)?,
        ) {
            (Some(bs), Some(n)) => Some((bs as usize, n as usize)),
            (None, None) => None,
            _ => return Err(attr::bad("index: `cand_bs` and `cand_blocks` go together")),
        };
        let own = attr::word(a, "keys", &["rows", "own"])? == Some("own");
        let pool = attr::int(a, "pool", 1, 1 << 16)?.map(|v| v as usize);
        if pool.is_some() && !own {
            return Err(attr::bad("index: `pool` needs keys=own"));
        }
        let eps = attr::num(a, "eps")?;
        if eps.is_some() && pool.is_none() {
            return Err(attr::bad("index: `eps` needs keys=own and pool"));
        }
        let eps = eps.unwrap_or(1e-6);
        if eps <= 0.0 {
            return Err(attr::bad(format!("index: eps {eps}: want > 0")));
        }
        if a.get("yarn").is_some() && (own || n_rot == 0) {
            return Err(attr::bad("index: `yarn` needs keys=rows and n_rot > 0"));
        }
        let sel = attr::flag(a, "sel")?.unwrap_or(false);
        if sel && (own || off == 0) {
            return Err(attr::bad(
                "index: `sel` needs keys=rows and off > 0 (the row part before the key)",
            ));
        }
        if pool.is_some_and(|kp| top_k < kp) {
            return Err(attr::bad(
                "index: top_k must be >= pool (top_k / pool pools are kept)",
            ));
        }
        Ok(Params {
            heads,
            dim,
            top_k,
            ratio,
            row_w,
            off,
            n_rot,
            theta: theta as f32,
            cand,
            own,
            pool,
            eps: eps as f32,
            sel,
        })
    }
}

/// The ds rope (ggml NORMAL, adjacent pairs; ds:rope.rs) of the last `n_rot` dims of each `w`-wide head of `x`
/// at position `pos`, by the `rope` brick (so `yarn` means what it means there).
pub(crate) fn ds_rope(
    x: &mut [f32],
    w: usize,
    n_rot: usize,
    theta: f32,
    yarn: Option<&AttrVal>,
    pos: usize,
) -> Result<()> {
    let int = |v: usize| AttrVal::Val(Val::Int(v as i64));
    let mut at = vec![
        ("kind".to_string(), AttrVal::Lit("normal".into())),
        ("n_rot".to_string(), int(n_rot)),
        ("off".to_string(), int(w - n_rot)),
        (
            "theta".to_string(),
            AttrVal::Val(Val::Float(f64::from(theta))),
        ),
    ];
    if let Some(y) = yarn {
        at.push(("yarn".to_string(), y.clone()));
    }
    let p = u32::try_from(pos).map_err(|_| attr::bad("rope: position too large"))?;
    let ins = [
        HostVal::F32 {
            shape: vec![1, x.len() / w, w],
            data: x.to_vec(),
        },
        HostVal::U32 {
            shape: vec![1, 4],
            data: vec![p; 4],
        },
    ];
    let out = BrickRegistry::require("rope")?.eval(&Attrs(at), &ins, &[], None, &[])?;
    x.copy_from_slice(attr::f32s(&out[0])?.1);
    Ok(())
}

/// The one constant dim of an `a[T,W]` input.
fn width(t: &VTy) -> Result<u32> {
    match attr::row(t)?[..] {
        [w] => Ok(w),
        _ => Err(attr::bad(format!("index: input {t:?}: want a[T,W]"))),
    }
}

impl Brick for Index {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        let p = Params::of(a)?;
        if p.own && p.cand.is_some() {
            return Err(attr::bad("index: candidate blocks need keys=rows"));
        }
        let wt = |slot, shape: Vec<u64>| WTy {
            slot,
            shape,
            optional: false,
        };
        if let Some(kp) = p.pool {
            attr::kinds("index", ins, &[VKind::Act; 2])?;
            let e = u64::from(width(&ins[0])?);
            if width(&ins[1])? as usize != p.dim {
                return Err(attr::bad(format!(
                    "index: keys {:?}: want a[T,{}]",
                    ins[1], p.dim
                )));
            }
            let d = p.dim as u64;
            return Ok(Sig {
                outs: vec![attr::ty(VKind::Idx, &[(p.top_k / kp) as u32])],
                weights: vec![
                    wt("q", vec![(p.heads * p.dim) as u64, e]),
                    wt("qn", vec![d]),
                    wt("kn", vec![d]),
                ],
                state: Some(StateKind::rows(RowsPlace::Device, Some(1))),
            });
        }
        let has = |k: VKind| !p.own && ins.iter().skip(2).any(|t| t.kind == k);
        let (user, reads) = (has(VKind::Idx), has(VKind::Ids));
        let mut want = vec![VKind::Act; if p.own { 3 } else { 2 }];
        if user {
            want.push(VKind::Idx);
        }
        if reads {
            want.push(VKind::Ids);
        }
        attr::kinds("index", ins, &want)?;
        if reads && ins[want.len() - 1].dims[..] != [Dim::C(1)] {
            return Err(attr::bad(format!(
                "index: rows {:?}: want ids[1]",
                ins[want.len() - 1]
            )));
        }
        let (rq, e) = (u64::from(width(&ins[0])?), u64::from(width(&ins[1])?));
        if p.own && width(&ins[2])? as usize != p.dim {
            return Err(attr::bad(format!(
                "index: keys {:?}: want a[T,{}]",
                ins[2], p.dim
            )));
        }
        let mut outs = vec![attr::ty(VKind::Idx, &[p.top_k as u32])];
        match (p.cand, user) {
            (None, true) => {
                return Err(attr::bad(
                    "index: a `cand` input needs cand_bs and cand_blocks",
                ));
            }
            (Some((_, nb)), true) if attr::row(&ins[2])? != [nb as u32] => {
                return Err(attr::bad(format!(
                    "index: cand {:?}: want idx[T,{nb}]",
                    ins[2]
                )));
            }
            (Some((_, nb)), false) => outs.push(attr::ty(VKind::Idx, &[nb as u32])),
            _ => {}
        }
        if p.sel {
            outs.push(attr::ty(VKind::Act, &[p.top_k as u32, p.off as u32]));
        }
        Ok(Sig {
            outs,
            weights: vec![
                wt("q", vec![(p.heads * p.dim) as u64, rq]),
                wt("proj", vec![p.heads as u64, e]),
            ],
            state: Some(StateKind::rows(RowsPlace::Device, p.own.then_some(1))),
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
        let p = Params::of(a)?;
        match (p.own, p.pool) {
            (false, _) => super::index_topk::eval(a, ins, w, st, seqs),
            (true, None) => super::index_keys::eval(a, ins, w, st, seqs),
            (true, Some(_)) => super::index_pool::eval(a, ins, w, st, seqs),
        }
    }
}

konyok_core::register!(BrickRegistry, Index);
