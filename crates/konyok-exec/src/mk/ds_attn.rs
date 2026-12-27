// SPDX-License-Identifier: Apache-2.0

//! Task S-ds-4 (S, T-S): the ds attention kernels (`ds:metal/mod.rs` `forward_chunk` at
//! `4c1df10`, lines `1687–1905`): q / kv, the compressor, the indexer and top-k, the attention
//! and the output projection of one layer.
//!
//! - `ds_attn` (root = the block's `linear` `wo_b`): `wo_b(wo_a(derope(attend(rope_q(..q..),
//!   index(qr, h, ..), sel))))`, the attention of a top-k source layer (`attn_ix`, `attn_pick`,
//!   `attn_cand`); the index node is exported (a later layer's `attn_sel` reads its picks, rule
//!   8);
//! - `ds_attn_sel` (same root, `attend(q, ix, sel)` over an earlier layer's index value): the
//!   other compressed layers (`attn_sel`). The plan's single pattern with `Opt(index)` cannot
//!   work under the reverse-topological tiler: a later `attn_sel` layer, tiled first, would take
//!   its source layer's indexer. The guards split the two by the indexer's layer;
//! - `ds_attn_win` (same root): the window-only attention (`attn_win`, `attend(q)`);
//! - `ds_attn_kv` (root `kv_append`): the key path `kv_append(rope_k(kv_norm(view(wkv(h)))))`,
//!   and `ds_attn_comp` (root `kv_compress`). They emit nothing: the engine encodes them inside
//!   the layer's attention (`gemv2_qa_kv`, `qa_kv` / `qkv_post`, `comp_finish`), so the
//!   `ds_attn` / `ds_attn_win` match of the same layer finds them by layer and state
//!   ([`k_path`], [`compressor`]) and its fragments emit them. Nothing reads these nodes' outputs
//!   (the version outputs of `kv_append` / `kv_compress` stay unbound until M4-C0b threads them),
//!   so no pattern rooted at `wo_b` can reach them.
//!
//! Fragments (H, T-M), in the engine's order: F-ds-09 `ds_attn_qkv` (`1687–1717`), F-ds-10
//! `ds_attn_comp` (`1718–1751`), F-ds-11 `ds_attn_idx` (`1752–1807`), F-ds-12 `ds_attn_topk`
//! (`1808–1825`), F-ds-13 `ds_attn_run` (`1838–1893`), F-ds-14 `ds_attn_out` (`1894–1905`).
//! Lines `1826–1837` (`mode_of`, `amode`, `selb`, `cntb`) and the locals of `forward_chunk`'s
//! head the lines read are the prologue ([`prologue`]): pure functions of the layer ([`AttnP`]),
//! `p0` and `nt`.
//!
//! Substitution table (`mk/ds.rs`) plus, for this kernel: a local of `forward_chunk` the lines
//! read and do not define → `c.st.<name>` (`n`, `hd`, `nh`, `eps`, `row_w`, `nblk`, `fuse`,
//! `cand_on`, `cand_in`, `need`, `mma_idx`, `nmax`, `amode`, `fd`, `ns`, `ch`, `mma`, `pl`,
//! `ncomp`, `total`; `cand_ready && hp.cand_src < il` is `c.st.cand_in`, `mode_of.insert(..)` is
//! dropped), `il` → `c.p.il`, `ratio` → `c.p.ratio`, `rw` → `c.p.rw`, `p0` / `nt` →
//! `e.step().p0` / `.nt`, `self.max_t` → `c.st.max_t`, `kc` / `self.seq.kc[il]` → `c.p.kc`,
//! `self.seq.skv[&il]` / `ssc` / `rows[&il]` → `c.p.skv` / `c.p.ssc` / `c.p.rows`,
//! `self.seq.rows[&src]` → `c.p.rows_src`, `self.seq.sel[&il]` and `self.seq.sel[&tsrc]` →
//! `c.p.sel` (the `(picks, counts)` of the index value this layer's attention reads), the
//! buffers the head of `forward_chunk` clones from `self.act` (`cur`, `qr_raw`, `qr`, `kvr`, `q`,
//! `ao`, `oa`, `att`, `iq`, `iw`, `score`, `blist`) → `c.a.<field>`, the block-list offset
//! `off` → `c.st.blk_off`, and the pipelines `p_rms`, `p_qkv`, `p_qakv`, `p_attn`,
//! `p_attn_mh`, `p_comp`, `p_score`, `p_topk` → a `let p_x = e.pso("<entry>")?;` at the top of
//! the fragment (the entries of `1555–1571`; `p_topk`: `ds_topk_v0` when `c.k.idx_v0`).

use super::ds::{self, Act, Cx, DsEnc, Hp, Knobs, SeqPart, ds_kernels};
use super::seam::op;
use super::shared_ds::AttnNodes;
use super::{ds_attn_comp, ds_attn_idx, ds_attn_out, ds_attn_qkv, ds_attn_run, ds_attn_topk};
use crate::plan::cx::{B, PlanLoad, Wt};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, Prep};
use konyok_ir::{Graph, Match, NodeId, Pat, SelectCx, ValId};
use std::sync::Arc;

/// `rope_q(view(wq_b(q_a_norm(wq_a(h)))))`.
const Q: Pat = op(
    "rope",
    &[op(
        "view",
        &[op(
            "linear",
            &[op(
                "rms_norm",
                &[op("linear", &[Pat::Any("h")], "wq_a")],
                "q_a_norm",
            )],
            "wq_b",
        )],
        "q_view",
    )],
    "rope_q",
);

/// The indexer of an index source (`attn_ix`, `attn_pick`, `attn_cand`: `[qr, h]` or `[qr, h,
/// picks]`), exported: a later `attn_sel` layer reads its picks.
const INDEX: Pat = Pat::Op {
    brick: "index",
    args: &[Pat::Any("qr"), Pat::Any("h"), Pat::Rest],
    bind: "index",
    export: true,
};

/// `wo_b(wo_a(derope(o)))` over the attention `o`.
macro_rules! out {
    ($attend:expr) => {
        op(
            "linear",
            &[op("linear", &[op("rope", $attend, "derope")], "wo_a")],
            "wo_b",
        )
    };
}

/// The attention of a top-k source layer: `attend(q, index(..), sel)`.
pub const P_ATTN: Pat = out!(&[op("attend", &[Q, INDEX, Pat::Any("sel")], "attn")]);

/// The attention of a layer that reads an earlier layer's picks: `attend(q, ix, sel)`.
pub const P_ATTN_SEL: Pat = out!(&[op("attend", &[Q, Pat::Any("ix"), Pat::Any("sel")], "attn",)]);

/// The window attention: `attend(q)`.
pub const P_ATTN_WIN: Pat = out!(&[op("attend", &[Q], "attn")]);

/// The key path into the layer's KV state.
pub const P_KV: Pat = op(
    "kv_append",
    &[op(
        "rope",
        &[op(
            "rms_norm",
            &[op(
                "view",
                &[op("linear", &[Pat::Any("h")], "wkv")],
                "kv_view",
            )],
            "kv_norm",
        )],
        "rope_k",
    )],
    "kv_append",
);

/// The compressor of a KV source layer.
pub const P_COMP: Pat = op("kv_compress", &[Pat::Any("h")], "compressor");

ds_kernels! {
    K_ATTN = "ds_attn", P_ATTN, 10;
    K_ATTN_SEL = "ds_attn_sel", P_ATTN_SEL, 10;
    K_ATTN_WIN = "ds_attn_win", P_ATTN_WIN, 10;
    K_ATTN_KV = "ds_attn_kv", P_KV, 10;
    K_ATTN_COMP = "ds_attn_comp", P_COMP, 10;
}

/// The layer's parameters and state buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct AttnP {
    pub il: usize,
    /// `hp.ratios[il]`.
    pub ratio: usize,
    /// `hp.kv_src[il]`, `hp.topk_src[il]` (`-1`: window layer).
    pub src: i32,
    pub tsrc: i32,
    /// `rope_words(&self.m.layers[il].rope)`.
    pub rw: [u64; 7],
    /// The layer's raw keys (`self.seq.kc[il]`).
    pub kc: B,
    /// A KV source's compressor state: pending kv and scores, the compressed rows (else unset).
    pub skv: B,
    pub ssc: B,
    pub rows: B,
    /// The compressed rows the attention reads (`self.seq.rows[&src]`; unset on a window layer).
    pub rows_src: B,
    /// `(picks, counts)` of the index value the attention reads (`self.seq.sel[&tsrc]`).
    pub sel: (B, B),
}

/// The layer's weights (the engine's `LayerW` fields the lines read).
#[derive(Debug, Clone, PartialEq)]
pub struct AttnL {
    pub wq_a: Wt,
    pub wkv: Wt,
    pub q_a_norm: B,
    pub kv_norm: B,
    pub wq_b: Wt,
    pub sinks: B,
    pub wo_a: Wt,
    pub wo_b: Wt,
    pub comp_wkv: Option<Wt>,
    pub comp_wgate: Option<Wt>,
    pub comp_norm: Option<B>,
    pub idx_k: Option<Wt>,
    pub idx_k_norm: Option<B>,
    pub idx_q_b: Option<Wt>,
    pub idx_proj: Option<Wt>,
}

/// The engine's locals at this layer ([`prologue`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AttnSt {
    pub n: usize,
    pub hd: usize,
    pub nh: usize,
    /// `fb(hp.eps)`.
    pub eps: u64,
    pub row_w: usize,
    pub nblk: usize,
    pub max_t: usize,
    pub fuse: bool,
    /// Candidate blocks are on for this chunk (`1508–1511`).
    pub cand_on: bool,
    /// The top-k source of this layer runs its indexer (`1757`, at the source's ratio).
    pub need: bool,
    /// The candidate blocks of `cand_src` are ready and apply here (`cand_ready && cand_src < il`).
    pub cand_in: bool,
    /// Indexer scores on the matrix units (`1777`).
    pub mma_idx: bool,
    /// Compressed rows visible to the chunk's last token (`(p0 + nt) / ratio`).
    pub nmax: usize,
    /// The attention mode: 0 window only, 1 every compressed row, 2 the top-k picks.
    pub amode: u64,
    /// `pl`, `ncomp`, `total` of `1843–1849`.
    pub pl: usize,
    pub ncomp: usize,
    pub total: usize,
    /// The split-key kernel, its chunk and chunk count (`1852–1858`).
    pub fd: bool,
    pub ch: usize,
    pub ns: usize,
    /// Prefill attention on the matrix units (`1874`).
    pub mma: bool,
    /// The block list entry of a compressing layer (`1733–1736`).
    pub blk_off: usize,
}

pub type AttnCx = Cx<AttnP, AttnL, AttnSt>;

/// Some token of `p0..p0 + nt` sees more than `idx_topk` compressed rows of a layer of ratio `r`
/// (`1757`: the top-k source runs its indexer).
pub fn need_at(hp: &Hp, r: usize, p0: usize, nt: usize) -> bool {
    r != 0 && (0..nt).any(|t| (p0 + t + 1) / r > hp.idx_topk)
}

/// `cand_on` (`1508–1511`).
pub fn cand_on(hp: &Hp, p0: usize, nt: usize) -> bool {
    hp.cand_src >= 0 && {
        let r = (hp.ratios[hp.cand_src as usize] as usize).max(1);
        ((p0 + nt) / r).div_ceil(hp.cand_bs) > hp.cand_topk_blocks
    }
}

/// The engine's loop-carried and head locals at layer `p.il` for a step of `nt` rows at `p0`:
/// an attention reads the top-k picks when its source ran the indexer (`need`), else every
/// compressed row; the candidate blocks are ready once `cand_src` ran it with them on.
pub fn prologue(
    hp: &Hp,
    k: &Knobs,
    p: &AttnP,
    p0: usize,
    nt: usize,
    max_t: usize,
    max_ctx: usize,
) -> AttnSt {
    let il = p.il;
    let ratio = p.ratio;
    let ratio_of = |j: i32| {
        usize::try_from(j)
            .ok()
            .and_then(|j| hp.ratios.get(j))
            .map_or(0, |&r| r as usize)
    };
    let cand_on = cand_on(hp, p0, nt);
    let need = ratio != 0 && need_at(hp, ratio_of(p.tsrc), p0, nt);
    let cs = hp.cand_src;
    let cand_ready_at_cs = cs >= 0
        && cand_on
        && hp.topk_src.get(cs as usize) == Some(&cs)
        && need_at(hp, ratio_of(cs), p0, nt);
    let cand_in = cand_ready_at_cs && cs < il as i32;
    let amode = match (ratio, need) {
        (0, _) => 0,
        (_, true) => 2,
        _ => 1,
    };
    let pl = p0 + nt;
    let ncomp = match (ratio, amode) {
        (0, _) | (_, 0) => 0,
        (_, 1) => pl / ratio,
        _ => hp.idx_topk,
    };
    let total = pl.min(hp.n_swa) + ncomp;
    let fd = k.attn_splits > 0 && nt <= ds::ATTN_FD_T && (amode == 2 || total >= k.attn_fd_min);
    let (ch, ns) = if fd {
        let ch = total
            .div_ceil(k.attn_splits)
            .next_multiple_of(8)
            .clamp(k.attn_ch_min, 64);
        (ch, total.div_ceil(ch))
    } else {
        (0, 0)
    };
    let slot = hp
        .kv_src
        .iter()
        .enumerate()
        .filter(|&(j, &s)| s == j as i32 && j < il)
        .count();
    let blk_off = slot * max_t * 4
        + if nt == 1 && max_t >= 2 {
            (p0 % 2) * 4
        } else {
            0
        };
    AttnSt {
        n: hp.n_embd,
        hd: hp.head_dim,
        nh: hp.n_head,
        eps: ds::fb(hp.eps),
        row_w: hp.head_dim + hp.idx_dim,
        nblk: max_ctx / hp.cand_bs.max(1) + 1,
        max_t,
        fuse: k.fuse,
        cand_on,
        need,
        cand_in,
        mma_idx: nt >= k.idx_mma && hp.idx_heads == 32 && hp.idx_dim.is_multiple_of(8),
        nmax: pl.checked_div(ratio).unwrap_or(0),
        amode,
        pl,
        ncomp,
        total,
        fd,
        ch,
        ns,
        mma: !fd && nt > ds::GEMV_T && k.attn_mma,
        blk_off,
    }
}

fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let g = cx.g;
    let layer = |n: Option<NodeId>| n.and_then(|n| g.nodes.get(n as usize)?.layer);
    let attn = ds::bound(m, "attn").ok();
    let ix_layer = || {
        let ix = attn.and_then(|a| g.nodes.get(a as usize)?.ins.get(1).copied())?;
        layer(writer(g, ix))
    };
    super::dsp::flavor(g) == super::dsp::Flavor::Ds
        && match k.id {
            "ds_attn" => layer(ds::bound(m, "index").ok()) == layer(attn),
            "ds_attn_sel" => ix_layer().is_some() && ix_layer() != layer(attn),
            _ => true,
        }
}

fn in_at(g: &Graph, n: NodeId, j: usize) -> Result<ValId> {
    ds::node(g, n)?
        .ins
        .get(j)
        .copied()
        .ok_or_else(|| Error::Internal(format!("node n{n} has no input {j}")))
}

fn writer(g: &Graph, v: ValId) -> Option<NodeId> {
    g.vals.get(v as usize)?.src
}

/// The key path of the layer whose attention node is `attn` (the `kv_append` on the same
/// state): `(kv_append, wkv, kv_norm)`.
pub fn k_path(g: &Graph, attn: NodeId) -> Result<(NodeId, NodeId, NodeId)> {
    let st = ds::node(g, attn)?.state;
    let app = g
        .nodes
        .iter()
        .position(|n| n.op == "kv_append" && st.is_some() && n.state == st)
        .ok_or_else(|| Error::Format("ds_attn: no kv_append on the attention's state".into()))?
        as NodeId;
    let rope_k = writer(g, in_at(g, app, 0)?)
        .ok_or_else(|| Error::Format("ds_attn: kv_append input".into()))?;
    let norm = writer(g, in_at(g, rope_k, 0)?)
        .ok_or_else(|| Error::Format("ds_attn: rope_k input".into()))?;
    let view = writer(g, in_at(g, norm, 0)?)
        .ok_or_else(|| Error::Format("ds_attn: kv_norm input".into()))?;
    let wkv = writer(g, in_at(g, view, 0)?)
        .ok_or_else(|| Error::Format("ds_attn: kv view input".into()))?;
    Ok((app, wkv, norm))
}

/// The compressor of layer `il`, if it is a KV source.
pub fn compressor(g: &Graph, il: usize) -> Option<NodeId> {
    g.nodes
        .iter()
        .position(|n| n.op == "kv_compress" && n.layer == Some(il as u32))
        .map(|i| i as NodeId)
}

/// Adds `w`'s GEMV format to the ds library (the engine's `gemv_f`, `ds:metal/mod.rs:600–606`).
pub fn need_gemv(ld: &mut PlanLoad, w: &Wt) {
    if let Some(f) = w.fmt {
        let v = &mut ld.fmts("ds").gemv;
        if !v.contains(&f) {
            v.push(f);
        }
    }
}

/// A weight no `prepare` bound (the engine's field of a layer that has none).
pub fn wt_unset() -> Wt {
    Wt {
        buf: ds::unset(),
        fmt: None,
        ty: 0,
        k: 0,
        rows: 0,
        n_expert: 0,
        rb: 0,
    }
}

fn layer_of(g: &Graph, n: NodeId) -> Result<usize> {
    usize::try_from(ds::layer(ds::node(g, n)?))
        .map_err(|_| Error::Format("ds_attn: a node outside the layers".into()))
}

fn prepare(k: &K, m: &Match, lc: &mut LoadCx<'_>) -> Result<Prep> {
    if matches!(k.id, "ds_attn_kv" | "ds_attn_comp") {
        return Ok(Prep(Box::new(())));
    }
    let g = lc.g;
    let ld = ds::plan_load(lc)?;
    let hp = Arc::new(Hp::of(ld)?);
    let kn = Knobs::from_env();
    let nodes = AttnNodes::of(g, m)?;
    let il = layer_of(g, nodes.attend)?;
    let ratio = hp.ratios.get(il).copied().unwrap_or(0) as usize;
    let (src, tsrc) = (hp.kv_src[il], hp.topk_src[il]);
    let mut a = Act::default();
    a.io(ld);
    nodes.bind_values(ld, &hp, g, m, &mut a)?;
    a.apart = Act::scratch(ld, &hp, "apart")?;
    a.xa = Act::scratch(ld, &hp, "xa")?;
    a.oa_tmp = Act::scratch(ld, &hp, "oa_tmp")?;
    let vec = |ld: &mut PlanLoad, n: NodeId, s: &str| ds::vecw(ld, n, s);
    let mut l = AttnL {
        wq_a: ds::wt(ld, nodes.query_down, "w")?,
        wkv: ds::wt(ld, nodes.key, "w")?,
        q_a_norm: vec(ld, nodes.query_norm, "g")?,
        kv_norm: vec(ld, nodes.key_norm, "g")?,
        wq_b: ds::wt(ld, nodes.query_up, "w")?,
        sinks: vec(ld, nodes.attend, "sinks")?,
        wo_a: ds::wt(ld, nodes.output_down, "w")?,
        wo_b: ds::wt(ld, nodes.output_up, "w")?,
        comp_wkv: None,
        comp_wgate: None,
        comp_norm: None,
        idx_k: None,
        idx_k_norm: None,
        idx_q_b: None,
        idx_proj: None,
    };
    let st_of = |n: NodeId| -> Result<u32> {
        ds::node(g, n)?
            .state
            .ok_or_else(|| Error::Format(format!("ds_attn: node n{n} has no state")))
    };
    let kc = SeqPart::Kc.buf(ld, &hp, st_of(nodes.attend)?, il);
    let u = ds::unset;
    let (mut skv, mut ssc, mut rows, mut rows_src, mut sel) = (u(), u(), u(), u(), (u(), u()));
    if let Some(c) = compressor(g, il).filter(|_| ratio != 0 && src == il as i32) {
        let cs = st_of(c)?;
        skv = SeqPart::Skv.buf(ld, &hp, cs, il);
        ssc = SeqPart::Ssc.buf(ld, &hp, cs, il);
        rows = SeqPart::Rows.buf(ld, &hp, cs, il);
        l.comp_wkv = Some(ds::wt(ld, c, "w")?);
        l.comp_wgate = ld.wt_opt(c, "gate")?;
        l.comp_norm = Some(vec(ld, c, "g")?);
        l.idx_k = Some(ds::wt(ld, c, "idx_k")?);
        l.idx_k_norm = Some(vec(ld, c, "idx_k_norm")?);
        a.blist = Act::scratch(ld, &hp, "blist")?;
    }
    if ratio != 0 {
        let ix = in_at(g, nodes.attend, 1)?;
        let idx = writer(g, ix).ok_or_else(|| Error::Format("ds_attn: index value".into()))?;
        let srcl = usize::try_from(src).map_err(|_| Error::Format("ds_attn: kv source".into()))?;
        rows_src = SeqPart::Rows.buf(ld, &hp, st_of(idx)?, srcl);
        let pk = (hp.idx_topk * 4) as u64;
        sel = (ld.val(ix, 0, "sel", pk), ld.val(ix, 1, "selc", 4));
        if let Ok(ixn) = ds::bound(m, "index") {
            l.idx_q_b = Some(ds::wt(ld, ixn, "q")?);
            l.idx_proj = Some(ds::wt(ld, ixn, "proj")?);
            a.iq = Act::scratch(ld, &hp, "iq")?;
            a.iw = Act::scratch(ld, &hp, "iw")?;
            a.iqh = Act::scratch(ld, &hp, "iqh")?;
            a.score = Act::scratch(ld, &hp, "score")?;
            for f in ["bsc", "bsel", "bkeep"] {
                let b = Act::scratch(ld, &hp, f)?;
                match f {
                    "bsc" => a.bsc = b,
                    "bsel" => a.bsel = b,
                    _ => a.bkeep = b,
                }
            }
            a.bcnt = Act::scratch(ld, &hp, "bcnt")?;
        }
    }
    for w in [&l.wq_a, &l.wq_b, &l.wkv, &l.wo_a, &l.wo_b] {
        need_gemv(ld, w);
    }
    for w in [&l.comp_wkv, &l.comp_wgate, &l.idx_q_b, &l.idx_proj]
        .into_iter()
        .flatten()
    {
        need_gemv(ld, w);
    }
    let rw = ds::rope_words(&hp.rope(il));
    let p = AttnP {
        il,
        ratio,
        src,
        tsrc,
        rw,
        kc,
        skv,
        ssc,
        rows,
        rows_src,
        sel,
    };
    let c: AttnCx = Cx {
        hp,
        p,
        l,
        a,
        k: kn,
        st: AttnSt::default(),
    };
    Ok(Prep(Box::new((c, ld.max_t(), ld.max_ctx()))))
}

/// The fragments, in the engine's order.
/// A fragment: its task id and its `emit` over the context `C`.
pub type Frag<C> = (&'static str, fn(&mut C, &mut DsEnc<'_>) -> Result<()>);

pub const FRAGS: &[Frag<AttnCx>] = &[
    ("F-ds-09", ds_attn_qkv::emit),
    ("F-ds-10", ds_attn_comp::emit),
    ("F-ds-11", ds_attn_idx::emit),
    ("F-ds-12", ds_attn_topk::emit),
    ("F-ds-13", ds_attn_run::emit),
    ("F-ds-14", ds_attn_out::emit),
];

/// Emits the fragments per sequence: the prologue reads the focused sequence's `p0` and `nt`.
/// The host writes every sequence's block list before the GPU reads the first one, so of several
/// sequences each has the entries of its own rows in the layer's list.
fn emit(k: &K, _m: &Match, p: &Prep, e: &mut DsEnc<'_>) -> Result<()> {
    if matches!(k.id, "ds_attn_kv" | "ds_attn_comp") {
        return Ok(());
    }
    let (c, max_t, max_ctx) = ds::prep_of::<(AttnCx, usize, usize)>(p)?;
    let seqs = e.e.seqs();
    let mut first_rows = seqs
        .iter()
        .filter(|_| seqs.len() > 1)
        .map(|s| s.rows.start)
        .collect::<Vec<_>>()
        .into_iter();
    konyok_ir::kernel::per_seq(&mut *e.e, &mut |enc| {
        let mut de = DsEnc::new(enc);
        let mut c = c.clone();
        let (p0, nt) = (de.step().p0, de.step().nt);
        c.st = prologue(&c.hp, &c.k, &c.p, p0, nt, max_t, max_ctx);
        if let Some(row) = first_rows.next() {
            c.st.blk_off = c.st.blk_off / (max_t * 4) * (max_t * 4) + row * 4;
        }
        ds::run_frags(&mut c, &mut de, FRAGS)
    })
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
mod tests {
    use super::*;

    fn hp() -> Hp {
        Hp {
            n_layer: 4,
            n_embd: 5120,
            n_head: 64,
            head_dim: 512,
            idx_dim: 128,
            idx_heads: 32,
            idx_topk: 256,
            n_swa: 128,
            ratios: vec![0, 0, 4, 128],
            kv_src: vec![-1, -1, 2, 3],
            topk_src: vec![-1, -1, 2, 2],
            cand_src: -1,
            cand_bs: 1,
            eps: 1e-6,
            ..Hp::default()
        }
    }

    fn p(il: usize) -> AttnP {
        let h = hp();
        let u = ds::unset;
        AttnP {
            il,
            ratio: h.ratios[il] as usize,
            src: h.kv_src[il],
            tsrc: h.topk_src[il],
            rw: [0; 7],
            kc: u(),
            skv: u(),
            ssc: u(),
            rows: u(),
            rows_src: u(),
            sel: (u(), u()),
        }
    }

    fn kn() -> Knobs {
        let mut k = Knobs::from_env();
        k.attn_splits = 8;
        k.attn_ch_min = 16;
        k.attn_fd_min = usize::MAX;
        k.attn_mma = false;
        k.idx_mma = ds::GEMV_T + 1;
        k
    }

    /// (layer, p0, nt) → (amode, need, nmax, fd, ns, mma_idx, blk_off)
    #[test]
    fn prologue_table() {
        let (h, k) = (hp(), kn());
        let rows: &[(
            (usize, usize, usize),
            (u64, bool, usize, bool, usize, bool, usize),
        )] = &[
            ((0, 0, 550), (0, false, 0, false, 0, true, 0)),
            ((1, 1100, 1), (0, false, 0, false, 0, false, 0)),
            ((2, 0, 550), (1, false, 137, false, 0, true, 0)),
            ((2, 550, 550), (2, true, 275, false, 0, true, 0)),
            ((3, 550, 550), (2, true, 8, false, 0, true, 640 * 4)),
            ((2, 1100, 1), (2, true, 275, true, 8, false, 0)),
            ((3, 1101, 1), (2, true, 8, true, 8, false, 640 * 4 + 4)),
        ];
        for &((il, p0, nt), want) in rows {
            let s = prologue(&h, &k, &p(il), p0, nt, 640, 2048);
            let got = (s.amode, s.need, s.nmax, s.fd, s.ns, s.mma_idx, s.blk_off);
            assert_eq!(got, want, "layer {il} p0 {p0} nt {nt}: {s:?}");
        }
    }

    #[test]
    fn cand_blocks() {
        let mut h = hp();
        h.cand_src = 2;
        h.cand_bs = 64;
        h.cand_topk_blocks = 4;
        let k = kn();
        assert!(cand_on(&h, 1099, 1));
        assert!(!cand_on(&h, 0, 550));
        assert!(prologue(&h, &k, &p(3), 1099, 1, 640, 2048).cand_in);
        assert!(!prologue(&h, &k, &p(2), 1099, 1, 640, 2048).cand_in);
    }
}
