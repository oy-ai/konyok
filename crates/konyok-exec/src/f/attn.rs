// SPDX-License-Identifier: Apache-2.0

//! Task F04 (H), template T-F (line numbers at `4c1df10`): the q half of `AttnBlock::forward`
//! (`layers.rs:335–516`: `wq`, q norm and rope; `533–638`: attention over the cache the `f_attn_kv`
//! step filled, the gate, `wo`), on `seams::AttnParts` with `wk`, `wv`, `k_norm` = `None`; `gated`
//! = which pattern matched.
//!
//! Move the cited lines unchanged behind `prepare` (build the seam struct of `crate::seams` from
//! the match: `cx::bound(m, "<bind>")`, `cx::weight`, `Loader`) and `run` (`cx::parts`; the moved
//! code takes `&mut parts.pass`). The q+k pair launches (`norm_rope_heads_pair{,_kv}`) do not run
//! in M2a (seams: bit-identical to the single launches), so the q norm and rope take the `!fused`
//! branch. The moved `tap(..)` calls are the match's own values (`kqv_out` / `attn_pregate` = the
//! attend node, `attn_gated` = the gate node): `run` writes them back when a tap is attached and
//! [`crate::eager::run`] taps them from the graph, as `f_ffn` does. `guard` as its doc says; the
//! declarations stay. Accept: `cargo test -p konyok-exec --test tiny_diff -- qwen3`.
//!
//! V12-17 (3v, konyok-m3v.md §5.1, decision 5): a `q_rope` with a second input (`rope(q, pos)`,
//! the M-RoPE rows of `inject`) rotates at the rows of that input, 4 per row ([`rope_rows`]), else
//! at the text positions `pos0..` (`layers.rs:509–513`). The fused norm + rope launches
//! (`layers.rs:411–486`, text positions from `p0`) do not run in this lift, so both take the
//! composed path (`:496–515`); the cache row stays `pos0` (decision 3).

use crate::eager::cx::{
    Parts, bound, cache_slot, float, int, loader, memo_key, node, parts, text, weight,
};
use crate::eager::lightops::{LightOps, OpsMode};
use crate::eager::vals::Dyn;
use crate::f::kv_q8::cat_rows;
use crate::f::shared::{Projection, bound_node, computes, prepared, prologue, refuse_biases, rope_sections};
use crate::seams::{self, AttnParts, Kernel};
use burn::tensor::Tensor;
use konyok_attn::rope::{HeadLayout, RopeKind, RopeParams, RopePos, text_pos};
use konyok_attn::{
    AttentionKernel, AttentionRegistry, AttnInputs, AttnParams, GateHadamardEpilogue, MaskSpec,
    PagedKv,
};
use konyok_core::{Error, Result};
use konyok_graph::{AdapterSegment, KvLayer, Linear, MemoKey, PagedView};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::{Dim, Graph, Node, NodeId, ValId};
use konyok_ir::{Match, SelectCx};
use konyok_mdf::resolved::{AttrVal, Val};
use konyok_ops::KernelCtx;

eager_kernels! {
    F_ATTN_GATED = "f_attn_gated", seams::P_ATTN_GATED, 10, true, Some("wq");
    F_ATTN = "f_attn", seams::P_ATTN, 10, true, Some("wq");
}

/// Guard: `attend` with `mask: causal` and no `scale`/`window` — the moved code's
/// `MaskSpec::causal()` and the default scale (`f_qkn_attn` owns the `scale`d gemma4 attention).
/// `q_rope` (with or without a pos input, 3v `Pat::Rest`, V12-17) only with what [`rope_of`]
/// maps ([`rope_ok`]: no `freqs`, `off`, `inverse`, `yarn`, which the moved code would drop —
/// silent-wrong, so refused); an `attend` with any input beyond its query (lim, idx) is declined
/// (`f_qkn_attn` / the single bricks take `lim`, V14-09); M4-C0b: the version value of the
/// state's `kv_append` is accepted and ignored (`seams::attend_rest_ok`). An output gate is the
/// sigmoid the moved code computes.
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let attend_ok = bound(m, "attend")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| {
            n.attrs.get("scale").is_none()
                && n.attrs.get("window").is_none()
                && text(&n.attrs, "mask").is_ok_and(|s| s == "causal")
                && crate::seams::attend_rest_ok(cx.g, n, false)
        });
    let rope_ok = bound(m, "q_rope")
        .and_then(|id| node(cx.g, id))
        .is_ok_and(|n| matches!(n.ins.len(), 1 | 2) && rope_ok(n));
    attend_ok && rope_ok && computes(cx.g, m, "gate", "fn", "sigmoid")
}

/// The rope attrs the attention lifts implement (`f_attn_kv`'s too): `kind`, `n_rot`, `theta`,
/// `sections`, and the brick's other attrs only at their no-op values (`off: 0`, `inverse` /
/// `freqs`: false; no `yarn`, no bound `freqs` weight). Anything else the lifts would silently
/// drop, so their guards decline it and the single-brick `rope` kernels take it
/// (`bricks/rope.rs` `params`, `ext`).
pub(crate) fn rope_attrs_ok(n: &Node) -> bool {
    let neutral = n.attrs.0.iter().all(|(k, v)| match k.as_str() {
        "kind" | "n_rot" | "theta" | "sections" => true,
        "off" => matches!(v, AttrVal::Val(Val::Int(0))),
        "inverse" | "freqs" => matches!(v, AttrVal::Val(Val::Bool(false))),
        _ => false,
    });
    neutral && !matches!(weight(n, "freqs"), Ok(Some(_)))
}

/// A rope (`rope(x)` or `rope(x, pos)`) that [`rope_of`] maps whole: [`rope_attrs_ok`] and kind
/// `neox` / `multi` / `imrope` (`grid`, `normal`: the single bricks).
pub(crate) fn rope_ok(n: &Node) -> bool {
    rope_attrs_ok(n) && rope_of(n).is_ok()
}

/// The rotation positions of the rows of rope node `n` (`t` rows in the call): with a pos input
/// (`rope(x, pos)`, 3v) its rows, 4 per row (as `k_rope_pos`); `None` without one (the text
/// positions `pos0..` of each sequence, `layers.rs:509–513`). Also `f_attn_kv`'s (V12-18).
pub(crate) fn rope_rows(px: &Parts<'_, '_>, n: &Node, t: usize) -> Result<Option<Vec<RopePos>>> {
    if n.ins.len() < 2 {
        return Ok(None);
    }
    let Dyn::Ids(pv) = px.input(n, 1)? else {
        return Err(Error::Internal(format!(
            "{}: positions are not host ids",
            n.name
        )));
    };
    if pv.len() != 4 * t {
        return Err(Error::Format(format!(
            "{}: {} position values for {t} rows",
            n.name,
            pv.len()
        )));
    }
    Ok(Some(
        pv.as_chunks::<4>()
            .0
            .iter()
            .map(|c| c.map(i64::from))
            .collect(),
    ))
}

/// The positions of sequence `s` (`rows`, `pos0`): its rows of `pos` if any, else `pos0..`.
pub(crate) fn seq_positions(
    pos: Option<&[RopePos]>,
    rows: std::ops::Range<usize>,
    pos0: usize,
) -> Result<Vec<RopePos>> {
    match pos {
        Some(p) => p
            .get(rows.clone())
            .map(<[RopePos]>::to_vec)
            .ok_or_else(|| Error::Internal(format!("rope: rows {rows:?} outside the positions"))),
        None => Ok((pos0..pos0 + rows.len())
            .map(|p| text_pos(p as i64))
            .collect()),
    }
}

/// The bound weight `slot` of node `n` (its index in `Resolved::weights`).
pub(crate) fn wbound(n: &Node, slot: &str) -> Result<u32> {
    weight(n, slot)?.ok_or_else(|| Error::Internal(format!("f_attn: {} has no {slot:?}", n.name)))
}

/// `(heads, width)` of a `[.., heads, width]` value.
fn heads_width(graph: &Graph, value: ValId) -> Result<(usize, usize)> {
    let found = graph.vals.get(value as usize);
    match found.map(|known| known.ty.dims.as_slice()) {
        Some([.., Dim::C(heads), Dim::C(width)]) => Ok((*heads as usize, *width as usize)),
        _ => Err(Error::Internal(format!(
            "attend: value {value} is not [.., heads, width]"
        ))),
    }
}

/// The shape of `attend` node `id` for `lift`: q heads and width from its query, kv heads from the
/// `kv_append` on its state (`seams::kv_inputs`), `scale` or the default `1/√head_dim`.
pub(crate) fn attend_params(
    lift: &str,
    graph: &Graph,
    id: NodeId,
    scale: Option<f32>,
) -> Result<AttnParams> {
    let query = *node(graph, id)?
        .ins
        .first()
        .ok_or_else(|| Error::Internal("attend has no query".into()))?;
    let (keys, _) = seams::kv_inputs(graph, id)
        .ok_or_else(|| Error::Unsupported(format!("{lift}: attend without kv_append")))?;
    let (heads, width) = heads_width(graph, query)?;
    let (kv_heads, _) = heads_width(graph, keys)?;
    Ok(AttnParams {
        n_head: heads,
        n_head_kv: kv_heads,
        head_dim: width,
        scale: scale.unwrap_or_else(|| 1.0 / (width as f32).sqrt()),
    })
}

/// The `attend` node's params; the guard admits no `scale` (`attn_params`).
pub(crate) fn attn_of(g: &Graph, id: NodeId) -> Result<AttnParams> {
    attend_params("f_attn", g, id, None)
}

/// The causal mask, local to `window` where the block has one.
pub(crate) fn window_mask(window: Option<usize>) -> MaskSpec {
    MaskSpec {
        sliding_window: window,
        ..MaskSpec::causal()
    }
}

/// The attention kernel that supports every one of `shapes` (`AttentionRegistry`,
/// `kernel_force["attention"]`; the plugin's selection at load).
pub(crate) fn select_attention(
    load: &mut LoadCx<'_>,
    shapes: &[(AttnParams, MaskSpec)],
) -> Result<Kernel<dyn AttentionKernel>> {
    let candidates: Vec<_> = AttentionRegistry::all()
        .into_iter()
        .filter(|kernel| {
            let mut wanted = shapes.iter();
            wanted.all(|(params, mask)| kernel.supports(params, mask))
        })
        .collect();
    let loader = loader(load)?;
    let forced = loader.kernel_force.get("attention").map(String::as_str);
    Ok(Kernel(konyok_ops::select(
        candidates,
        &loader.kctx,
        forced,
    )?))
}

/// The attention kernel of the graph: the one that supports what `shape_of` gives for every
/// `attend` node.
pub(crate) fn graph_attention(
    load: &mut LoadCx<'_>,
    shape_of: impl Fn(&Graph, NodeId) -> Result<(AttnParams, MaskSpec)>,
) -> Result<Kernel<dyn AttentionKernel>> {
    let graph = load.g;
    let mut shapes = Vec::new();
    for (id, node) in graph.nodes.iter().enumerate() {
        if node.op == "attend" {
            shapes.push(shape_of(graph, id as NodeId)?);
        }
    }
    select_attention(load, &shapes)
}

/// [`graph_attention`] under `MaskSpec::causal()` for every `attend` node's [`attn_of`].
pub(crate) fn kernel(load: &mut LoadCx<'_>) -> Result<Kernel<dyn AttentionKernel>> {
    graph_attention(load, |graph, id| {
        Ok((attn_of(graph, id)?, MaskSpec::causal()))
    })
}

/// The rope node's `RopeParams`, as the rope brick maps the attrs (`model.rs:273–282`; KX-rope:
/// `multi` contiguous sections, `imrope` the qwen35 interleaved mrope).
pub(crate) fn rope_of(n: &Node) -> Result<RopeParams> {
    let n_rot = int(&n.attrs, "n_rot")? as usize;
    let theta = float(&n.attrs, "theta")? as f32;
    let kind = match text(&n.attrs, "kind")? {
        "neox" => RopeKind::Neox,
        k @ ("multi" | "imrope") => RopeKind::Multi {
            sections: rope_sections(&n.attrs)
                .ok_or_else(|| Error::Format("rope: attr `sections` missing".into()))?,
            interleaved: k == "imrope",
        },
        k => return Err(Error::Unsupported(format!("f_attn: rope kind {k:?}"))),
    };
    Ok(RopeParams {
        kind,
        n_rot,
        theta,
        freq_scale: 1.0,
    })
}

/// `[t, heads·hd]` rows of one sequence as head-major `[1, heads, n, hd]` (`layers.rs` `head_major`).
pub(crate) fn head_major(
    x: &Tensor<3>,
    rows: std::ops::Range<usize>,
    heads: usize,
    hd: usize,
) -> Tensor<4> {
    let n = rows.len();
    x.clone()
        .slice([rows, 0..heads, 0..hd])
        .swap_dims(0, 1)
        .reshape([1, heads, n, hd])
}

/// The head layout of a projection whose heads are `stride` values apart, each `width` long.
pub(crate) fn head_layout(heads: usize, width: usize, stride: usize) -> HeadLayout {
    HeadLayout {
        heads,
        head_dim: width,
        head_stride: stride,
        head_off: 0,
    }
}

/// A cache layer's pages as the kernels' [`PagedKv`], its first `len` tokens stored.
pub(crate) fn paged_kv(pages: PagedView, len: usize) -> PagedKv {
    PagedKv {
        page_tokens: pages.page_tokens,
        len,
        block_table: pages.block_table,
        k_pool: pages.k_pool,
        v_pool: pages.v_pool,
        device_table: pages.device_table,
    }
}

/// The dense attention inputs over `[heads, tokens, width]` keys and values.
fn dense_inputs(query: Tensor<4>, keys: Tensor<3>, values: Tensor<3>, start: usize) -> AttnInputs {
    let [heads, tokens, width] = keys.dims();
    AttnInputs {
        q: query,
        k: keys.reshape([1, heads, tokens, width]),
        v: values.reshape([1, heads, tokens, width]),
        q_offset: start,
    }
}

/// The dense attention inputs over the first `len` tokens of `layer`; the GgmlCpu profile pads
/// them with zeros to the oracle's view (`k_attend::ggml_n_kv`).
pub(crate) fn profile_inputs(
    query: Tensor<4>,
    layer: &dyn KvLayer,
    len: usize,
    start: usize,
    mode: OpsMode,
    kv_cells: usize,
) -> Result<AttnInputs> {
    let (mut keys, mut values) = layer.view()?;
    if layer.len() > len {
        (keys, values) = (keys.narrow(1, 0, len), values.narrow(1, 0, len));
    }
    if mode == OpsMode::Ggml {
        let padded = crate::k::attend::ggml_n_kv(len, kv_cells);
        if padded > len {
            let [heads, _, width] = keys.dims();
            let pad = Tensor::<3>::zeros([heads, padded - len, width], &keys.device());
            keys = Tensor::cat(vec![keys, pad.clone()], 1);
            values = Tensor::cat(vec![values, pad], 1);
        }
    }
    Ok(dense_inputs(query, keys, values, start))
}

/// Attention over everything `layer` holds: its storage in place where it has pages, else the f32
/// view.
pub(crate) fn attend_cached(
    kernel: &dyn AttentionKernel,
    params: &AttnParams,
    mask: &MaskSpec,
    query: Tensor<4>,
    layer: &dyn KvLayer,
    start: usize,
    context: &KernelCtx,
) -> Result<Tensor<4>> {
    match layer.pages() {
        Some(pages) => {
            let stored = pages.len;
            let paged = paged_kv(pages, stored);
            kernel.forward_paged(params, mask, query, &paged, start, context)
        }
        None => {
            let (keys, values) = layer.view()?;
            let inputs = dense_inputs(query, keys, values, start);
            kernel.forward(params, mask, inputs, context)
        }
    }
}

/// The decode epilogue of a gated block: the gate (the other half of `projected`, interleaved at
/// `width`) and `wo`'s Hadamard fused into the attention's last kernel. `None` where the step does
/// not `fuse` or `wo` has no device Hadamard without a permutation.
pub(crate) fn gate_epilogue(
    wo: &Linear,
    projected: &Tensor<2>,
    width: usize,
    fuse: bool,
) -> Option<GateHadamardEpilogue> {
    if !fuse {
        return None;
    }
    let producer = wo.device_hadamard().filter(|args| args.perm.is_none())?;
    Some(GateHadamardEpilogue {
        gate: projected.clone(),
        g_stride: 2 * width,
        g_off: width,
        signs: producer.signs,
        block: producer.block,
    })
}

/// `attn · sigmoid(gate)` composed from tensor ops, the gate read from the interleaved projection.
pub(crate) fn composed_gate(
    ops: &LightOps,
    attn: Tensor<2>,
    projected: Tensor<2>,
    width: usize,
) -> Result<Tensor<2>> {
    let [tokens, joined] = attn.dims();
    let gate = projected
        .reshape([tokens, joined / width, 2 * width])
        .narrow(2, width, width)
        .reshape([tokens, joined]);
    Ok(attn * ops.sigmoid(gate)?)
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let (wq_n, wo_n) = (node(g, bound(m, "wq")?)?, node(g, bound(m, "wo")?)?);
    refuse_biases("f_attn", &[wq_n, wo_n])?;
    let (norm_n, rope_n) = (node(g, bound(m, "q_norm")?)?, node(g, bound(m, "q_rope")?)?);
    let params = attn_of(g, bound(m, "attend")?)?;
    let kernel = kernel(ld)?;
    let l = loader(ld)?;
    let q_norm = l.norm(wbound(norm_n, "g")?, params.head_dim)?;
    Ok(Prep(Box::new(AttnParts {
        wq: Some(l.linear(wbound(wq_n, "w")?)?),
        wk: None,
        wv: None,
        wo: Some(l.linear(wbound(wo_n, "w")?)?),
        q_norm: Some(q_norm),
        k_norm: None,
        rope: rope_of(rope_n)?,
        params,
        kernel,
        eps: float(&norm_n.attrs, "eps")? as f32,
        gated: bound(m, "gate").is_ok(),
        kv_q8: None,
    })))
}

/// What an attention block's step runs on besides its input rows: its nodes, cache slot, rope rows
/// and adapters.
pub(crate) struct AttnStep<'g> {
    pub root: &'g Node,
    pub query: &'g Node,
    pub attend: &'g Node,
    pub slot: usize,
    /// The rows of the ropes' pos input, where they read one ([`rope_rows`]).
    pub positions: Option<Vec<RopePos>>,
    pub adapters: Vec<AdapterSegment>,
    /// The memo key of `wo`'s input.
    pub key: MemoKey,
}

impl<'g> AttnStep<'g> {
    /// The step of match `found` and its input rows; an attached tap (`keep`) turns the fused paths off, since
    /// `eager::run` then reads every value of the match back.
    pub(crate) fn begin(
        px: &mut Parts<'g, '_>,
        found: &Match,
        keep: bool,
    ) -> Result<(Self, Tensor<2>)> {
        let graph = px.g;
        let query = bound_node(graph, found, "wq")?;
        let attend = bound_node(graph, found, "attend")?;
        px.pass.tapping |= keep;
        let input = px.input(query, 0)?.a2()?;
        let [tokens, _] = input.dims();
        let step = AttnStep {
            root: node(graph, found.root)?,
            query,
            attend,
            slot: cache_slot(graph, attend)?,
            positions: rope_rows(px, bound_node(graph, found, "q_rope")?, tokens)?,
            adapters: px.adapters_for(tokens).to_vec(),
            key: memo_key(bound_node(graph, found, "wo")?.ins[0]),
        };
        Ok((step, input))
    }

    /// Ends a gated block: the `gated` rows written back where a tap reads them (`tapped`: the
    /// match), then `wo`'s output.
    pub(crate) fn finish_gated(
        &self,
        px: &mut Parts<'_, '_>,
        output: &Projection<'_>,
        tapped: Option<&Match>,
        gated: Tensor<2>,
    ) -> Result<Ran> {
        if let Some(found) = tapped {
            let gate = bound_node(px.g, found, "gate")?;
            px.output(gate, 0, Dyn::A2(gated.clone()))?;
        }
        output.write(px, self.root, gated)
    }

    /// The attention rows of the step's sequences as one matrix, written back under a tap.
    pub(crate) fn join(
        &self,
        px: &mut Parts<'_, '_>,
        outs: Vec<Tensor<2>>,
        keep: bool,
    ) -> Result<Tensor<2>> {
        let joined = cat_rows(outs)?;
        if keep {
            px.output(self.attend, 0, Dyn::A2(joined.clone()))?;
        }
        Ok(joined)
    }
}

/// The step: the q half of one attention layer. `layers.rs:335–516` (`wq`, the `!fused` q norm —
/// the pair launch is `f_attn_kv`'s and does not run in M2a) and `533–638` (the attention over the
/// cache, the gate, `wo`); the cited lines unchanged but for `self` being the seam `ap`, the memo
/// keys being the input values' ([`memo_key`]) and the `tap(..)` calls being the written-back
/// values (see the docs).
fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let ap: &AttnParts = prepared(p, "f_attn")?;
    let missing = || Error::Internal("f_attn: prep has no q half".into());
    let (wq, wo, q_norm) = (
        ap.wq.as_ref().ok_or_else(missing)?,
        ap.wo.as_ref().ok_or_else(missing)?,
        ap.q_norm.as_ref().ok_or_else(missing)?,
    );
    let keep = cx.tap.is_some();
    let mut px = parts(cx)?;
    let (step, input) = AttnStep::begin(&mut px, m, keep)?;
    let slot = step.slot;
    let [t, _] = input.dims();
    let (nh, width) = (ap.params.n_head, ap.params.head_dim);
    let output = Projection {
        linear: wo,
        adapters: &step.adapters,
        key: step.key,
    };
    let kctx = px.pass.kctx;
    let seqs = px.pass.seqs;
    let chain = px.pass.chain.is_some();
    let projected = wq.forward(
        input,
        &step.adapters,
        px.pass.memo,
        memo_key(step.query.ins[0]),
    )?;
    let stride = if ap.gated { 2 * width } else { width };
    let q = projected
        .clone()
        .reshape([t, nh, stride])
        .narrow(2, 0, width)
        .reshape([t * nh, width]);
    let q = px.pass.ops.rms_norm(q, q_norm, ap.eps)?;
    let normed = q.reshape([t, nh, width]);
    let fused = px.pass.ops.mode == OpsMode::Tensor
        && !px.pass.tapping
        && konyok_ops::tensor::use_fused(&projected.device(), konyok_ops::tensor::Fusion::Rope);
    let single = ap.gated && fused && seqs.len() == 1 && t == 1;
    let fuse = single && prologue(&px.pass) && ap.kv_q8.is_none();
    let epilogue = gate_epilogue(wo, &projected, width, fuse);
    let mut outs = Vec::with_capacity(seqs.len());
    let mut fused_out: Option<(Tensor<2>, Tensor<2>)> = None;
    for s in seqs {
        let (rows, pos0) = (s.rows.clone(), s.pos0);
        let n = rows.len();
        let positions = seq_positions(step.positions.as_deref(), rows.clone(), pos0)?;
        let queries = px.pass.ops.rope(
            &ap.rope,
            head_major(&normed, rows.clone(), nh, width),
            &positions,
        )?;
        let layer = px.pass.caches[s.slot].kv(slot)?;
        let (have, len) = (layer.len(), pos0 + n);
        if have != len && !(chain && have > len) {
            return Err(Error::Internal(format!(
                "attention slot {slot}: KV holds {have} tokens after appending {n} at {pos0}"
            )));
        }
        let mask = MaskSpec::causal();
        let o = match (px.pass.ops.mode, layer.pages()) {
            (OpsMode::Tensor, Some(pv)) => {
                let kv = paged_kv(pv, len);
                if let Some(epi) = epilogue.as_ref()
                    && let Some((gated, xt)) = ap.kernel.0.forward_paged_gate_hadamard(
                        &ap.params,
                        &mask,
                        queries.clone(),
                        &kv,
                        pos0,
                        epi,
                        &kctx,
                    )?
                {
                    fused_out = Some((gated, xt));
                    break;
                }
                ap.kernel
                    .0
                    .forward_paged(&ap.params, &mask, queries, &kv, pos0, &kctx)?
            }
            (mode, _) => {
                let cells = px.pass.kv_cells;
                let inputs = profile_inputs(queries, &*layer, len, pos0, mode, cells)?;
                ap.kernel.0.forward(&ap.params, &mask, inputs, &kctx)?
            }
        };
        outs.push(o.swap_dims(1, 2).reshape([n, nh * width]));
    }
    if let Some(fused) = fused_out {
        return output.write_transformed(&mut px, step.root, fused);
    }
    let attn = step.join(&mut px, outs, keep)?;
    if !ap.gated {
        return output.write(&mut px, step.root, attn);
    }
    if let Some(args) = output.hadamard(&px.pass) {
        let fused =
            konyok_ops::tensor::gate_hadamard(&attn, &projected, width, 2 * width, width, &args)?;
        if let Some(rows) = fused {
            return output.write_transformed(&mut px, step.root, rows);
        }
    }
    let gated = if px.pass.ops.mode == OpsMode::Tensor {
        konyok_ops::tensor::sigmoid_gate(attn.clone(), projected.clone(), width, 2 * width, width)?
    } else {
        composed_gate(&px.pass.ops, attn, projected, width)?
    };
    step.finish_gated(&mut px, &output, keep.then_some(m), gated)
}
