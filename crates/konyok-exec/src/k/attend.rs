// SPDX-License-Identifier: Apache-2.0

//! Task K09 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `attend(q)` (`mask: causal`) → per sequence `AttentionKernel::forward_paged` when
//! `OpsMode::Tensor` and the layer has pages, else `forward` over `KvLayer::view` padded to
//! `ggml_n_kv` under `OpsMode::Ggml` (`layers.rs:533–597`; `ggml_n_kv` ← `layers.rs:114–123` moves
//! here, `pub`). The kernel is selected at prepare as `model.rs:258–266` (`AttentionRegistry`,
//! `kernel_force["attention"]`). Output `A3 [T, H, D]`.
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_attend` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.
//!
//! KX-attend (M2b DB2) and V12-07 (3v): the mask from the attrs as the brick (`bricks/attend.rs`
//! `parse`): `mask` causal | none | window:N, `window` N (causal only), `scale`. V14-07's span:
//! `k_attend_span` = `attend(q, lim)` with `span: true`; the lim rows become `MaskSpec::until`
//! spans per sequence (the brick's `spans`). The guard refuses what this kernel does not do:
//! sinks, idx / rows inputs, a block mask, `ratio`, `round`, `block`. M4-C0b: `k_attend_ver` /
//! `k_attend_span_ver` take the version value `ids[1]` of the state's `kv_append` as input 1
//! (ignored here: the eager path reads the cache; the lim of a span stays the last input).

use crate::eager::prelude::*;
use crate::eager::cx::cache_slot;
use crate::eager::lightops::OpsMode;
use konyok_attn::{AttentionKernel, AttentionRegistry, AttnInputs, AttnParams, MaskSpec, PagedKv};
use konyok_ir::ty::Dim;
use konyok_ir::VKind;
use konyok_mdf::resolved::StateTy;

eager_kernels! {
    K_ATTEND = "k_attend", single("attend", 1), 0, false, None;
    K_ATTEND_SPAN = "k_attend_span", single("attend", 2), 0, false, None;
    K_ATTEND_VER = "k_attend_ver", single("attend", 2), 0, false, None;
    K_ATTEND_SPAN_VER = "k_attend_span_ver", single("attend", 3), 0, false, None;
}

struct Pre {
    kernel: &'static dyn AttentionKernel,
    params: AttnParams,
    mask: MaskSpec,
}

/// The mask of the attrs, as the brick's `parse` (`mask` causal | none | window:N, `window`).
pub(crate) fn mask_of(a: &Attrs) -> Result<MaskSpec> {
    let window = if a.get("window").is_some() {
        Some(int(a, "window")?)
    } else {
        None
    };
    if window.is_some_and(|w| w < 1) {
        return Err(Error::Format("k_attend: window must be >= 1".into()));
    }
    let window = window.map(|w| w as usize);
    let mask = if a.get("mask").is_some() {
        Some(text(a, "mask")?)
    } else {
        None
    };
    Ok(match (mask, window) {
        (None | Some("causal"), w) => MaskSpec {
            sliding_window: w,
            ..MaskSpec::causal()
        },
        (Some("none"), None) => MaskSpec::bidirectional(),
        (Some(m), None) => match m
            .strip_prefix("window:")
            .and_then(|n| n.parse::<usize>().ok())
        {
            Some(n) if n >= 1 => MaskSpec {
                sliding_window: Some(n),
                ..MaskSpec::causal()
            },
            _ => return Err(Error::Unsupported(format!("k_attend: mask {m:?}"))),
        },
        (Some(m), Some(_)) => {
            return Err(Error::Format(format!("k_attend: window with mask {m:?}")));
        }
    })
}

/// `span: true` (the lim input).
fn span(a: &Attrs) -> bool {
    matches!(a.get("span"), Some(AttrVal::Val(Val::Bool(true))))
}

/// The rows' bounds `lim` (row i at position pos0 + i) as non-causal spans (bricks/attend.rs
/// `spans`, the same checks).
pub(crate) fn spans(lim: &[u32], pos0: usize, n: usize) -> Result<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < lim.len() {
        let (p, e) = (pos0 + i, lim[i] as usize);
        if e < p + 1 || e > n {
            return Err(Error::Format(format!(
                "attend: lim {e} for the row at {p} ({n} keys)"
            )));
        }
        if e == p + 1 {
            i += 1;
            continue;
        }
        let len = e - p;
        if i + len > lim.len() || lim[i..i + len].iter().any(|&x| x as usize != e) {
            return Err(Error::Format(format!(
                "attend: lim {e} at {p} is not a span of rows ending at {e}"
            )));
        }
        out.push((p, e));
        i += len;
    }
    Ok(out)
}

/// llama.cpp's KV view length for `len` used cells: `min(cells, max(256, pad(len, 256)))`
/// (`llama_kv_cache::get_n_kv`, `n_pad = 256`), never below `len`. The CPU flash-attention path
/// choice (split-KV from 512 keys, `ceil(n_kv / n_threads)` chunks) and its 64-key tiles are taken
/// over this padded length, so the `GgmlCpu` profile attends over the padded view with the extra
/// keys masked (zeros, never visible under the causal mask).
pub fn ggml_n_kv(len: usize, cells: usize) -> usize {
    let padded = len.div_ceil(256).max(1) * 256;
    cells.min(padded).max(len)
}

fn guard(k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    let Ok(n) = node(cx.g, m.root) else {
        return false;
    };
    let a = &n.attrs;
    let known =
        a.0.iter()
            .all(|(k, _)| matches!(k.as_str(), "mask" | "scale" | "window" | "span"));
    let sinks = matches!(weight(n, "sinks"), Ok(Some(_)));
    let ver = n.ins.get(1).is_some_and(|&v| {
        let t = &cx.g.vals[v as usize].ty;
        t.kind == VKind::Ids && t.dims[..] == [Dim::C(1)]
    });
    let arity = match k.id {
        "k_attend_span" => span(a) && n.ins.len() == 2 && !ver,
        "k_attend_ver" => !span(a) && n.ins.len() == 2 && ver,
        "k_attend_span_ver" => span(a) && n.ins.len() == 3 && ver,
        _ => !span(a) && n.ins.len() == 1,
    };
    known && !sinks && arity && mask_of(a).is_ok()
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let g = ld.g;
    let n = node(g, m.root)?;
    let a = &n.attrs;
    if let Some((k, _)) =
        a.0.iter()
            .find(|(k, _)| !matches!(k.as_str(), "mask" | "scale" | "window" | "span"))
    {
        return Err(Error::Unsupported(format!("k_attend: attr {k:?}")));
    }
    let mask = mask_of(a)?;
    if weight(n, "sinks")?.is_some() {
        return Err(Error::Unsupported("k_attend: sinks".into()));
    }
    let (Some(StateTy::Kv { heads, .. }), [Dim::T, Dim::C(h), Dim::C(d)]) = (
        n.state
            .and_then(|s| g.states.get(s as usize))
            .map(|s| &s.ty),
        &g.vals[n.ins[0] as usize].ty.dims[..],
    ) else {
        return Err(Error::Internal(
            "k_attend: q is not [T, H, D] with a Kv state".into(),
        ));
    };
    let scale = if a.get("scale").is_some() {
        float(a, "scale")? as f32
    } else {
        1.0 / (*d as f32).sqrt()
    };
    let params = AttnParams {
        n_head: *h as usize,
        n_head_kv: *heads as usize,
        head_dim: *d as usize,
        scale,
    };
    let lx = loader(ld)?;
    let c: Vec<_> = AttentionRegistry::all()
        .into_iter()
        .filter(|k| k.supports(&params, &mask))
        .collect();
    let kernel = konyok_ops::select(
        c,
        &lx.kctx,
        lx.kernel_force.get("attention").map(String::as_str),
    )?;
    Ok(Prep(Box::new(Pre {
        kernel,
        params,
        mask,
    })))
}

fn run(_k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let pre =
        p.0.downcast_ref::<Pre>()
            .ok_or_else(|| Error::Internal("k_attend: foreign prep".into()))?;
    let g = cx.g;
    let n = node(g, m.root)?;
    let slot = cache_slot(g, n)?;
    let mut px = parts(cx)?;
    let q = px.input(n, 0)?.a3(pre.params.n_head)?;
    let lim = if span(&n.attrs) {
        Some(px.input(n, n.ins.len() - 1)?.ids()?.to_vec())
    } else {
        None
    };
    let (mode, cells, kctx, seqs) = (
        px.pass.ops.mode,
        px.pass.kv_cells,
        px.pass.kctx,
        px.pass.seqs,
    );
    let chain = px.pass.chain.is_some();
    if lim.as_ref().is_some_and(|l| l.len() != q.dims()[0]) {
        return Err(Error::Format("attend: lim rows differ from q's".into()));
    }
    let mut outs: Vec<Tensor<3>> = Vec::new();
    for s in seqs {
        let rows = s.rows.len();
        if rows == 0 {
            continue;
        }
        let layer = px
            .pass
            .caches
            .get_mut(s.slot)
            .ok_or_else(|| Error::Internal(format!("k_attend: no cache for slot {}", s.slot)))?
            .kv(slot)?;
        let (have, len) = (layer.len(), s.pos0 + rows);
        let mut mask = pre.mask.clone();
        if let Some(l) = &lim {
            mask.until = spans(&l[s.rows.clone()], s.pos0, s.pos0 + rows)?;
        }
        if !mask.causal {
            mask.key_lengths = Some(vec![len]);
        }
        if have != len && !(chain && have > len) {
            return Err(Error::Internal(format!(
                "attention slot {slot}: KV holds {have} tokens after appending {rows} at {}",
                s.pos0
            )));
        }
        let (h, d) = (pre.params.n_head, pre.params.head_dim);
        let qs = q
            .clone()
            .narrow(0, s.rows.start, rows)
            .swap_dims(0, 1)
            .reshape([1, h, rows, d]);
        let o = match (mode, layer.pages()) {
            (OpsMode::Tensor, Some(pv)) => {
                let kv = PagedKv {
                    page_tokens: pv.page_tokens,
                    len,
                    block_table: pv.block_table,
                    k_pool: pv.k_pool,
                    v_pool: pv.v_pool,
                    device_table: pv.device_table,
                };
                pre.kernel
                    .forward_paged(&pre.params, &mask, qs, &kv, s.pos0, &kctx)?
            }
            (mode, _) => {
                let (mut kall, mut vall) = layer.view()?;
                if have > len {
                    (kall, vall) = (kall.narrow(1, 0, len), vall.narrow(1, 0, len));
                }
                if mode == OpsMode::Ggml {
                    let n_kv = ggml_n_kv(len, cells);
                    if n_kv > len {
                        let pad = Tensor::<3>::zeros(
                            [pre.params.n_head_kv, n_kv - len, d],
                            &kall.device(),
                        );
                        kall = Tensor::cat(vec![kall, pad.clone()], 1);
                        vall = Tensor::cat(vec![vall, pad], 1);
                    }
                }
                let [hk, l, _] = kall.dims();
                let inputs = AttnInputs {
                    q: qs,
                    k: kall.reshape([1, hk, l, d]),
                    v: vall.reshape([1, hk, l, d]),
                    q_offset: s.pos0,
                };
                pre.kernel.forward(&pre.params, &mask, inputs, &kctx)?
            }
        };
        outs.push(o.swap_dims(1, 2).reshape([rows, h, d]));
    }
    let out = if outs.len() == 1 {
        outs.remove(0)
    } else {
        Tensor::cat(outs, 0)
    };
    px.output(n, 0, Dyn::A3(out))?;
    Ok(Ran::Done)
}
