// SPDX-License-Identifier: Apache-2.0

//! Task K01 (H), template T-K (line numbers in `plugins/konyok-model-qwen35/src/` at `4c1df10`):
//! `embed` → `konyok_graph::Embedding::forward` (prepare: the table as `EmbeddingTable::Quant` of
//! `Loader::qweight` with its after-lookup transform, `Embedding::new` as `model.rs:234–257`; run:
//! the ids of `ins[0]` → `A2 [T, E]`).
//!
//! Replace the `not_yet` bodies of `prepare` and `run` so that `cargo test -p konyok-exec --test
//! k_embed` passes; the declarations and `guard` stay. Work through `crate::eager::cx::{parts,
//! loader}`.

use crate::eager::prelude::*;
use konyok_graph::{Embedding, EmbeddingTable};

eager_kernels! {
    K_EMBED = "k_embed", single("embed", 1), 0, false, None;
}

/// KX-embed (M2b DB2): `scale` is applied after the lookup, then every row is laid out once per
/// lane ([`rows`]); an attribute this kernel does not know is declined, never ignored.
fn guard(_k: &K, m: &Match, cx: &SelectCx<'_>) -> bool {
    node(cx.g, m.root).is_ok_and(|n| {
        n.attrs
            .0
            .iter()
            .all(|(k, _)| matches!(k.as_str(), "vocab" | "dim" | "scale" | "lanes"))
            && n.attrs
                .get("lanes")
                .is_none_or(|_| int(&n.attrs, "lanes").is_ok_and(|lanes| lanes >= 1))
    })
}

fn prepare(k: &K, m: &Match, ld: &mut LoadCx<'_>) -> Result<Prep> {
    let _ = k;
    let n = node(ld.g, m.root)?;
    let wi = weight(n, "table")?
        .ok_or_else(|| Error::Internal("k_embed: the table is absent".into()))?;
    let (v, e) = (
        int(&n.attrs, "vocab")? as usize,
        int(&n.attrs, "dim")? as usize,
    );
    let ld = loader(ld)?;
    let w = ld.qweight(ld.bound(wi)?, v, e)?;
    ld.bytes += w.host.len() as u64;
    let transform = ld.transforms.get(&w.name).cloned();
    let (site, exec) = (w.name.clone(), ld.factory.hadamard_exec());
    let emb = Embedding::new(
        site,
        EmbeddingTable::Quant(w),
        transform,
        exec,
        ld.factory.hadamard_matrices(),
        &ld.device,
    )?;
    Ok(Prep(Box::new(emb)))
}

fn run(k: &K, m: &Match, p: &Prep, cx: &mut RunCx<'_, '_>) -> Result<Ran> {
    let _ = k;
    let emb =
        p.0.downcast_ref::<Embedding>()
            .ok_or_else(|| Error::Internal("k_embed: foreign prep".into()))?;
    let g = cx.g;
    let n = node(g, m.root)?;
    let mut px = parts(cx)?;
    let out = rows(&n.attrs, emb.forward(px.input(n, 0)?.ids()?)?)?;
    px.output(n, 0, out)?;
    Ok(Ran::Done)
}

/// The value of an `embed` node from its looked-up rows `[T, E]`: scaled, then `[T, E]` for one
/// lane or `[T, lanes, E]` with every lane a copy of the row (the brick's layout). Also the staged
/// row of a replayable decode step (`GraphModel::run_staged`, R03-pos: it took only the table's
/// after-lookup transform, so a gemma4 step there missed the `√n_embd` scale).
pub(crate) fn rows(attrs: &Attrs, looked_up: Tensor<2>) -> Result<Dyn> {
    let row = scaled(attrs, looked_up)?;
    let lanes = match attrs.get("lanes") {
        Some(_) => usize::try_from(int(attrs, "lanes")?)
            .map_err(|_| Error::Format("k_embed: lanes < 0".into()))?,
        None => 1,
    };
    if lanes == 1 {
        return Ok(Dyn::A2(row));
    }
    let [tokens, width] = row.dims();
    Ok(Dyn::A3(
        row.reshape([tokens, 1, width]).repeat_dim(1, lanes),
    ))
}

/// KX-embed: `Embedding::forward(..).mul_scalar(scale as f32)` (gemma4 `lib.rs:1297`).
fn scaled(attrs: &Attrs, row: Tensor<2>) -> Result<Tensor<2>> {
    Ok(match attrs.get("scale") {
        Some(_) => row.mul_scalar(float(attrs, "scale")? as f32),
        None => row,
    })
}
