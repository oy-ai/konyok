// SPDX-License-Identifier: Apache-2.0

//! M1-18 (H). `layers` and `switch`.

use crate::resolved::Cx;
use crate::schema::{OrdMap, Stmt};
use konyok_core::{Error, Result};

/// M1-18. Expand `body` once per layer: for `i` in `0..kinds.len()` set `cx.layer = Some(i)`
/// and expand each statement with [`super::stmt`]; afterwards `cx.layer = None`.
/// `kinds.len() > cx.lim.max_layers` → error. (The dispatcher sets `cx.segment`.)
pub fn layers(body: &[Stmt], kinds: &[String], cx: &mut Cx<'_>) -> Result<()> {
    if kinds.len() > cx.lim.max_layers {
        return Err(Error::Format(format!(
            "mdf: {} layers exceed the limit of {}",
            kinds.len(),
            cx.lim.max_layers
        )));
    }
    let res = expand_each_layer(body, kinds.len(), cx);
    cx.layer = None;
    res
}

fn expand_each_layer(body: &[Stmt], n: usize, cx: &mut Cx<'_>) -> Result<()> {
    for i in 0..n {
        cx.layer = Some(u32::try_from(i).map_err(|_| Error::Format("mdf: layer index".into()))?);
        super::stmts(body, cx)?;
    }
    Ok(())
}

/// M1-18. Expand the branch of the current layer's kind (`cx.kinds[layer]`) with
/// [`super::stmts`]. Outside `layers` → error; no branch for the kind → error naming the kind
/// and the layer. All errors are `Error::Format`.
pub fn switch(sw: &OrdMap<Vec<Stmt>>, cx: &mut Cx<'_>) -> Result<()> {
    let Some(layer) = cx.layer else {
        return Err(Error::Format("mdf: `switch` outside `layers`".into()));
    };
    let kind = cx
        .kinds
        .get(layer as usize)
        .ok_or_else(|| Error::Format(format!("mdf: no kind for layer {layer}")))?
        .clone();
    match sw.get(&kind) {
        Some(branch) => super::stmts(branch, cx),
        None => Err(Error::Format(format!(
            "mdf: switch has no branch for kind {kind:?} (layer {layer})"
        ))),
    }
}
