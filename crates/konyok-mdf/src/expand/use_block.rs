// SPDX-License-Identifier: Apache-2.0

//! M1-19 (H). `use`: instantiate a block.

use crate::expr;
use crate::resolved::{Cx, Env, Frame, StateDecl, StateTy, Val};
use crate::schema::{State, Use};
use konyok_core::{Error, Result};
use std::collections::BTreeMap;

/// M1-19. Expand block `u.block` of `cx.mdf.blocks` (unknown → error):
/// 1. `cx.use_depth() + 1 > cx.lim.max_use_depth` → error; `u.ins` / `u.outs` lengths must
///    equal the block's `in` / `out` lengths.
/// 2. Read each `u.ins[j]` in the caller ([`Cx::read`]).
/// 3. A new [`crate::resolved::Frame`]: `name` = `u.scope` expanded (`Env::expand` on `cx`),
///    else the block id; `inst` = `name` at the root, else `<parent inst>/<name>`; `scope` =
///    the parent's scope chain extended by `.<expanded scope>` (no leading `.` when the parent's
///    is empty) when `u.scope` is set, else the parent's; `bind` = block `in[j]` → the caller's
///    concrete name from step 2.
/// 4. Each block `state` entry, in order: its expressions evaluated on `cx` → non-negative
///    `Int`s → [`crate::resolved::StateTy`]; qualified id = `<layer>.` (inside layers) +
///    `inst` with `/` replaced by `.` + `.<state id>`; pushed to `cx.states` (a duplicate
///    qualified id → error) and recorded in the frame's `states`.
/// 5. [`Cx::enter`], [`super::stmts`] on the body, read each block `out[j]` in the callee
///    frame, [`Cx::leave`], then [`Cx::bind`] each `u.outs[j]` in the caller to it.
///
/// All errors are `Error::Format` naming the block.
pub fn use_block(u: &Use, cx: &mut Cx<'_>) -> Result<()> {
    let name = u.block.clone();
    inst(u, cx).map_err(|e| match e {
        Error::Format(m) if m.contains(&format!("block {name:?}")) => Error::Format(m),
        Error::Format(m) => Error::Format(format!("block {name:?}: {m}")),
        other => Error::Format(format!("block {name:?}: {other}")),
    })
}

fn inst(u: &Use, cx: &mut Cx<'_>) -> Result<()> {
    let mdf = cx.mdf;
    let blk = mdf
        .blocks
        .0
        .iter()
        .find(|(k, _)| *k == u.block)
        .map(|(_, b)| b)
        .ok_or_else(|| Error::Format("unknown block".into()))?;
    if cx.use_depth() + 1 > cx.lim.max_use_depth {
        return Err(Error::Format(format!(
            "use depth exceeds {}",
            cx.lim.max_use_depth
        )));
    }
    if u.ins.len() != blk.ins.len() || u.outs.len() != blk.outs.len() {
        return Err(Error::Format(format!(
            "expects {} in / {} out, got {} / {}",
            blk.ins.len(),
            blk.outs.len(),
            u.ins.len(),
            u.outs.len()
        )));
    }
    let mut bind = BTreeMap::new();
    for (formal, actual) in blk.ins.iter().zip(&u.ins) {
        bind.insert(formal.clone(), cx.read(actual)?);
    }
    let scope = match &u.scope {
        Some(t) => Some(cx.expand(t)?),
        None => None,
    };
    let name = scope.clone().unwrap_or_else(|| u.block.clone());
    let parent = cx.frame();
    let inst = if parent.inst.is_empty() {
        name
    } else {
        format!("{}/{name}", parent.inst)
    };
    let chain = match &scope {
        Some(s) if parent.scope.is_empty() => s.clone(),
        Some(s) => format!("{}.{s}", parent.scope),
        None => parent.scope.clone(),
    };
    let mut frame = Frame {
        inst: inst.clone(),
        scope: chain,
        bind,
        states: BTreeMap::new(),
    };
    for (id, st) in &blk.state.0 {
        let ty = match st {
            State::Kv { heads, dim, round } => StateTy::Kv {
                heads: uint(&heads.0, cx)?,
                dim: uint(&dim.0, cx)?,
                round: *round,
            },
            State::Recurrent { window, cells } => StateTy::Recurrent {
                window: uint(&window.0, cx)?,
                cells: uint(&cells.0, cx)?,
            },
            State::Rows { width, elem } => StateTy::Rows {
                width: uint(&width.0, cx)?,
                elem: *elem,
            },
        };
        let mut q = String::new();
        if let Some(l) = cx.layer_inst() {
            q.push_str(&format!("{l}."));
        }
        q.push_str(&format!("{}.{id}", inst.replace('/', ".")));
        if cx.states.iter().any(|s| s.id == q) {
            return Err(Error::Format(format!(
                "state {q:?} declared twice (give the instances distinct scopes)"
            )));
        }
        cx.states.push(StateDecl {
            id: q.clone(),
            layer: cx.layer_inst(),
            ty,
        });
        frame.states.insert(id.clone(), q);
    }
    cx.enter(frame);
    super::stmts(&blk.body, cx)?;
    let results = blk
        .outs
        .iter()
        .map(|o| cx.read(o))
        .collect::<Result<Vec<_>>>()?;
    cx.leave();
    for (o, r) in u.outs.iter().zip(&results) {
        cx.bind(o, r);
    }
    Ok(())
}

fn uint(src: &str, cx: &Cx<'_>) -> Result<u64> {
    match expr::eval_str(src, cx, &cx.lim)? {
        Val::Int(i) if i >= 0 => Ok(i as u64),
        v => Err(Error::Format(format!(
            "state size {src:?} must be a non-negative integer, got {v:?}"
        ))),
    }
}
