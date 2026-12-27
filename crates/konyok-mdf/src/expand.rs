// SPDX-License-Identifier: Apache-2.0

//! Expansion of the statement tree into flat nodes (2.1 `Stmt`, V4). Module root (contract):
//! the dispatcher below routes each statement to the task that owns its kind.

use crate::resolved::{Cx, Segment};
use crate::schema::Stmt;
use konyok_core::{Error, Result};

mod control;
mod layers;
mod op;
mod range;
mod ssa;
mod use_block;
mod via;

pub use control::control;
pub use layers::{layers, switch};
pub use op::op;
pub use range::layer_range;
pub use ssa::ssa;
pub use use_block::use_block;
pub use via::freeze;

/// Expand statements in order.
pub fn stmts(body: &[Stmt], cx: &mut Cx<'_>) -> Result<()> {
    for s in body {
        stmt(s, cx)?;
    }
    Ok(())
}

/// Expand one statement. `layers` is allowed once, at top level (outside any `use`); the
/// statements before it are segment `pre`, after it `post`. A ranged `layers` may appear several
/// times (also inside `repeat`) but never after a plain one; see [`graph`] for its `post`.
pub fn stmt(s: &Stmt, cx: &mut Cx<'_>) -> Result<()> {
    match s {
        Stmt::Op(o) => op(o, cx),
        Stmt::Use(u) => use_block(u, cx),
        Stmt::Layers(body) => {
            if cx.segment != Segment::Pre || cx.use_depth() > 0 || cx.layer.is_some() {
                return Err(Error::Format(
                    "mdf: one `layers` statement, at top level".into(),
                ));
            }
            let kinds = cx.kinds.clone();
            cx.segment = Segment::Layers;
            layers(body, &kinds, cx)?;
            cx.segment = Segment::Post;
            Ok(())
        }
        Stmt::LayerRange { body, lo, hi } => {
            if cx.segment == Segment::Post {
                return Err(Error::Format(
                    "mdf: a ranged `layers` after a plain `layers`".into(),
                ));
            }
            cx.segment = Segment::Layers;
            layer_range(body, lo, hi, cx)
        }
        Stmt::Switch(sw) => switch(sw, cx),
        Stmt::Repeat(_) | Stmt::If(_) => control(s, cx),
    }
}

/// Expand `cx.mdf.graph`; the layer-less nodes behind the last node with a layer are `post`.
pub fn graph(cx: &mut Cx<'_>) -> Result<()> {
    let mdf = cx.mdf;
    stmts(&mdf.graph, cx)?;
    if let Some(last) = cx.nodes.iter().rposition(|n| n.layer.is_some()) {
        for n in &mut cx.nodes[last + 1..] {
            n.segment = Segment::Post;
        }
    }
    Ok(())
}
