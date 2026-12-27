// SPDX-License-Identifier: Apache-2.0

//! U02 (H). Ranged `layers` (konyok-m2b DB1).

use crate::expr;
use crate::resolved::{Cx, Val};
use crate::schema::{ExprText, Stmt};
use konyok_core::{Error, Result};

/// U02. Expand `body` once per file layer `i` in `lo..hi` (ints, `0 <= lo <= hi <= kinds.len()`):
/// `cx.layer = Some(i)`, `cx.inst = Some(cx.insts)`, `cx.insts += 1`; both `None` after. Not
/// inside `use` or another `layers`; total instances `<= lim.max_layers`. All errors are
/// `Error::Format`. (The dispatcher sets `cx.segment`.)
pub fn layer_range(body: &[Stmt], lo: &ExprText, hi: &ExprText, cx: &mut Cx<'_>) -> Result<()> {
    if cx.use_depth() > 0 || cx.layer.is_some() {
        return Err(Error::Format(
            "mdf: a ranged `layers` inside `use` or another `layers`".into(),
        ));
    }
    let lo = bound(lo, cx)?;
    let hi = bound(hi, cx)?;
    let n = i64::try_from(cx.kinds.len()).unwrap_or(i64::MAX);
    if !(0 <= lo && lo <= hi && hi <= n) {
        return Err(Error::Format(format!(
            "mdf: layer range {lo}..{hi} outside 0..={n}"
        )));
    }
    for i in lo..hi {
        if cx.insts as usize >= cx.lim.max_layers {
            return Err(Error::Format(format!(
                "mdf: layer instances exceed the limit of {}",
                cx.lim.max_layers
            )));
        }
        cx.layer = Some(u32::try_from(i).map_err(|_| Error::Format("mdf: layer index".into()))?);
        cx.inst = Some(cx.insts);
        cx.insts += 1;
        let res = super::stmts(body, cx);
        cx.layer = None;
        cx.inst = None;
        res?;
    }
    Ok(())
}

/// A range bound: an `Int` expression on `cx`.
fn bound(e: &ExprText, cx: &Cx<'_>) -> Result<i64> {
    match expr::eval_str(&e.0, cx, &cx.lim)? {
        Val::Int(n) => Ok(n),
        _ => Err(Error::Format(format!(
            "mdf: layer range bound {:?} is not an integer",
            e.0
        ))),
    }
}
