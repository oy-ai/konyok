// SPDX-License-Identifier: Apache-2.0

//! M1-20 (H). `repeat` and `if`.

use crate::expr;
use crate::resolved::{Cx, Val};
use crate::schema::{Stmt, is_id};
use konyok_core::{Error, Result};

/// M1-20.
/// * `Stmt::Repeat { n, as, do }`: `n` evaluated on `cx` must be an `Int` in
///   `0..=cx.lim.max_nodes`; `as` must be an id ([`crate::schema::is_id`]) other than `i`; for
///   `k` in `0..n`: push `(as, Int(k))` on `cx.vars`, expand `do` ([`super::stmts`]), pop.
///   (The node budget of [`Cx::push`] bounds the total.)
/// * `Stmt::If { if, then, else }`: the condition must evaluate to a `Bool`; expand `then` or
///   `else`.
/// * Any other statement → `Error::Internal`.
///
/// Other errors are `Error::Format`.
pub fn control(s: &Stmt, cx: &mut Cx<'_>) -> Result<()> {
    match s {
        Stmt::Repeat(r) => {
            let n = match expr::eval_str(&r.n.0, cx, &cx.lim)? {
                Val::Int(n) => n,
                _ => return Err(Error::Format("repeat count must be an integer".into())),
            };
            let max = i64::try_from(cx.lim.max_nodes).unwrap_or(i64::MAX);
            if !(0..=max).contains(&n) {
                return Err(Error::Format(format!("repeat count {n} out of range")));
            }
            if r.var == "i" || !is_id(&r.var) {
                return Err(Error::Format(format!("bad repeat variable {:?}", r.var)));
            }
            for k in 0..n {
                cx.vars.push((r.var.clone(), Val::Int(k)));
                let res = super::stmts(&r.body, cx);
                cx.vars.pop();
                res?;
            }
            Ok(())
        }
        Stmt::If(f) => {
            let c = match expr::eval_str(&f.cond.0, cx, &cx.lim)? {
                Val::Bool(b) => b,
                _ => return Err(Error::Format("if condition must be a boolean".into())),
            };
            super::stmts(if c { &f.then } else { &f.els }, cx)
        }
        _ => Err(Error::Internal(
            "control called on a non-control statement".into(),
        )),
    }
}
