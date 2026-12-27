// SPDX-License-Identifier: Apache-2.0

//! M1-47 (H). One brick application → one [`crate::resolved::FlatNode`].

use crate::expr;
use crate::node::Node;
use crate::resolved::{AttrVal, Cx, Env, FlatNode, Val, WeightRef};
use crate::schema::Op;
use konyok_core::{Error, Result};

/// M1-47. Emit the node for `o` with [`Cx::push`]:
/// * `id` = `o.id`, else `o.op`; `segment`, `layer` from `cx`; `kind` = `cx.kinds[layer]`
///   inside layers; `scope` = `cx.frame().scope`.
/// * `ins`: each name through [`Cx::read`] (all ins are read before any out is written);
///   `outs`: each through [`Cx::write`]; an out named `tokens` → error. `in_vals` / `out_vals`
///   stay empty.
/// * `attrs` in order: `Int` / `Float` / `Bool` → `AttrVal::Val`. A `Str` that is a bare
///   identifier (`[A-Za-z_][A-Za-z0-9_]*`) with no variable of that name in scope
///   (`Env::var` on `cx`) → `AttrVal::Lit`; a `Str` that [`crate::expr::lex`] rejects →
///   `Lit`; any other `Str` is evaluated ([`crate::expr::eval_str`] on `cx`, `cx.lim`) and its
///   errors propagate. A `Seq` → `Val(List)` of its elements by the same rules (an element
///   that is `Lit` → error). `Null` or `Map` → error.
/// * `weights`, one [`crate::resolved::WeightRef`] per `w` slot in order: `name` and
///   `fallback` expanded with `Env::expand` on `cx`; `src` default `"main"`; `optional` and
///   `via` copied; `site` as documented on [`crate::resolved::WeightRef::site`] (an explicit
///   `site` is expanded too).
/// * `state`: [`Cx::state`] of `o.state`. `<id>@<Expr>` (N08 re-spec) names the state `<id>` of
///   the same block instance at layer `Expr` (inside `layers` only): it must be declared already,
///   i.e. at this or an earlier layer (deepseek41: an index source reads the rows of its KV source,
///   `rows@last_le(kvl, i)`).
///
/// All errors are `Error::Format` naming the node id.
pub fn op(o: &Op, cx: &mut Cx<'_>) -> Result<()> {
    let id = o.id.clone().unwrap_or_else(|| o.op.clone());
    build(o, &id, cx).map_err(|e| {
        let msg = match e {
            Error::Format(m) => m,
            other => other.to_string(),
        };
        Error::Format(format!("node {id:?}: {msg}"))
    })
}

fn build(o: &Op, id: &str, cx: &mut Cx<'_>) -> Result<()> {
    let ins = o
        .ins
        .iter()
        .map(|n| cx.read(n))
        .collect::<Result<Vec<_>>>()?;
    if let Some(n) = o
        .outs
        .iter()
        .find(|n| crate::schema::INPUTS.contains(&n.as_str()))
    {
        return Err(Error::Format(format!("out {n:?} is read-only")));
    }
    let attrs = o
        .attrs
        .0
        .iter()
        .map(|(k, n)| Ok((k.clone(), attr(n, cx)?)))
        .collect::<Result<Vec<_>>>()?;
    let weights = weights(o, id, cx)?;
    let state = o.state.as_deref().map(|s| state(s, cx)).transpose()?;
    let kind = match cx.layer {
        Some(i) => Some(
            cx.kinds
                .get(i as usize)
                .cloned()
                .ok_or_else(|| Error::Format(format!("no kind for layer {i}")))?,
        ),
        None => None,
    };
    let mut outs = Vec::with_capacity(o.outs.len());
    for n in &o.outs {
        outs.push(cx.write(n));
    }
    let node = FlatNode {
        id: id.to_string(),
        op: o.op.clone(),
        segment: cx.segment,
        layer: cx.layer_inst(),
        kind,
        scope: cx.frame().scope.clone(),
        ins,
        outs,
        in_vals: Vec::new(),
        out_vals: Vec::new(),
        attrs,
        weights,
        state,
    };
    cx.push(node)
}

/// The concrete state id of `s`: `<id>`, or `<id>@<Expr>` at another layer instance.
fn state(s: &str, cx: &Cx<'_>) -> Result<String> {
    let Some((id, at)) = s.split_once('@') else {
        return cx.state(s);
    };
    let q = cx.state(id)?;
    let cur = cx
        .layer_inst()
        .ok_or_else(|| Error::Format(format!("state {s:?}: `@` needs a layer")))?;
    let rest = q
        .strip_prefix(&format!("{cur}."))
        .ok_or_else(|| Error::Format(format!("state {id:?} is not a layer state")))?;
    let l = match expr::eval_str(at, cx, &cx.lim)? {
        Val::Int(l) if l >= 0 => l,
        v => {
            return Err(Error::Format(format!(
                "state {s:?}: layer {v:?} is not an index"
            )));
        }
    };
    let q = format!("{l}.{rest}");
    if !cx.states.iter().any(|d| d.id == q) {
        return Err(Error::Format(format!(
            "state {s:?}: {q:?} is not declared at or before this layer"
        )));
    }
    Ok(q)
}

/// Prefix of a site: `layers.<i>.` inside `layers`, then the scope chain and a `.`.
fn site_prefix(cx: &Cx<'_>) -> String {
    let mut p = String::new();
    if let Some(i) = cx.layer {
        p.push_str(&format!("layers.{i}."));
    }
    if !cx.frame().scope.is_empty() {
        p.push_str(&cx.frame().scope);
        p.push('.');
    }
    p
}

fn weights(o: &Op, id: &str, cx: &mut Cx<'_>) -> Result<Vec<WeightRef>> {
    let prefix = site_prefix(cx);
    let slots = o.w.0.len();
    let mut out = Vec::with_capacity(slots);
    for (slot, spec) in &o.w.0 {
        let f = spec.full();
        let name = cx.expand(&f.name)?;
        let fallback = match &f.fallback {
            Some(t) => Some(cx.expand(t)?),
            None => None,
        };
        let site = match &f.site {
            Some(s) => format!("{prefix}{}", cx.expand(s)?),
            None if slots > 1 => format!("{prefix}{id}.{slot}"),
            None => format!("{prefix}{id}"),
        };
        out.push(WeightRef {
            slot: slot.clone(),
            name,
            src: f.src.clone().unwrap_or_else(|| "main".to_string()),
            optional: f.optional,
            fallback,
            via: crate::expand::freeze(&f.via, cx)?,
            site,
        });
    }
    Ok(out)
}

/// One attr value. A bare string that is not a variable, or does not lex, stays text.
fn attr(n: &Node, cx: &Cx<'_>) -> Result<AttrVal> {
    match (n, val_of(n, cx)?) {
        (Node::Str(s), None) => Ok(AttrVal::Lit(s.clone())),
        (_, Some(v)) => Ok(AttrVal::Val(v)),
        (_, None) => Err(Error::Format(
            "attr must be a number, bool, string or list".into(),
        )),
    }
}

/// `None` for a text that stays a literal (only at a `Str`; inside a list it is an error).
fn val_of(n: &Node, cx: &Cx<'_>) -> Result<Option<Val>> {
    Ok(Some(match n {
        Node::Bool(b) => Val::Bool(*b),
        Node::Int(i) => Val::Int(*i),
        Node::Float(f) => Val::Float(*f),
        Node::Str(s) => {
            if is_ident(s) && cx.var(s).is_none() {
                return Ok(None);
            }
            if expr::lex(s, &cx.lim).is_err() {
                return Ok(None);
            }
            expr::eval_str(s, cx, &cx.lim)?
        }
        Node::Seq(xs) => {
            let mut v = Vec::with_capacity(xs.len());
            for x in xs {
                match val_of(x, cx)? {
                    Some(val) => v.push(val),
                    None => {
                        return Err(Error::Format(
                            "list element must be a number, bool or expression".into(),
                        ));
                    }
                }
            }
            Val::List(v)
        }
        Node::Null | Node::Map(_) => {
            return Err(Error::Format(
                "attr must be a number, bool, string or list".into(),
            ));
        }
    }))
}

fn is_ident(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(a) if a.is_ascii_alphabetic() || a == '_')
        && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
}
