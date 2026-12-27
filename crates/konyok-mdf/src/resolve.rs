// SPDX-License-Identifier: Apache-2.0

//! M1-25 (H). The whole pipeline, header-only.

use crate::limits::Limits;
use crate::node::Node;
use crate::resolved::{Aliases, Attached, Cx, HParams, Resolved, SourceIx, Sources};
use crate::schema::{Family, Patch};
use konyok_core::{Error, Result};

/// M1-25. Resolve `doc` against `srcs` (`main` required) in this order:
/// 1. each override of `over` ([`crate::patch::apply`]);
/// 2. quirks ([`crate::quirk::apply_all`] on `main`) → `applied`;
/// 3. [`crate::schema::from_node`]; a non-empty `compose` → `Unsupported` ("compose documents resolve through compose::resolve");
/// 4. `arch` = `general.architecture` of `main`, else the MDF id;
/// 5. every hparam ([`crate::hparam::read`] on the header of its `src`, default `main`; an
///    absent source reads as empty) then [`crate::hparam::finish`];
/// 6. kinds ([`crate::kinds::resolve`]; none → no layers);
/// 7. [`crate::expand::graph`] in a [`crate::resolved::Cx`], then [`crate::expand::ssa`];
/// 8. `family: causal_lm` → some node must write `logits`;
/// 9. [`crate::bind::bind`] with no aliases;
/// 10. `spec` = [`crate::spec::effective`] of the MDF's `spec` (one layer; none → no layer) with
///     `Attached::declared(&mdf)`; `preprocess` = [`crate::preprocess::check`] when present;
/// 11. `sha256` = lower-case hex sha256 of `serde_json::to_string(&doc)` after steps 1–2;
///     `rev` = the MDF's `rev`, else 0.
pub fn resolve(doc: Node, srcs: &Sources, over: &[Patch], lim: &Limits) -> Result<Resolved> {
    let main = srcs
        .0
        .get("main")
        .ok_or_else(|| Error::Format("sources: `main` is required".into()))?;
    let (doc, applied) = document(doc, main, over)?;
    let mdf = crate::schema::from_node(&doc)?;
    if !mdf.compose.is_empty() {
        return Err(Error::Unsupported(
            "compose documents resolve through compose::resolve".into(),
        ));
    }
    let arch = match main
        .meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
    {
        Some(a) => a.to_string(),
        None => mdf.id.clone(),
    };
    let mut hp = HParams::default();
    let none = SourceIx::default();
    for (name, spec) in mdf.hparams.iter() {
        let six = srcs.0.get(crate::hparam::src(spec)).unwrap_or(&none);
        let a = match six
            .meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
        {
            Some(a) => a,
            None => &arch,
        };
        let v = crate::hparam::read(name, spec, a, &six.meta, &six.ti, lim)?;
        hp.0.insert(name.to_string(), v);
    }
    crate::hparam::finish(&mdf, &mut hp)?;
    let kinds = match &mdf.kinds {
        Some(k) => crate::kinds::resolve(k, &hp, &main.meta, lim)?,
        None => Vec::new(),
    };
    let mut cx = Cx::new(&mdf, &hp, &main.ti, *lim, &arch, kinds.clone());
    cx.meta = Some(&main.meta);
    crate::expand::graph(&mut cx)?;
    let (mut nodes, states) = (
        std::mem::take(&mut cx.nodes),
        std::mem::take(&mut cx.states),
    );
    crate::expand::ssa(&mut nodes)?;
    if mdf.family == Family::CausalLm && !nodes.iter().any(|n| n.outs.iter().any(|o| o == "logits"))
    {
        return Err(Error::Format(
            "causal_lm graph never writes `logits`".into(),
        ));
    }
    let weights = crate::bind::bind(&nodes, srcs, &Aliases::new())?;
    let layers: Vec<_> = mdf.spec.iter().cloned().collect();
    let spec = crate::spec::effective(&layers, &Attached::declared(&mdf))?;
    let preprocess = match &mdf.preprocess {
        Some(p) => Some(crate::preprocess::check(p, &hp, lim)?),
        None => None,
    };
    let json = serde_json::to_string(&doc)
        .map_err(|e| Error::Format(format!("document not serialisable: {e}")))?;
    Ok(Resolved {
        id: mdf.id.clone(),
        family: mdf.family,
        rev: mdf.rev.unwrap_or(0),
        hparams: hp,
        kinds,
        nodes,
        weights,
        states,
        applied,
        sha256: konyok_loader::source::sha256_hex(json.as_bytes()),
        spec,
        preprocess,
        taps: mdf.taps.clone(),
    })
}

/// 5Q06. Steps 1–2 of [`resolve`] (overrides, then quirks on `main`): the document and the
/// applied quirk ids. E8 / E7: an override `attach.<name> = false` removes that attachment (a no-op
/// when the document has none); quirks skip their patches of a removed or absent attachment
/// ([`crate::quirk::apply_all`]); an `attach` entry left `false` is dropped.
pub fn document(mut doc: Node, main: &SourceIx, over: &[Patch]) -> Result<(Node, Vec<String>)> {
    for p in over {
        if let Some(name) = attach_off(p) {
            if let Some(Node::Map(kv)) = doc.get_mut("attach") {
                kv.retain(|(k, _)| *k != name);
            }
            continue;
        }
        crate::patch::apply(&mut doc, p)?;
    }
    let applied = crate::quirk::apply_all(&mut doc, &main.meta, &main.ti)?;
    if let Some(Node::Map(kv)) = doc.get_mut("attach") {
        kv.retain(|(_, v)| *v != Node::Bool(false));
    }
    Ok((doc, applied))
}

/// `Set { attach.<name>, false }`: the attachment `<name>`.
fn attach_off(p: &Patch) -> Option<String> {
    let Patch::Set {
        path,
        to: Node::Bool(false),
    } = p
    else {
        return None;
    };
    match crate::path::parse(path).ok()?.0.as_slice() {
        [crate::schema::Seg::Key(a), crate::schema::Seg::Key(name)] if a == "attach" => {
            Some(name.clone())
        }
        _ => None,
    }
}
