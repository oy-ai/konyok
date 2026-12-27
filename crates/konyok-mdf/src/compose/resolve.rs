// SPDX-License-Identifier: Apache-2.0

//! 5M05 (S). Resolve a compose document (2.4, C1).

use crate::compose::{At, Composed, Lookup, PartRef, STREAM, Seam};
use crate::limits::Limits;
use crate::node::Node;
use crate::resolved::{Aliases, Attached, Env, HParams, Segment, Sources, Val};
use crate::schema::{Family, Part, Patch};
use konyok_core::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// 5M05. Overrides; `quirks` present = error; schema (`compose` and no `graph`, `family:
/// causal_lm`); each taken source resolved alone on its own header; [`crate::compose::check`];
/// parts in order (one `pre` first, one `post` last); a take after another source or an
/// `adapt` starts a run and carries nothing but [`crate::compose::STREAM`] (C1); `ssa`; `bind`
/// on all sources; hparams = own + `<src>.<name>`; sha256 over the document and the sources'.
///
/// C1/D4 amendment (O): the values the `inject` node of the FIRST part (`pre`) writes besides the
/// stream (`pos`, `lim`: inject sidecars, decided by that producer, not by name) keep their names
/// in every run and may cross. A later part of another source whose own `pre` has an `inject`
/// writing such a name (conflicting producer), and a run reading a value its source's `inject`
/// writes that the first part did not produce (missing producer), are errors naming both sides.
pub fn resolve(
    mut doc: Node,
    srcs: &Sources,
    lookup: &Lookup<'_>,
    over: &[Patch],
    lim: &Limits,
) -> Result<Composed> {
    let bad = |m: &str| Error::Format(format!("compose: {m}"));
    for p in over {
        crate::patch::apply(&mut doc, p)?;
    }
    let mdf = crate::schema::from_node(&doc)?;
    if !mdf.quirks.is_empty() {
        return Err(bad("`quirks` are not allowed"));
    }
    if mdf.compose.is_empty() || !mdf.graph.is_empty() || mdf.family != Family::CausalLm {
        return Err(bad("needs `compose`, no `graph`, `family: causal_lm`"));
    }
    let split = |take: &str| -> Result<(String, Segment)> {
        let seg = match take.rsplit_once('.') {
            Some((_, "pre")) => Segment::Pre,
            Some((_, "layers")) => Segment::Layers,
            Some((_, "post")) => Segment::Post,
            _ => {
                return Err(bad(&format!(
                    "take `{take}`: want <source>.pre|layers|post"
                )));
            }
        };
        Ok((take.rsplit_once('.').map_or("", |s| s.0).to_string(), seg))
    };
    let mut parts = BTreeMap::new();
    for p in &mdf.compose {
        let Part::Take { take, .. } = p else { continue };
        let (id, _) = split(take)?;
        if parts.contains_key(&id) {
            continue;
        }
        let ix = srcs
            .0
            .get(&id)
            .ok_or_else(|| Error::InvalidInput(format!("source `{id}` not found")))?;
        let named = mdf.sources.get(&id).and_then(|s| s.mdf.as_deref());
        let d = lookup(&id, ix, named)?;
        let alone = Sources::main(ix.meta.clone(), ix.ti.clone());
        parts.insert(
            id,
            crate::compose::unify(crate::resolve::resolve(d, &alone, &[], lim)?)?,
        );
    }
    let tokenizer = crate::compose::check(&mdf, srcs)?;

    let mut hp = HParams::default();
    if let Some(own) = srcs.0.get(&tokenizer).filter(|_| !mdf.hparams.is_empty()) {
        let arch = own
            .meta
            .get("general.architecture")
            .and_then(|v| v.as_str());
        for (name, spec) in mdf.hparams.iter() {
            let v =
                crate::hparam::read(name, spec, arch.unwrap_or(&mdf.id), &own.meta, &own.ti, lim)?;
            hp.0.insert(name.to_string(), v);
        }
        crate::hparam::finish(&mdf, &mut hp)?;
    }
    for (id, r) in &parts {
        for (k, v) in &r.hparams.0 {
            hp.0.insert(format!("{id}.{k}"), v.clone());
        }
    }
    let int = |e: &str| match crate::expr::eval_str(e, &Fields(&hp), lim)? {
        Val::Int(v) => Ok(v),
        v => Err(bad(&format!("`{e}` is {v:?}, want an integer"))),
    };

    let (mut at, mut nodes, mut seams) = (At::default(), Vec::new(), Vec::new());
    let (mut prev, mut adapted, mut a0, mut k) = (None::<PartRef>, false, 0, 0);
    let mut side: Option<(String, String, BTreeSet<String>)> = None;
    for (i, p) in mdf.compose.iter().enumerate() {
        let (first, last) = (i == 0, i + 1 == mdf.compose.len());
        let (take, range) = match p {
            Part::Take { take, range } => (take, range),
            Part::Adapt { adapt, w, to, norm } if !first && !last => {
                let to = to.as_ref().map(|t| int(&t.0)).transpose()?;
                at.segment = prev.as_ref().map_or(Segment::Pre, |q| q.segment);
                nodes.extend(crate::compose::lower(
                    *adapt,
                    w.as_ref(),
                    to,
                    *norm,
                    k,
                    &at,
                )?);
                (adapted, k) = (true, k + 1);
                continue;
            }
            Part::Adapt { .. } => return Err(bad("`pre` comes first and `post` last")),
        };
        let (src, segment) = split(take)?;
        if (segment == Segment::Pre) != first || (segment == Segment::Post) != last {
            return Err(bad("one `pre` first and one `post` last"));
        }
        let layers = match range {
            Some([lo, hi]) => {
                let n = |e: &crate::schema::ExprText| {
                    int(&e.0).and_then(|v| u32::try_from(v).map_err(|_| bad(&format!("range {v}"))))
                };
                Some((n(lo)?, n(hi)?))
            }
            None => None,
        };
        let pr = PartRef {
            src,
            segment,
            layers,
        };
        let r = &parts[&pr.src];
        let starts = adapted || prev.as_ref().is_some_and(|q| q.src != pr.src);
        at.run += u32::from(starts);
        let stream = crate::compose::stream(r)?;
        let mut new = crate::compose::take(r, &pr, &stream, &mut at)?;
        let own = sidecars(r, &stream);
        let (first_take, first_src, names) =
            side.get_or_insert_with(|| (take.clone(), pr.src.clone(), own.clone()));
        if *first_src != pr.src
            && let Some(x) = own.intersection(names).next()
        {
            return Err(bad(&format!(
                "`{take}` (run {}) is from `{}`, whose own `pre` has an `inject` writing `{x}`; \
                 the first part `{first_take}` (run 0, `{first_src}`) already produces it \
                 (conflicting producers)",
                at.run, pr.src
            )));
        }
        let scoped = |x: &str| format!("r{}:{x}", at.run);
        for n in &mut new {
            for x in n.ins.iter_mut().chain(n.outs.iter_mut()) {
                if let Some(s) = names.iter().find(|s| *x == scoped(s)) {
                    x.clone_from(s);
                }
            }
        }
        if starts {
            let mut c = crate::compose::carried(&new);
            c.remove(STREAM);
            c.retain(|x| !names.contains(x));
            if let Some(x) = own.iter().find(|x| c.contains(&scoped(x))) {
                return Err(bad(&format!(
                    "run {} (`{take}`) reads `{x}`, which `{}`'s `inject` writes in its `pre`, but \
                     no part produced it: the first part `{first_take}` (`{first_src}`) has no \
                     `inject` writing `{x}` (missing producer)",
                    at.run, pr.src
                )));
            }
            if !c.is_empty() {
                return Err(bad(&format!(
                    "`{take}` starts a run but carries {c:?}; only `{STREAM}` may cross"
                )));
            }
        }
        if let Some(from) = prev.take() {
            let adapt = a0..nodes.len();
            seams.push(Seam {
                from,
                to: pr.clone(),
                adapt,
                node: nodes.len(),
            });
        }
        nodes.extend(new);
        (prev, adapted, a0) = (Some(pr), false, nodes.len());
    }
    crate::expand::ssa(&mut nodes)?;
    let weights = crate::bind::bind(&nodes, srcs, &Aliases::new())?;
    let layers: Vec<_> = mdf.spec.iter().cloned().collect();
    let spec = crate::spec::effective(&layers, &Attached::declared(&mdf))?;
    let json = serde_json::to_string(&doc)
        .map_err(|e| Error::Format(format!("document not serialisable: {e}")))?;
    let shas: BTreeSet<&str> = parts.values().map(|r| r.sha256.as_str()).collect();
    let sha256 = konyok_loader::source::sha256_hex(format!("{json}{shas:?}").as_bytes());
    let r = crate::resolved::Resolved {
        id: mdf.id.clone(),
        family: mdf.family,
        rev: mdf.rev.unwrap_or(0),
        hparams: hp,
        kinds: at.kinds,
        nodes,
        weights,
        states: at.states,
        applied: Vec::new(),
        sha256,
        spec,
        preprocess: None,
        taps: mdf.taps.clone(),
    };
    Ok(Composed {
        r,
        seams,
        tokenizer,
        parts,
    })
}

/// The inject sidecars of `r`: what its `pre`'s `inject` nodes write besides `stream`.
fn sidecars(r: &crate::resolved::Resolved, stream: &str) -> BTreeSet<String> {
    r.nodes
        .iter()
        .filter(|n| n.segment == Segment::Pre && n.op == "inject")
        .flat_map(|n| n.outs.iter())
        .filter(|o| *o != stream)
        .cloned()
        .collect()
}

/// `<src>.<name>` reads the composed hparam of that name.
struct Fields<'a>(&'a HParams);

impl Env for Fields<'_> {
    fn var(&self, name: &str) -> Option<Val> {
        self.0.var(name)
    }
    fn field(&self, src: &str, name: &str) -> Option<Val> {
        self.0.var(&format!("{src}.{name}"))
    }
    fn expand(&self, tmpl: &str) -> Result<String> {
        self.0.expand(tmpl)
    }
}
