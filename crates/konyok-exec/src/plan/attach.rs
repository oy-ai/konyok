// SPDX-License-Identifier: Apache-2.0

//! Task W2-18 (S): attached models (`ds:serve.rs:155–168` `find_dspark`, `q:serve.rs @m 140–152`
//! `find_mtp`, option `mmproj`): their plans on the target's context, `draft(src, ..)`.
//!
//! An attachment is the host MDF's `attach` entry of the kind asked for, resolved by
//! [`konyok_mdf::attach::resolve`] against the host's header (quirks applied: Flash-Next's MTP
//! becomes a sibling) and the attached file: its part ([`AttachPlan::part`]) is planned like the
//! host, on the host's limits, with its own [`PlanLoad`]; a drafter or MTP part reads the
//! target's tensors as source `host`. [`PlanModel::emit`] runs `CallKind::Draft` on the drafter
//! or MTP part and `CallKind::Vision` on the vision part. Finding the sibling files on disk
//! (`find_dspark`, `find_mtp`, `mmproj`) is the opener's (5E06 `open::resolve`); here the source
//! is given.

use super::cx::PlanLoad;
use super::run::{CallKind, PlanModel};
use super::vision::PlanVision;
use konyok_core::{Error, Result};
use konyok_ir::Graph;
use konyok_loader::source::WeightSource;
use konyok_mdf::attach::AttachPlan;
use konyok_mdf::resolved::{SourceIx, Sources};
use konyok_mdf::schema::{Attach, AttachKind};
use konyok_mdf::{Limits, Mdf, MdfRegistry, Node};
use konyok_plan::plan::Plan;
use std::sync::Arc;

/// One attached part: its resolution, graph, load context and plans.
#[derive(Debug)]
pub(crate) struct Part {
    pub(crate) plan: AttachPlan,
    pub(crate) g: Arc<Graph>,
    pub(crate) ld: PlanLoad,
    pub(crate) plans: Vec<Plan>,
}

/// The attachments of a [`PlanModel`] (W2-18): at most one per kind.
#[derive(Debug, Default)]
pub(crate) struct Attached {
    pub(crate) parts: Vec<Part>,
    /// In-file attachments that did not resolve (the model loads without them): kind, error.
    pub(crate) failed: Vec<(AttachKind, String)>,
}

fn wanted(k: CallKind) -> &'static [AttachKind] {
    match k {
        CallKind::Draft => &[AttachKind::Drafter, AttachKind::Mtp],
        CallKind::Vision => &[AttachKind::Vision],
        CallKind::Tokens | CallKind::Embd => &[],
    }
}

impl Attached {
    /// The part a call of `k` runs: the drafter or MTP head for `Draft`, the vision encoder for
    /// `Vision`.
    pub(crate) fn of(&mut self, k: CallKind) -> Option<&mut Part> {
        let i = self.index_of(k)?;
        Some(&mut self.parts[i])
    }
    /// The index in [`Attached::parts`] of the part a call of `k` runs ([`Attached::of`]).
    pub(crate) fn index_of(&self, k: CallKind) -> Option<usize> {
        let want = wanted(k);
        self.parts.iter().position(|p| want.contains(&p.plan.kind))
    }
    /// Why no part of a call of `k` is open.
    pub(crate) fn why(&self, k: CallKind) -> String {
        let want = wanted(k);
        match self.failed.iter().find(|f| want.contains(&f.0)) {
            Some((kind, e)) => format!("{k:?}: the in-file {kind:?} attachment failed: {e}"),
            None => format!("{k:?}: no attachment of that kind is open"),
        }
    }
    /// The part of kind `k`.
    pub(crate) fn kind(&self, k: AttachKind) -> Option<&Part> {
        self.parts.iter().find(|p| p.plan.kind == k)
    }
}

fn index(src: &dyn WeightSource) -> Result<SourceIx> {
    Ok(SourceIx {
        meta: src.metadata().clone(),
        ti: konyok_mdf::tensors::index(src)?,
    })
}

/// A built-in MDF's document.
fn builtin(id: &str, lim: &Limits) -> Result<Node> {
    konyok_mdf::yaml::parse(MdfRegistry::require(id)?.def().yaml, lim)
}

/// The host's MDF with its quirks applied on its own header (`None`: not a built-in MDF).
fn host_mdf(m: &PlanModel, main: &SourceIx, lim: &Limits) -> Result<Option<Mdf>> {
    if MdfRegistry::require(&m.r.id).is_err() {
        return Ok(None);
    }
    let (doc, _) = konyok_mdf::resolve::document(builtin(&m.r.id, lim)?, main, &[])?;
    konyok_mdf::schema::from_node(&doc).map(Some)
}

/// Resolve the host's entry `id` on `src` and plan its part on the host's limits.
fn attach_one(
    m: &mut PlanModel,
    host: &Mdf,
    main: &SourceIx,
    id: &str,
    a: &Attach,
    src: Arc<dyn WeightSource>,
    lim: &Limits,
) -> Result<()> {
    let one = Mdf {
        attach: konyok_mdf::schema::OrdMap(vec![(id.to_string(), a.clone())]),
        ..host.clone()
    };
    let mut srcs = Sources::main(main.meta.clone(), main.ti.clone());
    let sid = konyok_mdf::attach::src_id(id, a);
    if sid != "main" {
        srcs.0.insert(sid, index(src.as_ref())?);
    }
    let look = |_: &str, _: &SourceIx, mdf: Option<&str>| -> Result<Node> {
        let name = mdf.ok_or_else(|| {
            Error::Format(format!(
                "attach {id:?}: no `mdf` names the part's definition"
            ))
        })?;
        builtin(name, lim)
    };
    let plan = konyok_mdf::attach::resolve(&m.r, &one, &srcs, &look, lim)?
        .into_iter()
        .next()
        .ok_or_else(|| Error::NotFound(format!("attach {id:?}: its source is not open")))?;
    let Some(r) = plan.part.clone() else {
        return Err(Error::Unsupported(format!(
            "attach {id:?} ({:?}) has no graph to plan",
            a.kind
        )));
    };
    let mut g = konyok_ir::build::types(&r)?;
    konyok_ir::build::weights(&mut g, &r)?;
    konyok_ir::build::states(&mut g)?;
    konyok_ir::seam::ports(&m.r, &m.g, &plan, &g)?;
    let (r, g) = (Arc::new(r), Arc::new(g));
    let mut ld = PlanLoad::header(r, g.clone(), src, m.ld.max_t(), m.ld.max_ctx())?;
    ld.set_target(m.ld.target());
    if a.kind != AttachKind::Vision
        && let Some(h) = m.ld.source("main")
    {
        ld.with_source("host", h.clone());
    }
    let kind = plan.kind;
    if kind == AttachKind::Mtp && m.ld.headless() {
        m.ld.set_headless(false);
        m.plans.clear();
    }
    m.att.parts.retain(|p| p.plan.kind != kind);
    m.att.parts.push(Part {
        plan,
        g,
        ld,
        plans: Vec::new(),
    });
    Ok(())
}

/// W2-18. Attach `src` (a drafter, an MTP file, a vision projector) to `m` as its MDF's
/// `attach` entry of `kind` says; an in-file MTP (`self`) is attached by `PlanModel` itself.
pub fn open(m: &mut PlanModel, kind: AttachKind, src: Arc<dyn WeightSource>) -> Result<()> {
    let lim = Limits::DEFAULT;
    let main_src =
        m.ld.source("main")
            .cloned()
            .ok_or_else(|| Error::Internal("PlanModel: no main source".into()))?;
    let main = index(main_src.as_ref())?;
    let host = host_mdf(m, &main, &lim)?.ok_or_else(|| {
        Error::Unsupported(format!(
            "{}: not a built-in model definition, no attachments",
            m.r.id
        ))
    })?;
    let (id, a) = host
        .attach
        .0
        .iter()
        .find(|(_, a)| a.kind == kind)
        .ok_or_else(|| {
            Error::InvalidInput(format!("{}: no attachment of kind {kind:?}", m.r.id))
        })?;
    if a.src.this == Some(true) {
        return Err(Error::InvalidInput(format!(
            "{}: attach {id:?} is in the model's own file (attached on load)",
            m.r.id
        )));
    }
    let (id, a) = (id.clone(), a.clone());
    attach_one(m, &host, &main, &id, &a, src, &lim)
}

/// Take the part of `kind` out again, before the first plan is built: nothing of it is mapped, and
/// the trunk keeps no rows for it.
pub(crate) fn close(m: &mut PlanModel, kind: AttachKind) {
    m.att.parts.retain(|part| part.plan.kind != kind);
    if kind == AttachKind::Mtp {
        m.ld.set_headless(true);
        m.plans.clear();
    }
}

/// Attach every entry of the host's MDF whose source is the model's own file (`self`); one that
/// does not resolve is recorded ([`Attached::why`]) and the model loads without it.
pub(crate) fn open_self(m: &mut PlanModel) -> Result<()> {
    let lim = Limits::DEFAULT;
    let Some(main_src) = m.ld.source("main").cloned() else {
        return Ok(());
    };
    if MdfRegistry::require(&m.r.id).is_err() {
        return Ok(());
    }
    let main = index(main_src.as_ref())?;
    let Some(host) = host_mdf(m, &main, &lim)? else {
        return Ok(());
    };
    let own: Vec<(String, Attach)> = host
        .attach
        .0
        .iter()
        .filter(|(_, a)| a.src.this == Some(true) && a.kind != AttachKind::Lora)
        .cloned()
        .collect();
    for (id, a) in own {
        if let Err(e) = attach_one(m, &host, &main, &id, &a, main_src.clone(), &lim) {
            m.att.failed.push((a.kind, e.to_string()));
        }
    }
    Ok(())
}

/// The vision encoder of `m`'s attached vision part (V11b), `None` without one.
pub fn vision(m: &PlanModel) -> Result<Option<PlanVision>> {
    match m.att.kind(AttachKind::Vision) {
        Some(p) => PlanVision::of(&p.plan, &m.r).map(Some),
        None => Ok(None),
    }
}
