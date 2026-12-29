// SPDX-License-Identifier: Apache-2.0

//! 5A03 (S). Resolve every attachment of a host (C6, D9).

use crate::attach::{AttachPlan, opts, ports, src_id, taps};
use crate::compose::Lookup;
use crate::limits::Limits;
use crate::resolved::{Resolved, Sources};
use crate::schema::{AttachKind, Family, Mdf};
use konyok_core::{Error, Result};

/// 5A03. One plan per `m.attach` entry in order: a `sibling` source missing from `srcs` is
/// skipped; the part is resolved on its own header (family per D9; a drafter / mtp part also
/// sees the host's `main` as source `host`); then
/// [`crate::attach::taps`], [`crate::attach::ports`], [`crate::attach::opts`].
pub fn resolve(
    host: &Resolved,
    m: &Mdf,
    srcs: &Sources,
    lookup: &Lookup<'_>,
    lim: &Limits,
) -> Result<Vec<AttachPlan>> {
    let mut plans = Vec::new();
    for (id, a) in &m.attach.0 {
        let src = src_id(id, a);
        let Some(ix) = srcs.0.get(&src) else {
            if a.src.sibling.is_some() {
                continue;
            }
            return Err(Error::NotFound(format!("attach {id:?}: no source {src:?}")));
        };
        let part = match a.kind {
            AttachKind::Lora => None,
            k => {
                let want = if k == AttachKind::Vision {
                    Family::Vision
                } else {
                    Family::Drafter
                };
                let doc = lookup(&src, ix, a.mdf.as_deref())?;
                let mut own = Sources::main(ix.meta.clone(), ix.ti.clone());
                if let (true, Some(h)) = (k != AttachKind::Vision, srcs.0.get("main")) {
                    own.0.insert("host".into(), h.clone());
                }
                let r = crate::resolve::resolve(doc, &own, &[], lim)?;
                if r.family != want {
                    return Err(Error::InvalidInput(format!(
                        "attach {id:?}: {:?} needs an MDF of family {want:?}, got {:?}",
                        a.kind, r.family
                    )));
                }
                Some(r)
            }
        };
        plans.push(AttachPlan {
            id: id.clone(),
            kind: a.kind,
            src,
            taps: taps(a, host, lim)?,
            ports: ports(id, a, part.as_ref(), host)?,
            opts: opts(a.kind, &a.opts, part.as_ref(), lim)?,
            part,
        });
    }
    Ok(plans)
}
