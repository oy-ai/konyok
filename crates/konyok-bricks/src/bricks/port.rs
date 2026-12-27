// SPDX-License-Identifier: Apache-2.0

//! N07 re-spec (O): brick `port`, a declared host input of an attached graph (opset-1 amendment;
//!  C6, 5A04: a drafter's tapped host features, an MTP head's host stream).
//!
//! () → v. Attrs: `kind` act | ids | pos | idx | sel (default act); `dims` the row dims after T,
//! 0 to 3 ints in 1..=2^20 (`ids`: none). No weights, no state. The host hands the value over
//! (the attach protocol checks its type against this one); `eval` refuses.

use crate::attr::{bad, ints, only, ty, word};
use crate::attr::prelude::*;
use konyok_core::Error;

#[derive(Debug)]
pub struct Port;

impl Plugin for Port {
    fn id(&self) -> &'static str {
        "port"
    }
}

impl Brick for Port {
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
        only(a, &["kind", "dims"])?;
        if !ins.is_empty() {
            return Err(bad("port: takes no inputs"));
        }
        let kind = match word(a, "kind", &["act", "ids", "pos", "idx", "sel"])?.unwrap_or("act") {
            "ids" => VKind::Ids,
            "pos" => VKind::Pos,
            "idx" => VKind::Idx,
            "sel" => VKind::Sel,
            _ => VKind::Act,
        };
        let dims = ints(a, "dims", 1, 1 << 20)?.unwrap_or_default();
        if dims.len() > 3 || (kind == VKind::Ids) != dims.is_empty() {
            return Err(bad(format!(
                "port: dims {dims:?}: 1 to 3 row dims (none for ids)"
            )));
        }
        let row: Vec<u32> = dims.iter().map(|&d| d as u32).collect();
        Ok(Sig {
            outs: vec![ty(kind, &row)],
            weights: Vec::new(),
            state: None,
        })
    }

    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>> {
        let _ = (a, ins, w, st, seqs);
        Err(Error::Unsupported(
            "port: the host hands its value over".into(),
        ))
    }
}

konyok_core::register!(BrickRegistry, Port);
