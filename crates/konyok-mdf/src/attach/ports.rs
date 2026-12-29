// SPDX-License-Identifier: Apache-2.0

//! The linked ports of an attachment: which value of the host each `port` node of its graph reads.

use super::HostPort;
use crate::resolved::Resolved;
use crate::schema::{Attach, AttachKind};
use konyok_core::{Error, Result};

/// `a.ports` of the attachment `id`, in document order: only kinds `drafter` and `mtp` may name
/// ports; every key must be the id of a node with `op == "port"` in the part and every value a
/// value some node of the host writes in its `outs`; a refusal is `Error::Format` naming the
/// attachment.
pub fn ports(
    id: &str,
    a: &Attach,
    part: Option<&Resolved>,
    host: &Resolved,
) -> Result<Vec<HostPort>> {
    if a.ports.is_empty() {
        return Ok(vec![]);
    }
    if !matches!(a.kind, AttachKind::Drafter | AttachKind::Mtp) {
        return Err(Error::Format(format!(
            "attach {id:?}: kind {:?} has no ports",
            a.kind
        )));
    }
    let Some(part) = part else {
        return Err(Error::Format(format!(
            "attach {id:?}: kind {:?} has no part",
            a.kind
        )));
    };
    let mut out = Vec::with_capacity(a.ports.len());
    for (port, value) in a.ports.iter() {
        if !part
            .nodes
            .iter()
            .any(|node| node.op == "port" && node.id == port)
        {
            return Err(Error::Format(format!(
                "attach {id:?}: {port:?} is not a port node of the part"
            )));
        }
        if !host
            .nodes
            .iter()
            .any(|node| node.outs.iter().any(|written| written == value))
        {
            return Err(Error::Format(format!(
                "attach {id:?}: {value:?} is not a value of the host"
            )));
        }
        out.push(HostPort {
            port: port.to_string(),
            value: value.to_string(),
        });
    }
    Ok(out)
}
