// SPDX-License-Identifier: Apache-2.0

//! M1-29 (H). Choose the MDF text.

use crate::resolved::{BuiltinMdf, Chosen, Embedded, EmbeddedPolicy, Origin};
use konyok_core::{Error, Result};

/// M1-29. Highest layer present wins (2.3): a `sidecar` (`Origin::Sidecar`, trusted); else the
/// embedded MDF when the policy is `PreferRev` and (no built-in, or its `rev` > the built-in's)
/// (`Origin::Embedded`, untrusted); else the built-in (`Origin::Builtin`, trusted). Nothing
/// usable → `Error::NotFound`; when the only candidate is embedded and the policy is `Deny`, the
/// message says the policy refused it.
pub fn select(
    builtin: Option<&BuiltinMdf>,
    emb: Option<&Embedded>,
    sidecar: Option<&str>,
    pol: EmbeddedPolicy,
) -> Result<Chosen> {
    if let Some(yaml) = sidecar {
        return Ok(Chosen {
            yaml: yaml.to_string(),
            origin: Origin::Sidecar,
            trusted: true,
        });
    }
    let prefer_emb = matches!(pol, EmbeddedPolicy::PreferRev);
    if let Some(e) = emb.filter(|e| prefer_emb && builtin.is_none_or(|b| e.rev > b.rev)) {
        return Ok(Chosen {
            yaml: e.yaml.clone(),
            origin: Origin::Embedded,
            trusted: false,
        });
    }
    if let Some(b) = builtin {
        return Ok(Chosen {
            yaml: b.yaml.to_string(),
            origin: Origin::Builtin,
            trusted: true,
        });
    }
    if emb.is_some() && !prefer_emb {
        return Err(Error::NotFound(
            "embedded MDF refused: embedded policy is Deny and no built-in or sidecar MDF exists"
                .into(),
        ));
    }
    Err(Error::NotFound(
        "no MDF: no sidecar, embedded or built-in MDF is available".into(),
    ))
}
