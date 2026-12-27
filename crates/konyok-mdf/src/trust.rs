// SPDX-License-Identifier: Apache-2.0

//! 5Q02 (H). Trust (V9, D7).

use crate::schema::{Mdf, Source};
use konyok_core::{Error, Result};

/// 5Q02. An untrusted document names only `shards`, `self` and `sibling` sources (in `sources`
/// and `attach`), never `compose`; every `sibling` glob passes [`glob_ok`].
pub fn check(m: &Mdf, trusted: bool) -> Result<()> {
    if !trusted && !m.compose.is_empty() {
        return Err(Error::Unsupported(
            "an untrusted document may not compose".into(),
        ));
    }
    let named = m
        .sources
        .iter()
        .map(|(k, s)| (format!("source {k:?}"), s))
        .chain(
            m.attach
                .iter()
                .map(|(k, a)| (format!("attach {k:?}"), &a.src)),
        );
    for (at, s) in named {
        check_source(&at, s, trusted)?;
    }
    Ok(())
}

fn check_source(at: &str, s: &Source, trusted: bool) -> Result<()> {
    if let Some(g) = &s.sibling
        && !glob_ok(g)
    {
        return Err(Error::Format(format!(
            "{at}: sibling glob {g:?} must be a bare file-name pattern"
        )));
    }
    if !trusted && (s.path.is_some() || s.reference.is_some()) {
        return Err(Error::Format(format!(
            "{at}: an untrusted document may name only shards, self and sibling sources"
        )));
    }
    Ok(())
}

/// A `sibling` glob names a file beside the model: no `/`, `\\`, `..`.
pub fn glob_ok(g: &str) -> bool {
    !g.contains(['/', '\\']) && !g.contains("..")
}
