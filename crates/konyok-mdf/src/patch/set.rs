// SPDX-License-Identifier: Apache-2.0

//! M1-15 (H). `--mdf-set` / `KONYOK_MDF_SET` items.

use crate::limits::Limits;
use crate::schema::Patch;
use konyok_core::{Error, Result};

/// M1-15. `path=<yaml flow value>` → `Patch::Set`. Split at the first `=`; the path is trimmed
/// and must pass [`crate::path::parse`]; the value is parsed by [`crate::yaml::parse`] with
/// `lim` (so `2` is `Int`, `q8_0` is `Str`, `[1, 2]` is a `Seq`, `'2'` is `Str`). No `=`, an
/// empty path or an empty (all-whitespace) value → `Error::InvalidInput`; yaml errors propagate.
pub fn parse_set(s: &str, lim: &Limits) -> Result<Patch> {
    let (raw_path, raw_value) = s
        .split_once('=')
        .ok_or_else(|| Error::InvalidInput(format!("--mdf-set {s:?}: expected path=value")))?;
    let path = raw_path.trim();
    if path.is_empty() {
        return Err(Error::InvalidInput(format!("--mdf-set {s:?}: empty path")));
    }
    let value = raw_value.trim();
    if value.is_empty() {
        return Err(Error::InvalidInput(format!("--mdf-set {s:?}: empty value")));
    }
    crate::path::parse(path)?;
    let to = crate::yaml::parse(value, lim)?;
    Ok(Patch::Set {
        path: path.to_string(),
        to,
    })
}
