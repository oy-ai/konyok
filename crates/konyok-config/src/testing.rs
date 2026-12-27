// SPDX-License-Identifier: Apache-2.0

//! Helpers for the per-crate `tests/knobs.rs` (T-KC; task 6K02-6K04 consume it).

use crate::{Error, R};

/// Check a `<crate>.fields.tsv` against the registered fields. One row per legacy name, tab
/// separated: `path`, `legacy name`, then the value (as TOML text, `-` = none) the name gives
/// when unset, `"0"`, `"1"` and one garbage value (`garbage`). Fails with the first differing
/// row, naming path, vector and both values.
pub fn check_tsv(tsv: &str) -> R<()> {
    let fields = crate::all_fields();
    for row in tsv
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let c: Vec<&str> = row.split('\t').collect();
        let bad = |m: String| Error::InvalidInput(format!("{}: {m}", c[0]));
        let [path, name, want @ ..] = c.as_slice() else {
            return Err(bad("short row".into()));
        };
        let f = fields.iter().find(|f| f.path == *path);
        let Some((f, (n, rule))) = f.and_then(|f| f.legacy.as_ref().map(|l| (f, l))) else {
            return Err(bad("no field with a legacy name".into()));
        };
        if n != name || want.len() != 4 {
            return Err(bad(format!(
                "legacy {n}, row {name} with {} values",
                want.len()
            )));
        }
        for (raw, w) in [None, Some("0"), Some("1"), Some("garbage")]
            .into_iter()
            .zip(want)
        {
            let w = (*w != "-")
                .then(|| {
                    format!("v = {w}")
                        .parse::<toml::Table>()
                        .map(|t| t["v"].clone())
                })
                .transpose()
                .map_err(|e| bad(format!("{w}: {e}")))?;
            let got = crate::legacy::apply(rule, raw, f);
            if got != w {
                return Err(bad(format!("{raw:?}: want {w:?}, got {got:?}")));
            }
        }
    }
    Ok(())
}
