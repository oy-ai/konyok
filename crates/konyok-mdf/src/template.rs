// SPDX-License-Identifier: Apache-2.0

//! M1-08 (H). Template expansion (2.1 `Tmpl`).

use konyok_core::{Error, Result};
use konyok_loader::gguf::escape_name;

use crate::limits::Limits;

/// M1-08. Replace every `{name}` in `t` with its value from `vars` (the last pair with that
/// name wins).
///
/// * `{` without a closing `}`, a `}` without an opening `{`, an empty or nested name, or an
///   unknown name → error naming it.
/// * The result must be 1..=256 bytes (`crate::limits::Limits::DEFAULT.max_tmpl_bytes`) of
///   `[A-Za-z0-9_.-]`; otherwise an error that quotes it escaped with
///   `konyok_loader::gguf::escape_name`. (Checked on the result, so a variable value with a space
///   or a `/` fails too.)
/// * All errors are `Error::Format`.
pub fn expand(t: &str, vars: &[(&str, &str)]) -> Result<String> {
    let bad = |why: &str| Error::Format(format!("template {}: {why}", escape_name(t)));
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(pos) = rest.find(['{', '}']) {
        out.push_str(&rest[..pos]);
        let tail = &rest[pos..];
        if tail.starts_with('}') {
            return Err(bad("stray '}'"));
        }
        let close = tail
            .find('}')
            .ok_or_else(|| bad("'{' without a closing '}'"))?;
        let name = &tail[1..close];
        if name.is_empty() || name.contains('{') {
            return Err(bad("empty or nested variable name"));
        }
        let value = vars
            .iter()
            .rev()
            .find(|&&(k, _)| k == name)
            .map(|&(_, v)| v)
            .ok_or_else(|| {
                Error::Format(format!(
                    "template {}: unknown variable {}",
                    escape_name(t),
                    escape_name(name)
                ))
            })?;
        out.push_str(value);
        rest = &tail[close + 1..];
    }
    out.push_str(rest);

    let max = Limits::DEFAULT.max_tmpl_bytes;
    let charset_ok = out
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'));
    if out.is_empty() || out.len() > max || !charset_ok {
        return Err(Error::Format(format!(
            "expanded template {} must be 1..={max} bytes of [A-Za-z0-9_.-]",
            escape_name(&out)
        )));
    }
    Ok(out)
}
