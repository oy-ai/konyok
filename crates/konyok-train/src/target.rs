// SPDX-License-Identifier: Apache-2.0

//! Target patterns: which linear sites an adapter attaches to.
//!
//! A pattern is a site name with `*` wildcards (any run of characters, dots included):
//! `layers.*.wq`, `*ffn_*`, `output`, `*`. A pattern starting with `!` excludes what it matches.
//! A site is selected when it matches at least one including pattern and no excluding one.

use crate::LinearSite;
use konyok_core::{Error, Result};

/// `*`-glob match of `name` against `pattern` (no other metacharacters). On a mismatch it
/// backtracks to the last `*` and the name position that star was tried at.
pub fn glob_match(pattern: &str, name: &str) -> bool {
    let p = pattern.as_bytes();
    let n = name.as_bytes();
    let (mut pi, mut ni) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    while ni < n.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = Some((pi, ni));
            pi += 1;
        } else if pi < p.len() && p[pi] == n[ni] {
            pi += 1;
            ni += 1;
        } else if let Some((sp, sn)) = star {
            pi = sp + 1;
            ni = sn + 1;
            star = Some((sp, sn + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == b'*')
}

/// Whether `site` is selected by `patterns`.
pub fn selected(patterns: &[String], site: &str) -> bool {
    let mut inc = false;
    for p in patterns {
        if let Some(ex) = p.strip_prefix('!') {
            if glob_match(ex, site) {
                return false;
            }
        } else if glob_match(p, site) {
            inc = true;
        }
    }
    inc
}

/// The sites of `all` selected by `patterns`, in their original order. Errors when the patterns
/// are empty or select nothing (a typo should not train an empty adapter).
pub fn select_sites(all: &[LinearSite], patterns: &[String]) -> Result<Vec<LinearSite>> {
    if patterns.iter().all(|p| p.starts_with('!')) {
        return Err(Error::InvalidInput(format!(
            "targets {patterns:?} include no site (need at least one pattern without '!')"
        )));
    }
    if let Some(bad) = patterns
        .iter()
        .find(|p| p.trim_start_matches('!').is_empty())
    {
        return Err(Error::InvalidInput(format!("empty target pattern {bad:?}")));
    }
    let out: Vec<LinearSite> = all
        .iter()
        .filter(|s| selected(patterns, &s.site))
        .cloned()
        .collect();
    if out.is_empty() {
        let names: Vec<&str> = all.iter().map(|s| s.site.as_str()).collect();
        return Err(Error::InvalidInput(format!(
            "targets {patterns:?} match none of the model's {} sites ({names:?})",
            all.len()
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs() {
        assert!(glob_match("*", ""));
        assert!(glob_match("*", "layers.3.wq"));
        assert!(glob_match("layers.*.wq", "layers.3.wq"));
        assert!(glob_match("layers.*.wq", "layers.13.wq"));
        assert!(!glob_match("layers.*.wq", "layers.3.wqkv"));
        assert!(glob_match("*ffn_*", "layers.0.ffn_down"));
        assert!(glob_match("a*b*c", "aXbYbZc"));
        assert!(!glob_match("a*b*c", "aXbYbZ"));
        assert!(glob_match("output", "output"));
        assert!(!glob_match("output", "outputs"));
        assert!(glob_match("**x", "x"));
    }

    #[test]
    fn include_exclude() {
        let p = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let sites: Vec<LinearSite> = ["layers.0.wq", "layers.0.ffn_up", "layers.1.wq", "output"]
            .iter()
            .map(|s| LinearSite {
                site: s.to_string(),
                in_features: 4,
                out_features: 4,
            })
            .collect();
        let names = |v: Vec<LinearSite>| v.into_iter().map(|s| s.site).collect::<Vec<_>>();
        assert_eq!(
            names(select_sites(&sites, &p(&["*", "!output"])).unwrap()),
            ["layers.0.wq", "layers.0.ffn_up", "layers.1.wq"]
        );
        assert_eq!(
            names(select_sites(&sites, &p(&["layers.*.wq"])).unwrap()),
            ["layers.0.wq", "layers.1.wq"]
        );
        assert!(select_sites(&sites, &p(&["nothing"])).is_err());
        assert!(select_sites(&sites, &p(&["!output"])).is_err());
        assert!(select_sites(&sites, &p(&[])).is_err());
        assert!(select_sites(&sites, &p(&["!"])).is_err());
    }
}
