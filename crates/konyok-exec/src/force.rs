// SPDX-License-Identifier: Apache-2.0

//! The engine config's kernel choices (`fusion.disable`, `kernels.force`) under the per-load ones
//! (`LoadOptions::kernel_force`): the per-load map stays, the config is a layer under it.

use konyok_core::{Error, Result};
use std::collections::BTreeMap;

const DISABLE: &str = "fusion.disable";
const LOCK: &str = "kernels.lock";

/// The `kernel_force` map a model loads with: `per_load` over the engine config.
///
/// `kernels.force` entries are `site=kernel`; a per-load entry wins per site. `fusion.disable` is
/// the union, the per-load list first. A config entry of it that is not one of `kernel_ids` names
/// a fusion part that other crates read (`q8_multi`) and is skipped; an unknown per-load id stays
/// the load's error.
pub(crate) fn merged(
    per_load: &BTreeMap<String, String>,
    kernel_ids: &[&str],
) -> Result<BTreeMap<String, String>> {
    layered(
        per_load,
        kernel_ids,
        &konyok_config::section::<konyok_config::fixed::Kernels>().force,
        &konyok_config::section::<konyok_config::fixed::Fusion>().disable,
    )
}

fn layered(
    per_load: &BTreeMap<String, String>,
    kernel_ids: &[&str],
    force: &[String],
    disable: &[String],
) -> Result<BTreeMap<String, String>> {
    let mut out = per_load.clone();
    for entry in force {
        let (site, kernel) = entry
            .split_once('=')
            .map(|(site, kernel)| (site.trim(), kernel.trim()))
            .filter(|(site, kernel)| {
                !site.is_empty() && !kernel.is_empty() && ![DISABLE, LOCK].contains(site)
            })
            .ok_or_else(|| {
                Error::InvalidInput(format!("kernels.force: {entry:?}: want site=kernel"))
            })?;
        out.entry(site.to_string())
            .or_insert_with(|| kernel.to_string());
    }
    let listed = out.remove(DISABLE).unwrap_or_default();
    let mut off: Vec<&str> = listed.split(',').filter(|id| !id.is_empty()).collect();
    for id in disable.iter().map(String::as_str) {
        if kernel_ids.contains(&id) && !off.contains(&id) {
            off.push(id);
        }
    }
    if !off.is_empty() {
        out.insert(DISABLE.to_string(), off.join(","));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(site, kernel)| (site.to_string(), kernel.to_string()))
            .collect()
    }

    fn list(entries: &[&str]) -> Vec<String> {
        entries.iter().map(|entry| entry.to_string()).collect()
    }

    #[test]
    fn no_engine_choice_keeps_the_per_load_map() {
        let load = map(&[(DISABLE, "b,a"), ("gdn", "x"), (LOCK, "auto")]);
        assert_eq!(layered(&load, &["a", "b"], &[], &[]).unwrap(), load);
        assert!(
            layered(&map(&[]), &["a"], &[], &list(&["part"]))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn engine_choice_fills_what_the_load_leaves_open() {
        let load = map(&[(DISABLE, "b"), ("gdn", "x")]);
        let got = layered(
            &load,
            &["a", "b"],
            &list(&["gdn=y", " attention = z "]),
            &list(&["part", "b", "a"]),
        );
        let want = map(&[(DISABLE, "b,a"), ("gdn", "x"), ("attention", "z")]);
        assert_eq!(got.unwrap(), want);
    }

    #[test]
    fn a_bad_force_entry_is_refused() {
        for bad in ["gdn", "=x", "gdn=", "fusion.disable=a", "kernels.lock=auto"] {
            let error = layered(&map(&[]), &[], &list(&[bad]), &[]).unwrap_err();
            assert!(error.to_string().contains(bad), "{error}");
        }
    }
}
