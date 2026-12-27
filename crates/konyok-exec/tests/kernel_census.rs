// SPDX-License-Identifier: Apache-2.0

//! M4-C7: the kernel census (konyok-m4 §4.1 C7, gate "hand kernel ≥ 3 % or gone"). Per (pattern,
//! accepted formats, back end) of the Cube / CUDA rules in `konyok_ir::KernelRegistry`: at most one
//! `Exact` and one `Fast` rule. A group over that is an error unless `tools/gates/census-allow.toml`
//! lists exactly its rule ids (the incumbents that wait for their keep-or-kill verdict, §4.3;
//! X13 deletes a killed one and its line). `KONYOK_CENSUS_PRINT=1` prints the census.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    use konyok_ir::kernel::{Backend, Numerics};
    use std::collections::BTreeMap;

    fn allowed() -> Vec<String> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/gates/census-allow.toml");
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        text.lines()
            .map(str::trim)
            .filter(|l| l.starts_with('"'))
            .map(|l| l.trim_end_matches(',').trim_matches('"').to_string())
            .collect()
    }

    #[test]
    fn at_most_one_exact_and_one_fast_rule_per_pattern() {
        konyok_core::link_plugins!(konyok_exec);
        let mut groups: BTreeMap<(String, String, String, String), Vec<&'static str>> = BTreeMap::new();
        for k in konyok_ir::KernelRegistry::all() {
            let d = k.decl();
            if !matches!(d.backend, Backend::Cube | Backend::Cuda) {
                continue;
            }
            let num = match d.numerics {
                Numerics::Exact => "exact",
                Numerics::Fast => "fast",
            };
            groups
                .entry((format!("{:?}", d.pat), d.formats.join(","), format!("{:?}", d.backend), num.to_string()))
                .or_default()
                .push(k.id());
        }
        let allow = allowed();
        let print = std::env::var_os("KONYOK_CENSUS_PRINT").is_some();
        let mut bad = Vec::new();
        for ((_, f, b, n), mut ids) in groups {
            ids.sort_unstable();
            let key = ids.join(" ");
            if print {
                println!("{b} {n} [{f}] {key}");
            }
            if ids.len() > 1 && !allow.contains(&key) {
                bad.push(format!("{b} {n} [{f}]: {key}"));
            }
        }
        assert!(bad.is_empty(), "census: more than one rule per (pattern, formats, back end, numerics), not in census-allow.toml:\n{}", bad.join("\n"));
    }
}
