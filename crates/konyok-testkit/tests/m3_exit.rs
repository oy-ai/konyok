// SPDX-License-Identifier: Apache-2.0

//! X3-2..4 ( §3.10, runbooks §3.12): the M3 deletions as repository checks, one
//! test per row, red until the row lands. Run only after G3-2..6 pass (X3 is serial, REVIEW).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn rs_under(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() && !p.ends_with("target") {
            rs_under(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs" || x == "toml")
            && !p.ends_with("tests/m3_exit.rs")
        {
            out.push(p);
        }
    }
}

/// `file:line` of every word of `words` (whole identifier) in `.rs` / `.toml` under `dirs`
/// (comment lines included: a deleted item is not documented either).
fn uses(dirs: &[&str], words: &[&str]) -> Vec<String> {
    let mut files = Vec::new();
    for d in dirs {
        rs_under(&root().join(d), &mut files);
    }
    let word = |l: &str, w: &str| {
        l.match_indices(w).any(|(i, _)| {
            let ok = |c: Option<char>| !c.is_some_and(|c| c.is_alphanumeric() || c == '_');
            ok(l[..i].chars().next_back()) && ok(l[i + w.len()..].chars().next())
        })
    };
    let mut hits = Vec::new();
    for f in files {
        let s = std::fs::read_to_string(&f).unwrap_or_default();
        for (i, l) in s.lines().enumerate() {
            if words.iter().any(|w| word(l, w)) {
                hits.push(format!(
                    "{}:{}",
                    f.strip_prefix(root()).unwrap_or(&f).display(),
                    i + 1
                ));
            }
        }
    }
    hits
}

/// X3-2: the three old engines are deleted with their `konyok-plugins` entries and the workspace /
/// dev-dependency lines.
#[test]
fn x3_2_old_engines_gone() {
    for p in [
        "konyok-model-deepseek41",
        "konyok-model-qwen4exp",
        "konyok-model-hy4",
    ] {
        assert!(
            !root().join("plugins").join(p).exists(),
            "plugins/{p} still there"
        );
    }
    let names = [
        "konyok-model-deepseek41",
        "konyok-model-qwen4exp",
        "konyok-model-hy4",
    ];
    let mut h: Vec<String> = uses(&["crates", "plugins"], &names)
        .into_iter()
        .filter(|h| h.contains("Cargo.toml:"))
        .collect();
    let ws = std::fs::read_to_string(root().join("Cargo.toml")).unwrap();
    h.extend(
        ws.lines()
            .filter(|l| names.iter().any(|n| l.contains(n)))
            .map(str::to_string),
    );
    assert!(h.is_empty(), "still named:\n{}", h.join("\n"));
}

/// X3-3: the direct-model API and the native loaders are deleted.
#[test]
fn x3_3_direct_api_gone() {
    let h = uses(
        &["crates"],
        &[
            "DirectLm",
            "DirectJob",
            "DirectSink",
            "DirectStep",
            "DirectStats",
            "DirectMedia",
            "NativeLoader",
            "NativeLoaderRegistry",
            "native_loader_for",
        ],
    );
    assert!(h.is_empty(), "still used:\n{}", h.join("\n"));
}

/// X3-4: the gate matrix drives the M3 rows with `konyok` (no old driver binaries) and has the
/// `spec.sh` / `vision.sh` inputs. A row may keep an old driver's name as its own `[row.<name>]`
/// table header (`hy4-metal`); any other line naming an old driver fails.
#[test]
fn x3_4_models_toml_drivers() {
    let m = std::fs::read_to_string(root().join("tools/gates/models.toml")).unwrap();
    for old in [
        "ds41-ref",
        "q4x",
        "hy4-metal",
        "ds41-m3",
        "q4x-m3",
        "hy4-m3",
    ] {
        let header = format!("[row.{old}]");
        let h: Vec<&str> = m
            .lines()
            .filter(|l| l.trim() != header && l.contains(old))
            .collect();
        assert!(
            h.is_empty(),
            "models.toml still names {old}:\n{}",
            h.join("\n")
        );
    }
    for row in ["deepseek-metal", "qwen4-metal", "hy4-metal"] {
        let body: String = m
            .split(&format!("[row.{row}]"))
            .nth(1)
            .unwrap_or_else(|| panic!("row {row}"))
            .split("\n[")
            .next()
            .unwrap()
            .to_string();
        assert!(
            body.contains("dump = \"{engine} dump"),
            "{row}: dump is not konyok's"
        );
        assert!(body.contains("spec = "), "{row}: no spec command (spec.sh)");
    }
}
