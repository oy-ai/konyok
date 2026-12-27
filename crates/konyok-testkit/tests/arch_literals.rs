// SPDX-License-Identifier: Apache-2.0

//! Z3-1 ( §3.10, gate G3-7 "arch-id literals under crates/ = 0"): no quoted
//! architecture id in a crate's `src/` (the ids of `tools/gates/loc.sh` `ARCH_IDS`). Code that
//! needs a model reaches it through `MdfRegistry` (ids are data in `models/*.mdf.yaml`), tiny
//! dims through the MDF's tiny section. One test per crate, so each Z3-1 part has its own accept.
//! One test per crate for production code, and [`unit_tests`] for the unit tests of all crates: only
//! end-to-end tests (`tests/`) may name a model. Exempt are the paths in [`EXEMPT`].

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

const IDS: [&str; 11] = [
    "toyllama",
    "qwen3",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "deepseek41",
    "hy4",
    "hy_v4",
    "gemma4",
    "dory",
    "laya",
];

fn rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// The tiny models that the end-to-end tests run, and the test kit that writes them.
const EXEMPT: [&str; 3] = [
    "konyok-testkit/src/",
    "konyok-mdf/src/tiny.rs",
    "konyok/src/cmd/tiny.rs",
];

/// The lines of `text` that belong to a `#[cfg(test)]` item: up to the closing brace at its own
/// indentation, or the one line of an item without a body.
fn unit_test_lines(text: &str) -> Vec<bool> {
    let lines: Vec<&str> = text.lines().collect();
    let mut unit = vec![false; lines.len()];
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if line.trim() != "#[cfg(test)]" {
            i += 1;
            continue;
        }
        let indent = &line[..line.len() - line.trim_start().len()];
        let mut end = i + 1;
        while end < lines.len() && lines[end].trim_start().starts_with("#[") {
            end += 1;
        }
        let one_line = lines
            .get(end)
            .is_none_or(|l| l.trim_end().ends_with([';', '}']));
        if !one_line {
            let close = format!("{indent}}}");
            while end < lines.len() && !lines[end].starts_with(&close) {
                end += 1;
            }
        }
        let end = end.min(lines.len() - 1);
        unit[i..=end].fill(true);
        i = end + 1;
    }
    unit
}

/// `file:line: "id"` for every quoted arch id under `crates/<package>/src`, in its unit tests or
/// outside them. A file with `test` in its name is a unit test as a whole.
fn literals(package: &str, unit_tests: bool) -> Vec<String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    rs_files(&root.join(package).join("src"), &mut files);
    files.sort();
    let mut hits = Vec::new();
    for f in files {
        let rel = f.strip_prefix(&root).unwrap_or(&f).display().to_string();
        if EXEMPT.iter().any(|e| rel.starts_with(e)) {
            continue;
        }
        let whole = f
            .file_name()
            .is_some_and(|n| n.to_string_lossy().contains("test"));
        let text = std::fs::read_to_string(&f).unwrap_or_default();
        let unit = unit_test_lines(&text);
        for (i, line) in text.lines().enumerate() {
            if (whole || unit[i]) != unit_tests {
                continue;
            }
            for id in IDS {
                if line.contains(&format!("\"{id}\"")) {
                    hits.push(format!("{rel}:{}: \"{id}\"", i + 1));
                }
            }
        }
    }
    hits
}

fn none(package: &str) {
    let h = literals(package, false);
    assert!(
        h.is_empty(),
        "{package}: {} arch-id literals:\n{}",
        h.len(),
        h.join("\n")
    );
}

#[test]
fn unit_tests() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut h: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .flatten()
        .flat_map(|e| literals(&e.file_name().to_string_lossy(), true))
        .collect();
    h.sort();
    assert!(
        h.is_empty(),
        "{} arch-id literals in unit tests:\n{}",
        h.len(),
        h.join("\n")
    );
}

#[test]
fn unit_test_lines_are_told_apart() {
    let text = "a\n#[cfg(test)]\nmod t {\n    b {\n    }\n}\nc\n#[cfg(test)]\nmod x;\nd\n    #[cfg(test)]\n    #[inline]\n    fn f() {\n        e\n    }\n    g";
    let got: String = unit_test_lines(text)
        .iter()
        .map(|u| if *u { 'u' } else { '.' })
        .collect();
    assert_eq!(got, ".uuuuu.uu.uuuuu.");
}

#[test]
fn konyok_exec() {
    none("konyok-exec");
}

#[test]
fn konyok_mdf() {
    none("konyok-mdf");
}

#[test]
fn konyok() {
    none("konyok");
}

#[test]
fn konyok_runtime() {
    none("konyok-runtime");
}

#[test]
fn konyok_testkit() {
    none("konyok-testkit");
}

#[test]
fn konyok_tokenizer() {
    none("konyok-tokenizer");
}

#[test]
fn small_crates() {
    for k in [
        "konyok-attn",
        "konyok-core",
        "konyok-server",
        "konyok-models",
        "konyok-plan",
    ] {
        none(k);
    }
}
