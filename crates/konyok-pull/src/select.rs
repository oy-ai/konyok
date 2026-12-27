// SPDX-License-Identifier: Apache-2.0

//! Which files of a repo a ref means: a GGUF by quant name (all its shards), an exact file, or the
//! safetensors set (weights + index + config + tokenizer + chat template side files).
//!
//! Works on a plain file listing, so the same rules apply to the Hub's tree API and to a local
//! (read-only) HF cache snapshot.

use crate::error::{PullError, Result};
use std::collections::BTreeMap;

/// One file of a repo listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFile {
    /// Repo-relative, `/`-separated.
    pub path: String,
    pub size: u64,
    /// The LFS oid (sha256 of the content), when the file is in LFS.
    pub sha256: Option<String>,
    /// The git blob id (sha1 of `blob <len>\0<content>`) of a non-LFS file.
    pub git_oid: Option<String>,
}

/// What the selected files form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    Gguf,
    Safetensors,
    Other,
}

/// The result of [`select`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub files: Vec<RepoFile>,
    pub format: Format,
    /// The path the engine opens, repo-relative: the GGUF (first shard), or `""` for the snapshot
    /// directory of a safetensors set.
    pub primary: String,
}

/// `name-00001-of-00003.gguf` -> (`name`, 1, 3).
pub fn shard_of(path: &str) -> Option<(&str, u32, u32)> {
    let stem = path.strip_suffix(".gguf")?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() >= 3 && s.chars().all(|c| c.is_ascii_digit());
    if !digits(total) || !digits(index) {
        return None;
    }
    let (i, n) = (index.parse().ok()?, total.parse().ok()?);
    (i >= 1 && i <= n).then_some((prefix, i, n))
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn is_mmproj(path: &str) -> bool {
    file_name(path).to_ascii_lowercase().contains("mmproj")
}

/// Does `path` carry the quant name `q` as a token? (`Q4_K` matches `x-Q4_K.gguf` but not
/// `x-Q4_K_M.gguf`; `Q4_K_M` does not match `x-IQ4_K_M.gguf`.)
pub fn has_quant(path: &str, q: &str) -> bool {
    let p = path.to_ascii_lowercase();
    let q = q.to_ascii_lowercase();
    if q.is_empty() {
        return false;
    }
    let pb = p.as_bytes();
    let mut from = 0;
    while let Some(off) = p[from..].find(&q) {
        let at = from + off;
        let end = at + q.len();
        let before_ok = at == 0 || matches!(pb[at - 1], b'-' | b'_' | b'.' | b'/' | b' ');
        let after_ok = end == pb.len() || matches!(pb[end], b'-' | b'.' | b'/' | b' ');
        if before_ok && after_ok {
            return true;
        }
        from = at + 1;
    }
    false
}

/// GGUF units: one file, or every shard of a split model (sorted by index). Incomplete shard sets
/// are kept (the caller reports missing shards when it matters).
fn gguf_units(files: &[RepoFile]) -> Vec<Vec<RepoFile>> {
    let mut groups: BTreeMap<String, Vec<(u32, RepoFile)>> = BTreeMap::new();
    let mut units = Vec::new();
    for f in files.iter().filter(|f| f.path.ends_with(".gguf")) {
        match shard_of(&f.path) {
            Some((prefix, i, n)) => groups
                .entry(format!("{prefix}\0{n}"))
                .or_default()
                .push((i, f.clone())),
            None => units.push(vec![f.clone()]),
        }
    }
    for (_, mut g) in groups {
        g.sort_by_key(|(i, _)| *i);
        units.push(g.into_iter().map(|(_, f)| f).collect());
    }
    units.sort_by(|a, b| a[0].path.cmp(&b[0].path));
    units
}

fn check_complete(unit: &[RepoFile]) -> Result<()> {
    if let Some((_, _, n)) = shard_of(&unit[0].path)
        && unit.len() != n as usize
    {
        return Err(PullError::NotFound(format!(
            "{}: {} of {n} shards present",
            unit[0].path,
            unit.len()
        )));
    }
    Ok(())
}

fn gguf_selection(unit: Vec<RepoFile>) -> Result<Selection> {
    check_complete(&unit)?;
    let primary = unit[0].path.clone();
    Ok(Selection {
        files: unit,
        format: Format::Gguf,
        primary,
    })
}

const SIDE_EXT: &[&str] = &[".json", ".jinja", ".txt", ".model", ".tiktoken"];
const SIDE_MAX: u64 = 256 << 20;

/// The files `repo` (for messages) means under `sel`.
///
/// `sel` is an exact file path, else a quant name (or a directory named after it). Without it: the
/// safetensors set if there is one, else the only GGUF.
pub fn select(repo: &str, files: &[RepoFile], sel: Option<&str>) -> Result<Selection> {
    let units = gguf_units(files);
    let list = |units: &[&Vec<RepoFile>]| {
        units
            .iter()
            .map(|u| {
                if u.len() > 1 {
                    format!("{} (+{} shards)", u[0].path, u.len() - 1)
                } else {
                    u[0].path.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    if let Some(sel) = sel {
        if let Some(f) = files.iter().find(|f| f.path == sel) {
            if let Some(u) = units.iter().find(|u| u.iter().any(|x| x.path == sel)) {
                return gguf_selection(u.clone());
            }
            let format = if sel.ends_with(".safetensors") {
                Format::Safetensors
            } else {
                Format::Other
            };
            return Ok(Selection {
                files: vec![f.clone()],
                format,
                primary: f.path.clone(),
            });
        }
        let want_mmproj = sel.to_ascii_lowercase().contains("mmproj");
        let hits: Vec<&Vec<RepoFile>> = units
            .iter()
            .filter(|u| has_quant(&u[0].path, sel) && is_mmproj(&u[0].path) == want_mmproj)
            .collect();
        return match hits.as_slice() {
            [] => {
                let all: Vec<&Vec<RepoFile>> =
                    units.iter().filter(|u| !is_mmproj(&u[0].path)).collect();
                Err(PullError::NotFound(if all.is_empty() {
                    format!("{repo}: no file or GGUF quant {sel:?} (the repo has no GGUF files)")
                } else {
                    format!(
                        "{repo}: no file or GGUF quant {sel:?}; GGUF files: {}",
                        list(&all)
                    )
                }))
            }
            [one] => gguf_selection((*one).clone()),
            many => Err(PullError::Ambiguous(format!(
                "{repo}: {sel:?} matches {}; name the file instead",
                list(many)
            ))),
        };
    }
    let top_weights: Vec<&RepoFile> = files
        .iter()
        .filter(|f| !f.path.contains('/') && f.path.ends_with(".safetensors"))
        .collect();
    let non_consolidated: Vec<&RepoFile> = top_weights
        .iter()
        .copied()
        .filter(|f| !f.path.starts_with("consolidated"))
        .collect();
    let weights = if non_consolidated.is_empty() {
        top_weights
    } else {
        non_consolidated
    };
    if !weights.is_empty() {
        let mut out: Vec<RepoFile> = weights.into_iter().cloned().collect();
        for f in files {
            let name = file_name(&f.path).to_ascii_lowercase();
            if SIDE_EXT.iter().any(|e| name.ends_with(e))
                && f.size <= SIDE_MAX
                && !out.iter().any(|o| o.path == f.path)
            {
                out.push(f.clone());
            }
        }
        out.sort_by(|a, b| a.path.cmp(&b.path));
        return Ok(Selection {
            files: out,
            format: Format::Safetensors,
            primary: String::new(),
        });
    }
    let models: Vec<&Vec<RepoFile>> = units.iter().filter(|u| !is_mmproj(&u[0].path)).collect();
    match models.as_slice() {
        [] => Err(PullError::NotFound(format!(
            "{repo}: no safetensors or GGUF weights"
        ))),
        [one] => gguf_selection((*one).clone()),
        many => Err(PullError::Ambiguous(format!(
            "{repo} has several GGUF files; pick one with hf:{repo}:<quant-or-file>: {}",
            list(many)
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(p: &str) -> RepoFile {
        RepoFile {
            path: p.into(),
            size: 10,
            sha256: None,
            git_oid: None,
        }
    }

    #[test]
    fn quant_tokens() {
        assert!(has_quant("Qwen3-8B-Q4_K_M.gguf", "q4_k_m"));
        assert!(!has_quant("Qwen3-8B-Q4_K_M.gguf", "Q4_K"));
        assert!(!has_quant("Qwen3-8B-IQ4_K_M.gguf", "Q4_K_M"));
        assert!(has_quant("Q4_K_M/model-00001-of-00002.gguf", "Q4_K_M"));
        assert!(has_quant("model_Q8_0.gguf", "Q8_0"));
        assert_eq!(
            shard_of("a/b-Q4-00002-of-00003.gguf"),
            Some(("a/b-Q4", 2, 3))
        );
        assert_eq!(shard_of("b-Q4.gguf"), None);
    }

    /// Naming the second shard still pulls the set, opened at shard 1; the projector is never
    /// picked by quant, only by name; a missing shard and one quant in two files are errors.
    #[test]
    fn picks_quants_shards_and_sets() {
        let files = vec![
            f("README.md"),
            f("m-Q4_K_M.gguf"),
            f("m-Q4_K_S.gguf"),
            f("m-Q8_0-00002-of-00002.gguf"),
            f("m-Q8_0-00001-of-00002.gguf"),
            f("mmproj-m-F16.gguf"),
        ];
        let s = select("o/r", &files, Some("Q4_K_M")).unwrap();
        assert_eq!(s.primary, "m-Q4_K_M.gguf");
        let s = select("o/r", &files, Some("q8_0")).unwrap();
        assert_eq!(
            s.files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(),
            ["m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf"]
        );
        let s = select("o/r", &files, Some("m-Q8_0-00002-of-00002.gguf")).unwrap();
        assert_eq!(s.primary, "m-Q8_0-00001-of-00002.gguf");
        assert_eq!(s.files.len(), 2);
        assert!(matches!(
            select("o/r", &files, Some("Q4_K")),
            Err(PullError::NotFound(_))
        ));
        assert!(matches!(
            select("o/r", &files, None),
            Err(PullError::Ambiguous(_))
        ));
        assert!(matches!(
            select("o/r", &files, Some("F16")),
            Err(PullError::NotFound(_))
        ));
        let s = select("o/r", &files, Some("mmproj-m-F16.gguf")).unwrap();
        assert_eq!(s.primary, "mmproj-m-F16.gguf");
        let broken = vec![f("x-00001-of-00003.gguf"), f("x-00003-of-00003.gguf")];
        assert!(matches!(
            select("o/r", &broken, None),
            Err(PullError::NotFound(_))
        ));
        let dup = vec![f("a-Q4_0.gguf"), f("b-Q4_0.gguf")];
        assert!(matches!(
            select("o/r", &dup, Some("Q4_0")),
            Err(PullError::Ambiguous(_))
        ));
    }

    /// A lone GGUF repo needs no selector.
    #[test]
    fn safetensors_set() {
        let files = vec![
            f(".gitattributes"),
            f("README.md"),
            f("config.json"),
            f("consolidated.safetensors"),
            f("generation_config.json"),
            f("model-00001-of-00002.safetensors"),
            f("model-00002-of-00002.safetensors"),
            f("model.safetensors.index.json"),
            f("tokenizer.json"),
            f("tokenizer_config.json"),
            f("chat_template.jinja"),
            f("original/model.pth"),
            f("x.gguf"),
        ];
        let s = select("o/r", &files, None).unwrap();
        assert_eq!(s.format, Format::Safetensors);
        assert_eq!(s.primary, "");
        let names: Vec<&str> = s.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            names,
            [
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ]
        );
        let s = select("o/r", &[f("README.md"), f("m-Q4_0.gguf")], None).unwrap();
        assert_eq!(s.primary, "m-Q4_0.gguf");
    }
}
