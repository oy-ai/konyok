// SPDX-License-Identifier: Apache-2.0

//! Hugging Face Hub: revision -> commit, the file listing with LFS oids, download URLs, and the
//! read-only view of an existing HF hub cache (`~/.cache/huggingface/hub`).
//!
//! API (as `huggingface_hub` uses it):
//! * `GET {endpoint}/api/models/{repo}/revision/{rev}` -> `{"sha": "<commit>", ...}`
//! * `GET {endpoint}/api/models/{repo}/tree/{commit}?recursive=true` -> `[{"type": "file", "path",
//!   "size", "oid" (git blob sha1), "lfs": {"oid" (sha256), "size"}}]`, paginated by `Link: rel="next"`
//! * `GET {endpoint}/{repo}/resolve/{commit}/{path}` -> 302 to the CDN (Range is honoured there)

use crate::error::{PullError, Result};
use crate::http::{Client, enc_path, enc_segment, next_link};
use crate::select::RepoFile;
use std::path::{Path, PathBuf};

/// A revision resolved to a commit plus its files.
#[derive(Debug, Clone)]
pub(crate) struct Listing {
    pub commit: String,
    pub files: Vec<RepoFile>,
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.chars().all(|c| c.is_ascii_hexdigit())
}

fn is_commit(s: &str) -> bool {
    is_hex(s, 40)
}

/// The files of `repo` at `rev`. Their digests name files in the cache (blob paths, partial files,
/// HF cache blobs) and are the only integrity check, so they must be exactly hex and every file
/// must have one.
pub(crate) fn resolve(client: &Client, endpoint: &str, repo: &str, rev: &str) -> Result<Listing> {
    let ep = endpoint.trim_end_matches('/');
    let url = format!("{ep}/api/models/{repo}/revision/{}", enc_segment(rev));
    let (v, _) = client.get_json(&url, &[]).map_err(|e| match e {
        PullError::Http { status: 404, .. } => PullError::NotFound(format!(
            "hf:{repo}@{rev}: no such repo or revision (or a private repo without a token)"
        )),
        other => other,
    })?;
    let commit = v
        .get("sha")
        .and_then(|s| s.as_str())
        .filter(|s| is_commit(s))
        .ok_or_else(|| PullError::Protocol(format!("{url}: no commit sha")))?
        .to_string();
    let mut next = Some(format!(
        "{ep}/api/models/{repo}/tree/{commit}?recursive=true"
    ));
    let mut files = Vec::new();
    let mut pages = 0;
    while let Some(u) = next.take() {
        pages += 1;
        if pages > 10_000 {
            return Err(PullError::Protocol(format!("{url}: listing does not end")));
        }
        let (v, headers) = client.get_json(&u, &[])?;
        let arr = v
            .as_array()
            .ok_or_else(|| PullError::Protocol(format!("{u}: tree is not a list")))?;
        for e in arr {
            if e.get("type").and_then(|t| t.as_str()) != Some("file") {
                continue;
            }
            let Some(path) = e.get("path").and_then(|p| p.as_str()) else {
                continue;
            };
            if !crate::refs::rel_path_ok(path) {
                return Err(PullError::Protocol(format!("{u}: unsafe path {path:?}")));
            }
            let lfs = e.get("lfs");
            let size = lfs
                .and_then(|l| l.get("size"))
                .or_else(|| e.get("size"))
                .and_then(|s| s.as_u64())
                .unwrap_or(0);
            let sha256 = match lfs {
                Some(l) => Some(
                    l.get("oid")
                        .or_else(|| l.get("sha256"))
                        .and_then(|s| s.as_str())
                        .filter(|s| is_hex(s, 64))
                        .map(str::to_ascii_lowercase)
                        .ok_or_else(|| {
                            PullError::Protocol(format!("{u}: {path:?}: bad or missing LFS oid"))
                        })?,
                ),
                None => None,
            };
            let git_oid = if sha256.is_none() {
                Some(
                    e.get("oid")
                        .and_then(|s| s.as_str())
                        .filter(|s| is_hex(s, 40))
                        .map(str::to_ascii_lowercase)
                        .ok_or_else(|| {
                            PullError::Protocol(format!("{u}: {path:?}: bad or missing git oid"))
                        })?,
                )
            } else {
                None
            };
            files.push(RepoFile {
                path: path.to_string(),
                size,
                sha256,
                git_oid,
            });
        }
        next = next_link(&headers);
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(Listing { commit, files })
}

pub(crate) fn file_url(endpoint: &str, repo: &str, commit: &str, path: &str) -> String {
    format!(
        "{}/{repo}/resolve/{commit}/{}",
        endpoint.trim_end_matches('/'),
        enc_path(path)
    )
}

/// `<hf cache>/models--<org>--<name>`.
pub(crate) fn cache_repo_dir(hf_cache: &Path, repo: &str) -> PathBuf {
    hf_cache.join(format!("models--{}", repo.replace('/', "--")))
}

/// The blob of `f` in an HF cache, if there with the right size (LFS files are named by sha256,
/// others by their git blob id).
pub(crate) fn cache_blob(hf_cache: &Path, repo: &str, f: &RepoFile) -> Option<PathBuf> {
    let name = f.sha256.as_ref().or(f.git_oid.as_ref())?;
    if !(is_hex(name, 64) || is_hex(name, 40)) {
        return None;
    }
    let p = cache_repo_dir(hf_cache, repo).join("blobs").join(name);
    std::fs::metadata(&p)
        .ok()
        .filter(|m| m.is_file() && m.len() == f.size)
        .map(|_| p)
}

/// Offline: the commit and file list of `repo@rev` from an HF cache snapshot.
pub(crate) fn cache_listing(hf_cache: &Path, repo: &str, rev: &str) -> Option<Listing> {
    let dir = cache_repo_dir(hf_cache, repo);
    let commit = if is_commit(rev) {
        rev.to_string()
    } else {
        if !crate::refs::rel_path_ok(rev) {
            return None;
        }
        std::fs::read_to_string(dir.join("refs").join(rev))
            .ok()?
            .trim()
            .to_string()
    };
    if !is_commit(&commit) {
        return None;
    }
    let snap = dir.join("snapshots").join(&commit);
    let mut files = Vec::new();
    walk(&snap, "", &mut files);
    if files.is_empty() {
        return None;
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Some(Listing { commit, files })
}

/// The files below `dir` with their digests: the blob a snapshot link points to is named by its
/// sha256 (LFS) or its git oid. A dangling link is skipped (its blob is not there).
fn walk(dir: &Path, prefix: &str, out: &mut Vec<RepoFile>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        let rel = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        let p = ent.path();
        let Ok(md) = std::fs::metadata(&p) else {
            continue;
        };
        if md.is_dir() {
            walk(&p, &rel, out);
        } else {
            let target = std::fs::read_link(&p).ok().and_then(|t| {
                t.file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
            });
            let (sha256, git_oid) = match target {
                Some(t) if t.len() == 64 => (Some(t), None),
                Some(t) if t.len() == 40 => (None, Some(t)),
                _ => (None, None),
            };
            out.push(RepoFile {
                path: rel,
                size: md.len(),
                sha256,
                git_oid,
            });
        }
    }
}
