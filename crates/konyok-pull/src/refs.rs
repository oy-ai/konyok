// SPDX-License-Identifier: Apache-2.0

//! Model refs: what `pull`, `which`, `rm` and the server's `model` field accept.
//!
//! | form | meaning |
//! |---|---|
//! | `hf:<org>/<repo>` | the repo's safetensors set (weights + index + config + tokenizer files), or its only GGUF |
//! | `hf:<org>/<repo>:<quant>` | the GGUF whose file name carries that quant (`Q4_K_M`, `IQ2_XXS`, `BF16`), all shards |
//! | `hf:<org>/<repo>:<path>` | exactly that file (plus its sibling shards when it is `-00001-of-0000N.gguf`) |
//! | `...@<rev>` | a branch, tag or commit (default `main`) |
//! | `https://host/path/file.gguf[#sha256=<hex>]` | one file; the fragment pins its digest |
//! | `ollama:<name>[:<tag>]`, `ollama:<user>/<name>[:<tag>]` | the GGUF model layer of an Ollama registry manifest (tag default `latest`) |

use crate::error::{PullError, Result};
use std::fmt;

/// A parsed model ref.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelRef {
    Hf {
        /// `<org>/<repo>`.
        repo: String,
        /// A file path or a quant name.
        select: Option<String>,
        /// Branch, tag or commit; `None` = `main`.
        revision: Option<String>,
    },
    Url {
        /// Without the fragment.
        url: String,
        /// From a `#sha256=<hex>` fragment.
        sha256: Option<String>,
    },
    Ollama {
        /// `library` for official models.
        namespace: String,
        name: String,
        tag: String,
    },
}

/// Does `s` look like a ref rather than a filesystem path? (`hf:`, `ollama:`, `http(s)://`.)
pub fn looks_like_ref(s: &str) -> bool {
    s.starts_with("hf:")
        || s.starts_with("ollama:")
        || s.starts_with("https://")
        || s.starts_with("http://")
}

fn bad(s: &str, why: &str) -> PullError {
    PullError::BadRef(s.to_string(), why.to_string())
}

fn name_ok(part: &str, lower_only: bool) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && part.chars().all(|c| {
            (c.is_ascii_alphanumeric() && !(lower_only && c.is_ascii_uppercase()))
                || matches!(c, '-' | '_' | '.')
        })
}

/// A repo-relative file path or quant: no absolute paths, no `..`, no backslashes, no empty
/// segments (it becomes a path under the cache).
pub(crate) fn rel_path_ok(p: &str) -> bool {
    !p.is_empty()
        && !p.starts_with('/')
        && !p.contains('\\')
        && !p.contains('\0')
        && p.split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit())
}

impl ModelRef {
    pub fn parse(s: &str) -> Result<ModelRef> {
        let s_trim = s.trim();
        if let Some(body) = s_trim.strip_prefix("hf:") {
            return Self::parse_hf(s_trim, body);
        }
        if let Some(body) = s_trim.strip_prefix("ollama:") {
            return Self::parse_ollama(s_trim, body);
        }
        if s_trim.starts_with("https://") || s_trim.starts_with("http://") {
            let (url, frag) = match s_trim.split_once('#') {
                Some((u, f)) => (u, Some(f)),
                None => (s_trim, None),
            };
            let sha256 = match frag {
                None => None,
                Some(f) => {
                    let h = f.strip_prefix("sha256=").ok_or_else(|| {
                        bad(s, "the only URL fragment understood is #sha256=<hex>")
                    })?;
                    if !is_hex64(h) {
                        return Err(bad(s, "#sha256= needs 64 hex digits"));
                    }
                    Some(h.to_ascii_lowercase())
                }
            };
            let after = url.split_once("://").map(|x| x.1).unwrap_or_default();
            let (host, path) = after.split_once('/').unwrap_or((after, ""));
            if host.is_empty() {
                return Err(bad(s, "URL without a host"));
            }
            let file = path.split('?').next().unwrap_or_default();
            if file.rsplit('/').next().is_none_or(str::is_empty) {
                return Err(bad(s, "URL does not name a file"));
            }
            return Ok(ModelRef::Url {
                url: url.to_string(),
                sha256,
            });
        }
        Err(bad(
            s,
            "expected hf:<org>/<repo>[:<file-or-quant>][@rev], ollama:<name>[:<tag>] or an http(s) URL",
        ))
    }

    fn parse_hf(s: &str, body: &str) -> Result<ModelRef> {
        let (rest, revision) = match body.rsplit_once('@') {
            Some((r, rev)) => {
                if rev.is_empty() || rev.contains(':') || rev.contains("..") {
                    return Err(bad(s, "bad revision after @"));
                }
                (r, Some(rev.to_string()))
            }
            None => (body, None),
        };
        let (repo, select) = match rest.split_once(':') {
            Some((r, sel)) => (r, Some(sel)),
            None => (rest, None),
        };
        let mut parts = repo.split('/');
        let (Some(org), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(bad(s, "the repo must be <org>/<repo>"));
        };
        if !name_ok(org, false) || !name_ok(name, false) {
            return Err(bad(s, "repo names use [A-Za-z0-9._-]"));
        }
        let select = match select {
            Some(sel) if !rel_path_ok(sel) => {
                return Err(bad(s, "the file/quant after ':' must be a relative path"));
            }
            Some(sel) => Some(sel.to_string()),
            None => None,
        };
        Ok(ModelRef::Hf {
            repo: repo.to_string(),
            select,
            revision,
        })
    }

    fn parse_ollama(s: &str, body: &str) -> Result<ModelRef> {
        let body = body.to_ascii_lowercase();
        let (path, tag) = match body.rsplit_once(':') {
            Some((p, t)) if !t.contains('/') => (p.to_string(), t.to_string()),
            _ => (body.clone(), "latest".to_string()),
        };
        let (namespace, name) = match path.split_once('/') {
            Some((ns, n)) => (ns.to_string(), n.to_string()),
            None => ("library".to_string(), path.clone()),
        };
        if !name_ok(&namespace, true) || !name_ok(&name, true) || name.contains('/') {
            return Err(bad(
                s,
                "ollama names are [a-z0-9._-], optionally <user>/<name>",
            ));
        }
        if !name_ok(&tag, true) {
            return Err(bad(s, "bad ollama tag"));
        }
        Ok(ModelRef::Ollama {
            namespace,
            name,
            tag,
        })
    }

    /// The cache key: the canonical form, lower-cased where the hub is case-insensitive.
    /// `@main` is the default revision: the same cache entry as no revision.
    pub fn key(&self) -> String {
        match self {
            ModelRef::Url { url, .. } => url.clone(),
            ModelRef::Hf {
                repo,
                select,
                revision: Some(rev),
            } if rev == "main" => ModelRef::Hf {
                repo: repo.clone(),
                select: select.clone(),
                revision: None,
            }
            .key(),
            _ => self.to_string().to_ascii_lowercase(),
        }
    }

    /// `hf`, `url` or `ollama`.
    pub fn source(&self) -> &'static str {
        match self {
            ModelRef::Hf { .. } => "hf",
            ModelRef::Url { .. } => "url",
            ModelRef::Ollama { .. } => "ollama",
        }
    }
}

impl fmt::Display for ModelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelRef::Hf {
                repo,
                select,
                revision,
            } => {
                write!(f, "hf:{repo}")?;
                if let Some(s) = select {
                    write!(f, ":{s}")?;
                }
                if let Some(r) = revision {
                    write!(f, "@{r}")?;
                }
                Ok(())
            }
            ModelRef::Url { url, .. } => f.write_str(url),
            ModelRef::Ollama {
                namespace,
                name,
                tag,
            } => {
                if namespace == "library" {
                    write!(f, "ollama:{name}:{tag}")
                } else {
                    write!(f, "ollama:{namespace}/{name}:{tag}")
                }
            }
        }
    }
}

impl std::str::FromStr for ModelRef {
    type Err = PullError;
    fn from_str(s: &str) -> Result<Self> {
        ModelRef::parse(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_forms() {
        let r = ModelRef::parse("hf:Qwen/Qwen3-8B-GGUF:Q4_K_M@v1.0").unwrap();
        assert_eq!(
            r,
            ModelRef::Hf {
                repo: "Qwen/Qwen3-8B-GGUF".into(),
                select: Some("Q4_K_M".into()),
                revision: Some("v1.0".into())
            }
        );
        assert_eq!(r.to_string(), "hf:Qwen/Qwen3-8B-GGUF:Q4_K_M@v1.0");
        assert_eq!(r.key(), "hf:qwen/qwen3-8b-gguf:q4_k_m@v1.0");
        assert_eq!(
            ModelRef::parse("hf:o/r:Q8_0@main").unwrap().key(),
            ModelRef::parse("hf:O/R:q8_0").unwrap().key()
        );
        let r = ModelRef::parse("hf:org/repo").unwrap();
        assert_eq!(r.to_string(), "hf:org/repo");
        let r = ModelRef::parse("hf:org/repo:sub/dir/model-Q8_0.gguf").unwrap();
        assert!(
            matches!(r, ModelRef::Hf { select: Some(ref s), .. } if s == "sub/dir/model-Q8_0.gguf")
        );
        let r = ModelRef::parse("hf:org/repo@abc123").unwrap();
        assert!(
            matches!(r, ModelRef::Hf { select: None, revision: Some(ref v), .. } if v == "abc123")
        );
        for bad in [
            "hf:repo",
            "hf:a/b/c",
            "hf:org/repo:../x",
            "hf:org/repo:/etc/passwd",
            "hf:org/repo@",
            "hf:or g/repo",
            "hf:org/repo:a//b",
        ] {
            assert!(ModelRef::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn ollama_forms() {
        let r = ModelRef::parse("ollama:Llama3.2:3B").unwrap();
        assert_eq!(
            r,
            ModelRef::Ollama {
                namespace: "library".into(),
                name: "llama3.2".into(),
                tag: "3b".into()
            }
        );
        assert_eq!(r.to_string(), "ollama:llama3.2:3b");
        let r = ModelRef::parse("ollama:qwen3").unwrap();
        assert_eq!(r.to_string(), "ollama:qwen3:latest");
        let r = ModelRef::parse("ollama:someone/model:q4").unwrap();
        assert_eq!(r.to_string(), "ollama:someone/model:q4");
        assert!(ModelRef::parse("ollama:a/b/c").is_err());
        assert!(ModelRef::parse("ollama:").is_err());
    }

    #[test]
    fn url_forms() {
        let h = "ab".repeat(32);
        let r = ModelRef::parse(&format!("https://example.com/m/x.gguf#sha256={h}")).unwrap();
        assert_eq!(
            r,
            ModelRef::Url {
                url: "https://example.com/m/x.gguf".into(),
                sha256: Some(h)
            }
        );
        assert!(ModelRef::parse("https://example.com/").is_err());
        assert!(ModelRef::parse("https://example.com/x.gguf#md5=1").is_err());
        assert!(ModelRef::parse("ftp://x/y").is_err());
        assert!(ModelRef::parse("/models/x.gguf").is_err());
        assert!(looks_like_ref("hf:a/b") && !looks_like_ref("/models/a.gguf"));
    }
}
