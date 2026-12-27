// SPDX-License-Identifier: Apache-2.0

#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![allow(missing_docs)]

pub mod error;
mod fetch;
mod hf;
pub mod http;
pub mod knobs;
#[cfg(any(test, feature = "mock"))]
pub mod mock;
mod ollama;
pub mod refs;
pub mod select;
pub mod store;

pub use error::{PullError, Result};
pub use http::{ProxyMode, Secret};
pub use refs::{ModelRef, looks_like_ref};
pub use select::Format;
pub use store::{Manifest, ManifestFile, Store};

use fetch::{Env, Expect};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Default Hugging Face endpoint (`HF_ENDPOINT` overrides).
pub const HF_ENDPOINT: &str = "https://huggingface.co";
/// Default Ollama registry (`KONYOK_OLLAMA_REGISTRY` overrides).
pub const OLLAMA_REGISTRY: &str = "https://registry.ollama.ai";

/// Everything a pull needs. [`PullConfig::from_env`] reads the environment; tests build it directly.
#[derive(Debug, Clone)]
pub struct PullConfig {
    /// Cache root (`KONYOK_MODELS_DIR`; default `$XDG_CACHE_HOME/konyok/models` or
    /// `~/.cache/konyok/models`).
    pub cache_dir: PathBuf,
    /// No network at all: only what is cached (`KONYOK_OFFLINE=1`, `HF_HUB_OFFLINE=1`).
    pub offline: bool,
    pub hf_endpoint: String,
    pub ollama_registry: String,
    /// `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`, else the token file (`HF_TOKEN_PATH`,
    /// `$HF_HOME/token`, `~/.cache/huggingface/token`). Sent only to the HF endpoint's host.
    pub hf_token: Option<Secret>,
    /// An existing HF hub cache to reuse read-only (`HF_HUB_CACHE`, `$HF_HOME/hub`,
    /// `~/.cache/huggingface/hub`); `None` = do not look (`KONYOK_NO_FOREIGN_CACHE=1`).
    pub hf_cache: Option<PathBuf>,
    /// An existing Ollama store to reuse read-only (`OLLAMA_MODELS`, `~/.ollama/models`).
    pub ollama_store: Option<PathBuf>,
    pub proxy: ProxyMode,
    /// Parallel connections per file.
    pub connections: usize,
    /// Bytes per Range request.
    pub chunk_size: u64,
    /// Retries per chunk after a transport error or a 5xx.
    pub retries: u32,
    /// First retry delay (doubles per retry).
    pub retry_backoff: Duration,
    /// Stall timeout per read.
    pub read_timeout: Duration,
    /// Free bytes that must remain after a download.
    pub min_free: u64,
    /// Re-hash blobs reused from an external store (default: size check only).
    pub verify_reused: bool,
}

fn env_flag(v: Option<String>) -> bool {
    v.is_some_and(|s| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

impl PullConfig {
    /// Defaults with `cache_dir` as the root, no token, no foreign stores, direct connections.
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        PullConfig {
            cache_dir: cache_dir.into(),
            offline: false,
            hf_endpoint: HF_ENDPOINT.into(),
            ollama_registry: OLLAMA_REGISTRY.into(),
            hf_token: None,
            hf_cache: None,
            ollama_store: None,
            proxy: ProxyMode::None,
            connections: 4,
            chunk_size: 64 << 20,
            retries: 5,
            retry_backoff: Duration::from_millis(500),
            read_timeout: Duration::from_secs(60),
            min_free: 256 << 20,
            verify_reused: false,
        }
    }

    /// From the process environment.
    ///
    /// No `std::env` read here: the lookup answers `KONYOK_MODELS_DIR`, `KONYOK_NO_FOREIGN_CACHE`,
    /// `KONYOK_OFFLINE`, `KONYOK_OLLAMA_REGISTRY`, `KONYOK_PULL_CONNECTIONS` from `crate::knobs::pull::get()`
    /// (`models_dir`, `no_foreign_cache`, `offline`, `ollama_registry`, `connections`, cloned) and
    /// every other name through `konyok_config::foreign(k)` (all of them are in `konyok_config::FOREIGN`);
    /// empty values stay filtered out. `from_env_with` does not change.
    pub fn from_env() -> Self {
        let knobs = crate::knobs::pull::get();
        Self::from_env_with(|k| {
            let v = match k {
                "KONYOK_MODELS_DIR" => knobs.models_dir.clone(),
                "KONYOK_NO_FOREIGN_CACHE" => knobs.no_foreign_cache.clone(),
                "KONYOK_OFFLINE" => knobs.offline.clone(),
                "KONYOK_OLLAMA_REGISTRY" => knobs.ollama_registry.clone(),
                "KONYOK_PULL_CONNECTIONS" => knobs.connections.clone(),
                _ => konyok_config::foreign(k),
            };
            v.filter(|v| !v.is_empty())
        })
    }

    /// From an environment lookup (testable without touching the process environment).
    pub fn from_env_with(get: impl Fn(&str) -> Option<String>) -> Self {
        let home = get("HOME").map(PathBuf::from);
        let cache_home = get("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| home.as_ref().map(|h| h.join(".cache")));
        let cache_dir = get("KONYOK_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                cache_home
                    .clone()
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join("konyok/models")
            });
        let hf_home = get("HF_HOME")
            .map(PathBuf::from)
            .or_else(|| cache_home.as_ref().map(|c| c.join("huggingface")));
        let no_foreign = env_flag(get("KONYOK_NO_FOREIGN_CACHE"));
        let hf_cache = (!no_foreign)
            .then(|| {
                get("HF_HUB_CACHE")
                    .map(PathBuf::from)
                    .or_else(|| hf_home.as_ref().map(|h| h.join("hub")))
            })
            .flatten();
        let ollama_store = (!no_foreign)
            .then(|| {
                get("OLLAMA_MODELS")
                    .map(PathBuf::from)
                    .or_else(|| home.as_ref().map(|h| h.join(".ollama/models")))
            })
            .flatten();
        let token_file = get("HF_TOKEN_PATH")
            .map(PathBuf::from)
            .or_else(|| hf_home.as_ref().map(|h| h.join("token")));
        let hf_token = get("HF_TOKEN")
            .or_else(|| get("HUGGING_FACE_HUB_TOKEN"))
            .or_else(|| token_file.and_then(|p| std::fs::read_to_string(p).ok()))
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .map(Secret::new);
        let mut c = PullConfig::new(cache_dir);
        c.offline = env_flag(get("KONYOK_OFFLINE")) || env_flag(get("HF_HUB_OFFLINE"));
        c.hf_endpoint = get("HF_ENDPOINT").unwrap_or_else(|| HF_ENDPOINT.into());
        c.ollama_registry = get("KONYOK_OLLAMA_REGISTRY").unwrap_or_else(|| OLLAMA_REGISTRY.into());
        c.hf_token = hf_token;
        c.hf_cache = hf_cache;
        c.ollama_store = ollama_store;
        c.proxy = ProxyMode::Env;
        if let Some(n) = get("KONYOK_PULL_CONNECTIONS").and_then(|v| v.parse().ok()) {
            c.connections = n;
        }
        c
    }
}

/// Progress callbacks (the CLI draws a line on stderr; the server logs).
pub trait Progress: Sync {
    /// A file starts: `total` bytes (0 = unknown), `have` already on disk (resume).
    fn begin(&self, _file: &str, _total: u64, _have: u64) {}
    /// `bytes` more arrived (called from several threads).
    fn advance(&self, _bytes: u64) {}
    /// A file is done: `how` = `downloaded`, `cached`, `reused from <store>`.
    fn end(&self, _file: &str, _how: &str) {}
}

/// No output.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoProgress;
impl Progress for NoProgress {}

/// What [`Puller::pull`] did.
#[derive(Debug, Clone)]
pub struct PullReport {
    pub manifest: Manifest,
    /// Absolute path the engine opens.
    pub path: PathBuf,
    /// Bytes fetched over the network by this call.
    pub downloaded: u64,
    /// The ref was already complete in the cache (no file fetched).
    pub up_to_date: bool,
}

/// One file to obtain.
struct Want {
    /// Display / manifest name.
    name: String,
    url: String,
    expect: Expect,
    /// Root-relative snapshot link.
    link: PathBuf,
    /// Places in external stores that may already hold it.
    reuse: Vec<(PathBuf, &'static str)>,
}

/// The client: config + cache + HTTP agent.
#[derive(Debug, Clone)]
pub struct Puller {
    cfg: PullConfig,
    store: Store,
    client: http::Client,
}

fn now_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A URL's file name (percent-escapes kept, unsafe characters replaced).
fn url_file_name(url: &str) -> String {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let name = path.rsplit('/').next().unwrap_or("download");
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '%') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() || clean == "." || clean == ".." {
        "download".into()
    } else {
        clean
    }
}

impl Puller {
    pub fn new(cfg: PullConfig) -> Result<Puller> {
        let client = http::Client::new(&cfg)?;
        Ok(Puller {
            store: Store::new(cfg.cache_dir.clone()),
            cfg,
            client,
        })
    }

    pub fn config(&self) -> &PullConfig {
        &self.cfg
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Every pulled ref.
    pub fn list(&self) -> Result<Vec<Manifest>> {
        self.store.manifests()
    }

    /// Forget `r`: its manifest, its snapshot links, and our blobs nothing else uses. External
    /// stores are never touched. Returns the bytes freed, `None` when `r` was not pulled.
    pub fn remove(&self, r: &ModelRef) -> Result<Option<(Manifest, u64)>> {
        self.store.remove(&r.key())
    }

    /// The path the engine opens for `r`, from the cache or (read-only) an existing HF / Ollama
    /// store. Never touches the network. `NotFound` when nothing is there.
    pub fn which(&self, r: &ModelRef) -> Result<PathBuf> {
        if let Some(m) = self.store.manifest(&r.key())? {
            if self.store.intact(&m) {
                return Ok(self.store.abs(&m.path));
            }
            return Err(PullError::NotFound(format!(
                "{r}: cached files are missing or truncated; pull it again"
            )));
        }
        match r {
            ModelRef::Hf {
                repo,
                select,
                revision,
            } => {
                if let Some(hfc) = &self.cfg.hf_cache {
                    let rev = revision.as_deref().unwrap_or("main");
                    if let Some(l) = hf::cache_listing(hfc, repo, rev) {
                        let s = select::select(repo, &l.files, select.as_deref())?;
                        let snap = hf::cache_repo_dir(hfc, repo)
                            .join("snapshots")
                            .join(&l.commit);
                        return Ok(snap.join(&s.primary));
                    }
                }
            }
            ModelRef::Ollama {
                namespace,
                name,
                tag,
            } => {
                if let Some(os) = &self.cfg.ollama_store
                    && let Some(layer) = ollama::store_manifest(os, namespace, name, tag)
                    && let Some(p) = ollama::store_blob(os, &layer)
                {
                    return Ok(p);
                }
            }
            ModelRef::Url { .. } => {}
        }
        Err(PullError::NotFound(format!(
            "{r} is not in the cache ({}); run `konyok pull {r}`",
            self.store.root().display()
        )))
    }

    /// Download `r` (what is missing of it) and return where it is.
    ///
    /// Offline, a file found in an external store is usable but not recorded as ours. The space
    /// check counts what has to come over the network, minus what partial files already hold.
    pub fn pull(&self, r: &ModelRef, progress: &dyn Progress) -> Result<PullReport> {
        let key = r.key();
        let existing = self.store.manifest(&key)?.filter(|m| self.store.intact(m));
        if self.cfg.offline {
            if let Some(m) = existing {
                return Ok(self.report(m, 0, true));
            }
            return match self.which(r) {
                Ok(p) => {
                    let m = Manifest {
                        reference: r.to_string(),
                        key,
                        source: r.source().into(),
                        format: if p.is_dir() {
                            Format::Safetensors
                        } else {
                            Format::Gguf
                        },
                        path: p.clone(),
                        revision: None,
                        commit: None,
                        files: Vec::new(),
                        pulled_at: now_s(),
                    };
                    Ok(PullReport {
                        manifest: m,
                        path: p,
                        downloaded: 0,
                        up_to_date: true,
                    })
                }
                Err(_) => Err(PullError::Offline(format!(
                    "{r} is not in the cache and offline mode forbids downloading it"
                ))),
            };
        }
        self.store.ensure()?;
        let (wants, format, primary, revision, commit) = self.plan(r)?;
        if let Some(m) = existing
            && m.commit == commit
            && m.files.len() == wants.len()
        {
            return Ok(self.report(m, 0, true));
        }
        let mut need = 0u64;
        for w in &wants {
            if self.reusable(w).is_none() {
                let id = self.partial_id(w);
                need += w
                    .expect
                    .size
                    .unwrap_or(0)
                    .saturating_sub(fetch::partial_have(&self.store, &id));
            }
        }
        let free = store::free_space(self.store.root())?;
        if free < need.saturating_add(self.cfg.min_free) {
            return Err(PullError::NoSpace {
                need: need + self.cfg.min_free,
                free,
                path: self.store.root().display().to_string(),
            });
        }
        let env = Env {
            client: &self.client,
            cfg: &self.cfg,
            store: &self.store,
            progress,
        };
        let mut files = Vec::with_capacity(wants.len());
        let mut downloaded = 0;
        for w in &wants {
            let (blob, sha256, size, external) = match self.reusable(w) {
                Some((p, how, external)) => {
                    let sha = match (
                        &w.expect.sha256,
                        self.cfg.verify_reused || w.expect.sha256.is_none(),
                    ) {
                        (Some(s), false) => s.clone(),
                        _ => fetch::verify_existing(&p, &w.expect, &w.name)?,
                    };
                    progress.end(&w.name, how);
                    let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                    (p, sha, size, external)
                }
                None => {
                    let id = self.partial_id(w);
                    let f = fetch::fetch(env, &w.url, &id, &w.expect, &w.name)?;
                    downloaded += f.downloaded;
                    (f.blob, f.sha256, f.size, false)
                }
            };
            self.store.link(&w.link, &blob)?;
            let blob_rel = if external {
                blob
            } else {
                blob.strip_prefix(self.store.root())
                    .map(Path::to_path_buf)
                    .unwrap_or(blob)
            };
            files.push(ManifestFile {
                path: w.name.clone(),
                size,
                sha256,
                link: w.link.clone(),
                blob: blob_rel,
                external,
            });
        }
        let m = Manifest {
            reference: r.to_string(),
            key,
            source: r.source().into(),
            format,
            path: primary,
            revision,
            commit,
            files,
            pulled_at: now_s(),
        };
        self.store.write_manifest(&m)?;
        Ok(self.report(m, downloaded, false))
    }

    fn report(&self, m: Manifest, downloaded: u64, up_to_date: bool) -> PullReport {
        PullReport {
            path: self.store.abs(&m.path),
            manifest: m,
            downloaded,
            up_to_date,
        }
    }

    fn partial_id(&self, w: &Want) -> String {
        w.expect
            .sha256
            .clone()
            .unwrap_or_else(|| store::sha256_str(&w.url))
    }

    /// An existing copy of `w`: (path, how, external).
    fn reusable(&self, w: &Want) -> Option<(PathBuf, &'static str, bool)> {
        let size_ok = |p: &Path| {
            std::fs::metadata(p)
                .is_ok_and(|m| m.is_file() && w.expect.size.is_none_or(|n| n == m.len()))
        };
        if let Some(sha) = &w.expect.sha256
            && store::is_sha256_hex(sha)
        {
            let p = self.store.blob_path(sha);
            if size_ok(&p) {
                return Some((p, "cached", false));
            }
        }
        w.reuse
            .iter()
            .find(|(p, _)| size_ok(p))
            .map(|(p, how)| (p.clone(), *how, true))
    }

    /// The files of `r`, their format, the primary path (root-relative), revision and commit.
    #[allow(clippy::type_complexity)]
    fn plan(
        &self,
        r: &ModelRef,
    ) -> Result<(Vec<Want>, Format, PathBuf, Option<String>, Option<String>)> {
        match r {
            ModelRef::Hf {
                repo,
                select,
                revision,
            } => {
                let rev = revision.as_deref().unwrap_or("main");
                let l = hf::resolve(&self.client, &self.cfg.hf_endpoint, repo, rev)?;
                let s = select::select(repo, &l.files, select.as_deref())?;
                let snap = PathBuf::from("snapshots/hf")
                    .join(repo.replace('/', "--"))
                    .join(&l.commit);
                let wants = s
                    .files
                    .iter()
                    .map(|f| Want {
                        name: f.path.clone(),
                        url: hf::file_url(&self.cfg.hf_endpoint, repo, &l.commit, &f.path),
                        expect: Expect {
                            size: Some(f.size),
                            sha256: f.sha256.clone(),
                            git_sha1: f.git_oid.clone(),
                            no_range: false,
                            validator: None,
                        },
                        link: snap.join(&f.path),
                        reuse: self
                            .cfg
                            .hf_cache
                            .as_ref()
                            .and_then(|c| hf::cache_blob(c, repo, f))
                            .map(|p| vec![(p, "reused from the HF cache")])
                            .unwrap_or_default(),
                    })
                    .collect();
                let primary = if s.primary.is_empty() {
                    snap
                } else {
                    snap.join(&s.primary)
                };
                Ok((
                    wants,
                    s.format,
                    primary,
                    Some(rev.to_string()),
                    Some(l.commit),
                ))
            }
            ModelRef::Ollama {
                namespace,
                name,
                tag,
            } => {
                let (layer, digest) = ollama::manifest(
                    &self.client,
                    &self.cfg.ollama_registry,
                    namespace,
                    name,
                    tag,
                )?;
                let link = PathBuf::from("snapshots/ollama")
                    .join(namespace)
                    .join(name)
                    .join(tag)
                    .join("model.gguf");
                let want = Want {
                    name: "model.gguf".into(),
                    url: ollama::blob_url(
                        &self.cfg.ollama_registry,
                        namespace,
                        name,
                        &layer.sha256,
                    ),
                    expect: Expect {
                        size: Some(layer.size),
                        sha256: Some(layer.sha256.clone()),
                        git_sha1: None,
                        no_range: false,
                        validator: None,
                    },
                    link: link.clone(),
                    reuse: self
                        .cfg
                        .ollama_store
                        .as_ref()
                        .and_then(|s| ollama::store_blob(s, &layer))
                        .map(|p| vec![(p, "reused from the Ollama store")])
                        .unwrap_or_default(),
                };
                Ok((
                    vec![want],
                    Format::Gguf,
                    link,
                    Some(tag.clone()),
                    Some(digest),
                ))
            }
            ModelRef::Url { url, sha256 } => {
                let fetch::Probe {
                    size,
                    ranged,
                    validator,
                } = fetch::probe(&self.client, url)?;
                let file = url_file_name(url);
                let link = PathBuf::from("snapshots/url")
                    .join(&store::sha256_str(url)[..16])
                    .join(&file);
                let format = if file.to_ascii_lowercase().ends_with(".gguf") {
                    Format::Gguf
                } else if file.ends_with(".safetensors") {
                    Format::Safetensors
                } else {
                    Format::Other
                };
                let want = Want {
                    name: file,
                    url: url.clone(),
                    expect: Expect {
                        size,
                        sha256: sha256.clone(),
                        git_sha1: None,
                        no_range: !ranged,
                        validator,
                    },
                    link: link.clone(),
                    reuse: Vec::new(),
                };
                Ok((vec![want], format, link, None, sha256.clone()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// The token never shows in the config's `Debug` output.
    #[test]
    fn config_from_env() {
        let dir = std::env::temp_dir().join(format!("konyok-pull-env-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("hf")).unwrap();
        std::fs::write(dir.join("hf/token"), "hf_secret_from_file\n").unwrap();
        let env: BTreeMap<&str, String> = [
            ("HOME", "/home/u".to_string()),
            ("HF_HOME", dir.join("hf").display().to_string()),
            ("HF_HUB_OFFLINE", "1".to_string()),
        ]
        .into();
        let c = PullConfig::from_env_with(|k| env.get(k).cloned());
        assert_eq!(c.cache_dir, PathBuf::from("/home/u/.cache/konyok/models"));
        assert!(c.offline);
        assert_eq!(c.hf_token, Some(Secret::new("hf_secret_from_file")));
        assert_eq!(c.hf_cache, Some(dir.join("hf/hub")));
        assert_eq!(
            c.ollama_store,
            Some(PathBuf::from("/home/u/.ollama/models"))
        );
        assert!(!format!("{c:?}").contains("hf_secret"));
        let env: BTreeMap<&str, String> = [
            ("HOME", "/home/u".to_string()),
            ("KONYOK_MODELS_DIR", "/m".to_string()),
            ("HF_TOKEN", "hf_env".to_string()),
            ("KONYOK_NO_FOREIGN_CACHE", "1".to_string()),
        ]
        .into();
        let c = PullConfig::from_env_with(|k| env.get(k).cloned());
        assert_eq!(c.cache_dir, PathBuf::from("/m"));
        assert!(!c.offline);
        assert_eq!(c.hf_token, Some(Secret::new("hf_env")));
        assert_eq!((c.hf_cache, c.ollama_store), (None, None));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn url_file_names() {
        assert_eq!(
            url_file_name("https://h/a/b/model.Q4.gguf?download=1"),
            "model.Q4.gguf"
        );
        assert_eq!(url_file_name("https://h/a/we ird$.gguf"), "we_ird_.gguf");
        assert_eq!(url_file_name("https://h/a/.."), "download");
    }
}
