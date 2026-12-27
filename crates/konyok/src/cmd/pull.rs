// SPDX-License-Identifier: Apache-2.0

//! `konyok pull | list | rm | which`, refs in `--model`/`inspect` arguments, and the serve
//! config's ref-named models (crate `konyok-pull`). Owner: task pull.
//!
//! Serve integration: a `[[model]]` whose `path` is a ref (`hf:...`, `ollama:...`, `https://...`)
//! is resolved to the cache at startup and also answers to the ref as a model name. A ref that is
//! not cached fails the startup with the `pull` command to run, unless `[pull] auto_download = true`
//! (then it is downloaded before the listeners open). `[pull] serve_cached = true` adds every
//! cached ref as a model of its own (id = the ref), so requests may name any pulled model.
//!
//! ```toml
//! [[model]]
//! id = "qwen3-8b"
//! path = "hf:Qwen/Qwen3-8B-GGUF:Q4_K_M"
//!
//! [pull]
//! cache_dir = "/models/cache"   # default: KONYOK_MODELS_DIR or ~/.cache/konyok/models
//! auto_download = false         # download missing refs at startup
//! serve_cached = false          # every pulled ref is a model
//! device = "auto"               # device of the serve_cached models
//! offline = false               # never touch the network (also KONYOK_OFFLINE=1)
//! ```

use konyok_core::{Error, Result};
use konyok_pull::{ModelRef, Progress, PullConfig, Puller, looks_like_ref};
use konyok_runtime::{ModelEntry, RegistryConfig};
use serde::Deserialize;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Cache options shared by the pull subcommands.
#[derive(Debug, Clone, Default, clap::Args)]
pub struct CacheArgs {
    /// Cache directory (default: `KONYOK_MODELS_DIR`, else `~/.cache/konyok/models`).
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// No network: only what is cached (also `KONYOK_OFFLINE=1` / `HF_HUB_OFFLINE=1`).
    #[arg(long)]
    pub offline: bool,
    /// Parallel connections per file (default 4, `KONYOK_PULL_CONNECTIONS`).
    #[arg(long)]
    pub connections: Option<usize>,
}

impl CacheArgs {
    pub fn config(&self) -> PullConfig {
        let mut c = PullConfig::from_env();
        if let Some(d) = &self.cache_dir {
            c.cache_dir = d.clone();
        }
        c.offline |= self.offline;
        if let Some(n) = self.connections {
            c.connections = n.max(1);
        }
        c
    }

    pub fn puller(&self) -> Result<Puller> {
        Ok(Puller::new(self.config())?)
    }
}

fn parse_ref(s: &str) -> Result<ModelRef> {
    Ok(ModelRef::parse(s)?)
}

fn human(n: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i + 1 < U.len() {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", U[i])
    }
}

/// Progress on stderr: a redrawn line on a terminal, a line every 5 s otherwise.
#[derive(Debug)]
pub struct TermProgress {
    tty: bool,
    s: Mutex<ProgState>,
}

#[derive(Debug)]
struct ProgState {
    file: String,
    total: u64,
    have: u64,
    start_have: u64,
    started: Instant,
    last: Instant,
}

impl TermProgress {
    pub fn new() -> Self {
        let now = Instant::now();
        TermProgress {
            tty: std::io::stderr().is_terminal(),
            s: Mutex::new(ProgState {
                file: String::new(),
                total: 0,
                have: 0,
                start_have: 0,
                started: now,
                last: now,
            }),
        }
    }

    fn line(s: &ProgState) -> String {
        let secs = s.started.elapsed().as_secs_f64().max(1e-3);
        let rate = (s.have - s.start_have) as f64 / secs;
        let pct = if s.total > 0 {
            format!("{:5.1}%", 100.0 * s.have as f64 / s.total as f64)
        } else {
            "    ?".into()
        };
        let eta = if rate > 0.0 && s.total > s.have {
            let e = ((s.total - s.have) as f64 / rate) as u64;
            format!(" eta {}:{:02}", e / 60, e % 60)
        } else {
            String::new()
        };
        format!(
            "{} {pct} {} / {} {}/s{eta}",
            s.file,
            human(s.have),
            human(s.total),
            human(rate as u64)
        )
    }
}

impl Default for TermProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl Progress for TermProgress {
    fn begin(&self, file: &str, total: u64, have: u64) {
        if let Ok(mut s) = self.s.lock() {
            let now = Instant::now();
            *s = ProgState {
                file: file.to_string(),
                total,
                have,
                start_have: have,
                started: now,
                last: now,
            };
            if have > 0 {
                eprintln!("{file}: resuming at {} of {}", human(have), human(total));
            }
        }
    }

    fn advance(&self, bytes: u64) {
        let Ok(mut s) = self.s.lock() else { return };
        s.have += bytes;
        let every = if self.tty {
            Duration::from_millis(200)
        } else {
            Duration::from_secs(5)
        };
        if s.last.elapsed() >= every {
            s.last = Instant::now();
            let l = Self::line(&s);
            let mut e = std::io::stderr().lock();
            if self.tty {
                let _ = write!(e, "\r\x1b[2K{l}");
            } else {
                let _ = writeln!(e, "{l}");
            }
            let _ = e.flush();
        }
    }

    fn end(&self, file: &str, how: &str) {
        if self.tty {
            eprint!("\r\x1b[2K");
        }
        eprintln!("{file}: {how}");
    }
}

pub fn pull(reference: &str, args: &CacheArgs) -> Result<serde_json::Value> {
    let r = parse_ref(reference)?;
    let p = args.puller()?;
    let rep = p.pull(&r, &TermProgress::new())?;
    Ok(serde_json::json!({
        "ref": rep.manifest.reference,
        "path": rep.path,
        "format": rep.manifest.format,
        "revision": rep.manifest.revision,
        "commit": rep.manifest.commit,
        "files": rep.manifest.files.iter().map(|f| serde_json::json!({
            "path": f.path, "size": f.size, "sha256": f.sha256, "external": f.external,
        })).collect::<Vec<_>>(),
        "size_bytes": rep.manifest.total_bytes(),
        "downloaded_bytes": rep.downloaded,
        "up_to_date": rep.up_to_date,
    }))
}

pub fn list(args: &CacheArgs) -> Result<serde_json::Value> {
    let p = args.puller()?;
    let store = p.store();
    let rows: Vec<serde_json::Value> = p
        .list()?
        .into_iter()
        .map(|m| {
            serde_json::json!({
                "ref": m.reference,
                "path": store.abs(&m.path),
                "format": m.format,
                "size_bytes": m.total_bytes(),
                "files": m.files.len(),
                "commit": m.commit,
                "pulled_at": m.pulled_at,
                "intact": store.intact(&m),
            })
        })
        .collect();
    Ok(serde_json::json!({ "cache_dir": store.root(), "models": rows }))
}

pub fn rm(reference: &str, args: &CacheArgs) -> Result<serde_json::Value> {
    let r = parse_ref(reference)?;
    let p = args.puller()?;
    match p.remove(&r)? {
        Some((m, freed)) => Ok(serde_json::json!({
            "ref": m.reference, "removed": true, "freed_bytes": freed,
        })),
        None => Err(Error::NotFound(format!("{r} is not in the cache"))),
    }
}

pub fn which(reference: &str, args: &CacheArgs) -> Result<PathBuf> {
    let r = parse_ref(reference)?;
    Ok(args.puller()?.which(&r)?)
}

/// A `--model` / `inspect` argument: an existing path as is, a ref resolved to the cache (no
/// download).
pub fn model_path(p: PathBuf) -> Result<PathBuf> {
    match p.to_str() {
        Some(s) if !p.exists() && looks_like_ref(s) => which(s, &CacheArgs::default()),
        _ => Ok(p),
    }
}

/// The serve config's `[pull]` section.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PullSection {
    pub cache_dir: Option<PathBuf>,
    pub auto_download: bool,
    pub serve_cached: bool,
    pub device: String,
    pub offline: bool,
}

impl Default for PullSection {
    fn default() -> Self {
        PullSection {
            cache_dir: None,
            auto_download: false,
            serve_cached: false,
            device: "auto".into(),
            offline: false,
        }
    }
}

impl PullSection {
    pub fn from_value(v: toml::Value) -> Result<Self> {
        v.try_into()
            .map_err(|e| Error::InvalidInput(format!("[pull]: {e}")))
    }

    pub fn puller(&self) -> Result<Puller> {
        CacheArgs {
            cache_dir: self.cache_dir.clone(),
            offline: self.offline,
            connections: None,
        }
        .puller()
    }
}

fn names(cfg: &RegistryConfig) -> std::collections::BTreeSet<String> {
    cfg.models
        .iter()
        .flat_map(|m| {
            std::iter::once(m.id.clone())
                .chain(m.aliases.iter().cloned())
                .chain(m.variants.keys().cloned())
        })
        .collect()
}

/// Resolve the ref-valued `path`s of `cfg` to the cache (downloading when `auto_download`), make
/// each ref a model name, and with `serve_cached` add every cached ref as a model. Blocking.
pub fn apply_to_registry(
    cfg: &mut RegistryConfig,
    section: &PullSection,
    puller: &Puller,
    progress: &dyn Progress,
) -> Result<()> {
    let mut taken = names(cfg);
    let mut used_keys = std::collections::BTreeSet::new();
    for m in cfg.models.iter_mut().filter(|m| m.upstream.is_none()) {
        let Some(s) = m.path.to_str().map(str::to_string) else {
            continue;
        };
        if !looks_like_ref(&s) || Path::new(&s).exists() {
            continue;
        }
        let r = ModelRef::parse(&s)
            .map_err(|e| Error::InvalidInput(format!("model {:?}: {e}", m.id)))?;
        let path = match puller.which(&r) {
            Ok(p) => p,
            Err(konyok_pull::PullError::NotFound(_)) if section.auto_download => {
                tracing::info!(model = %m.id, reference = %r, "downloading (auto_download)");
                puller.pull(&r, progress)?.path
            }
            Err(konyok_pull::PullError::NotFound(why)) => {
                return Err(Error::NotFound(format!(
                    "model {:?}: {why} (or set [pull] auto_download = true)",
                    m.id
                )));
            }
            Err(e) => return Err(e.into()),
        };
        tracing::info!(model = %m.id, reference = %r, path = %path.display(), "model ref resolved");
        m.path = path;
        used_keys.insert(r.key());
        for name in [s.clone(), r.to_string()] {
            if taken.insert(name.clone()) {
                m.aliases.push(name);
            }
        }
    }
    if section.serve_cached {
        let store = puller.store();
        for man in puller.list()? {
            if used_keys.contains(&man.key) || !store.intact(&man) {
                continue;
            }
            if !taken.insert(man.reference.clone()) {
                continue;
            }
            let entry: ModelEntry = serde_json::from_value(serde_json::json!({
                "id": man.reference,
                "path": store.abs(&man.path),
                "device": section.device,
            }))
            .map_err(|e| Error::Internal(format!("cached model entry: {e}")))?;
            cfg.models.push(entry);
        }
    }
    cfg.validate()
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_pull::NoProgress;
    use konyok_pull::mock::{MockFile, MockServer, gguf_bytes};

    const COMMIT: &str = "89abcdef0123456789abcdef0123456789abcdef";

    fn setup(tag: &str) -> (PathBuf, MockServer, MockServer, PullConfig) {
        let dir =
            std::env::temp_dir().join(format!("konyok-engine-pull-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let hub = MockServer::start();
        let cdn = MockServer::start_as("localhost");
        hub.hf_repo(
            &cdn,
            "org/repo",
            COMMIT,
            &[
                MockFile::lfs("m-Q4_K_M.gguf", gguf_bytes(5000, 1)),
                MockFile::lfs("m-Q8_0.gguf", gguf_bytes(7000, 2)),
            ],
            100,
        );
        let mut c = PullConfig::new(dir.join("cache"));
        c.hf_endpoint = hub.base();
        c.min_free = 0;
        (dir, hub, cdn, c)
    }

    fn registry(text: &str) -> RegistryConfig {
        RegistryConfig::from_toml(text).unwrap()
    }

    /// A ref that is not cached is an error naming the pull command; `auto_download` fetches it at
    /// startup; later starts resolve it from the cache, and `serve_cached` adds the other pulled refs.
    #[test]
    fn refs_in_the_registry_resolve_to_the_cache() {
        let (dir, _hub, cdn, c) = setup("reg");
        let p = Puller::new(c).unwrap();
        let text = "[[model]]\nid = \"q4\"\npath = \"hf:org/repo:Q4_K_M\"\n";
        let mut cfg = registry(text);
        let err = apply_to_registry(&mut cfg, &PullSection::default(), &p, &NoProgress)
            .unwrap_err()
            .to_string();
        assert!(err.contains("konyok pull hf:org/repo:Q4_K_M"), "{err}");
        assert!(err.contains("auto_download"), "{err}");
        assert!(cdn.log().is_empty());
        let auto = PullSection {
            auto_download: true,
            ..PullSection::default()
        };
        let mut cfg = registry(text);
        apply_to_registry(&mut cfg, &auto, &p, &NoProgress).unwrap();
        let m = &cfg.models[0];
        assert!(m.path.ends_with("m-Q4_K_M.gguf") && m.path.is_file());
        assert_eq!(m.aliases, ["hf:org/repo:Q4_K_M"]);
        p.pull(&ModelRef::parse("hf:org/repo:Q8_0").unwrap(), &NoProgress)
            .unwrap();
        cdn.clear_log();
        let sc = PullSection {
            serve_cached: true,
            device: "flex".into(),
            ..PullSection::default()
        };
        let mut cfg = registry(text);
        apply_to_registry(&mut cfg, &sc, &p, &NoProgress).unwrap();
        assert!(cdn.log().is_empty());
        let ids: Vec<&str> = cfg.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["q4", "hf:org/repo:Q8_0"]);
        assert_eq!(cfg.models[1].device, "flex");
        assert!(cfg.models[1].path.ends_with("m-Q8_0.gguf"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_pull_section_parses() {
        let v: toml::Value = toml::from_str("auto_download = true\ncache_dir = \"/c\"\n").unwrap();
        let s = PullSection::from_value(v).unwrap();
        assert!(s.auto_download && !s.serve_cached);
        assert_eq!(s.cache_dir, Some(PathBuf::from("/c")));
        let bad: toml::Value = toml::from_str("auto = true\n").unwrap();
        assert!(PullSection::from_value(bad).is_err());
        assert_eq!(human(1536), "1.5 KiB");
        assert_eq!(human(12), "12 B");
    }
}
