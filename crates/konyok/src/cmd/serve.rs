// SPDX-License-Identifier: Apache-2.0

//! `konyok serve <MODEL>...` and `konyok serve --config`: the HTTP API. Owner: task server.
//!
//! Models named on the command line become a config in memory ([`Source::models`]) that takes the
//! same way as a file; only their device is chosen here ([`fastest`]).
//!
//! Wires the model registry (llama-swap's basics: load on demand, TTL reaper, preload, budgets),
//! the engine (per-model schedulers + sampler chains), the router (OpenAI routes, `/health`,
//! `/status`, admin, API plugins) and the listeners (plain / TLS / mTLS, bearer). SIGINT / SIGTERM
//! shut down gracefully: listeners stop accepting, running requests get
//! `[server] shutdown_grace_s`, then the workers stop. The first signal also ends tuning
//! ([`konyok_backend::trials::Trials::stop`]) and each forced exit waits briefly for the running
//! kernel candidate ([`leave`]), so an ordinary stop does not ban a sound kernel. A shutdown never
//! hangs on a device that stopped completing work: a watchdog ([`shutdown_watchdog`]) ends the
//! process once a device reading has waited [`STALL_EXIT`] (a GPU stall: the workers' syncs never
//! return), or at `grace` + [`SHUTDOWN_EXTRA`] in any case; a second SIGINT / SIGTERM ends it at
//! once.
//!
//! A listener that is not on a loopback address needs client authentication or an explicit
//! `insecure_open`, or the server refuses to start ([`guarded_listeners`]).
//!
//! Compute never runs on the tokio runtime: the server hands each forward to the model's worker
//! thread (scheduler steps inside `konyok_core::guard::catch`) and each preparation / service call to
//! the blocking pool inside `guard::catch`, so a burn panic becomes a 500 for that request
//! (ARCHITECTURE.md §4).
//!
//! A `[pull]` section (see `cmd::pull`) resolves `[[model]]` paths written as model refs
//! (`hf:...`, `ollama:...`, URLs) to the download cache before the registry starts, and can serve
//! every cached ref by name.

use konyok_backend::{BackendRegistry, DeviceKind, DeviceSpec};
use konyok_config::Layers;
use konyok_core::{Error, Result};
use konyok_runtime::ModelEntry;
use konyok_server::access::{Access, Exposure, with_access};
use konyok_server::config::ServeConfig;
use konyok_server::tls::ListenerConfig;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
}

/// A device reading outstanding this long during a shutdown: the device stopped completing
/// work, nothing will drain, the process ends now.
const STALL_EXIT: Duration = Duration::from_secs(5);
/// After the grace period, how long the workers and models get to stop before the process ends
/// anyway.
const SHUTDOWN_EXTRA: Duration = Duration::from_secs(10);

/// Waits at most `limit` for the kernel candidates a tuner runs, so an ordinary exit does not ban
/// a sound kernel: new candidates are refused and the running ones get the time to finish
/// (`konyok_backend::trials`). Returns whether all of them ended within `limit`; when one did not,
/// one line on stderr says it will not be run again.
pub(crate) fn leave(trials: &konyok_backend::trials::Trials, limit: Duration) -> bool {
    let ended = trials.close(limit);
    if !ended {
        eprintln!(
            "konyok: a GPU kernel under test did not end within {:.0} s; it will not be used again",
            limit.as_secs_f64()
        );
    }
    ended
}

/// Started at the first shutdown signal: ends the process (`_exit`, no handlers: they could wait
/// on the stalled device too) when a device stalls ([`STALL_EXIT`]) or at `grace` +
/// [`SHUTDOWN_EXTRA`]. It keeps a device reading going (`registry.status()`: one outstanding
/// reading per device at most) so that a stall that began before the signal is seen.
fn shutdown_watchdog(grace: Duration, registry: Arc<konyok_runtime::ModelRegistry>) {
    let shutdown_start = std::time::Instant::now();
    let _ = std::thread::Builder::new()
        .name("konyok-shutdown-probe".into())
        .spawn(move || {
            loop {
                let _ = registry.status();
                std::thread::sleep(Duration::from_millis(200));
            }
        });
    let spawned = std::thread::Builder::new()
        .name("konyok-shutdown-watchdog".into())
        .spawn(move || {
            loop {
                if let Some(d) = konyok_backend::device_stall()
                    && d >= STALL_EXIT
                {
                    eprintln!(
                        "konyok: a device has not answered for {:.1} s (stalled): exiting without draining",
                        d.as_secs_f64()
                    );
                    konyok_backend::probe::exit_now(1);
                }
                if shutdown_start.elapsed() >= grace + SHUTDOWN_EXTRA {
                    eprintln!(
                        "konyok: shutdown did not finish in {:.0} s: exiting",
                        shutdown_start.elapsed().as_secs_f64()
                    );
                    leave(&konyok_backend::trials::TRIALS, Duration::from_secs(1));
                    konyok_backend::probe::exit_now(1);
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(%e, "no shutdown watchdog");
    }
}

/// Where the settings of a server come from: a config file, or the models of the command line.
#[derive(Debug)]
pub struct Source {
    /// What errors call it.
    name: String,
    text: String,
    /// The settings were made from the command line.
    from_models: bool,
    /// The context length the command line asks for.
    context: Option<u32>,
}

/// One line that works, for errors about a missing or wrong model.
const EXAMPLE: &str = "konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0";

impl Source {
    pub(crate) fn file(path: &Path) -> Result<Source> {
        let name = path.display().to_string();
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(name.clone(), e))?;
        Ok(Source {
            name,
            text,
            from_models: false,
            context: None,
        })
    }

    /// The settings `models` (refs or paths) stand for: a missing ref is downloaded, and a model
    /// that is alone is loaded at the start. `context` goes into the load options, which every
    /// model reads: the ones the scheduler runs and the ones with a sequence of their own.
    fn models(models: &[String], context: Option<u32>) -> Result<Source> {
        let mut entries: Vec<toml::Table> = Vec::new();
        for model in models {
            if !Path::new(model).exists() && !konyok_pull::looks_like_ref(model) {
                return Err(Error::NotFound(format!(
                    "{model}: no such file, and not a model reference (hf:..., ollama:..., https://...). \
                     Example: {EXAMPLE}"
                )));
            }
            let short = short_name(model)?;
            let taken = |id: &str| {
                entries
                    .iter()
                    .any(|entry| entry.get("id").and_then(toml::Value::as_str) == Some(id))
            };
            let id = std::iter::once(short.clone())
                .chain((2..=models.len()).map(|number| format!("{short}-{number}")))
                .find(|id| !taken(id))
                .unwrap_or(short);
            let mut entry = toml::Table::from_iter([
                ("id".to_string(), id.into()),
                ("path".to_string(), model.as_str().into()),
                ("preload".to_string(), (models.len() == 1).into()),
            ]);
            if let Some(tokens) = context {
                let options = toml::Table::from_iter([("n_ctx".to_string(), tokens.into())]);
                entry.insert("options".to_string(), options.into());
            }
            entries.push(entry);
        }
        let pull = toml::Table::from_iter([("auto_download".to_string(), true.into())]);
        let settings = toml::Table::from_iter([
            ("model".to_string(), entries.into()),
            ("pull".to_string(), pull.into()),
        ]);
        Ok(Source {
            name: "command line".into(),
            text: toml::to_string(&settings).map_err(|e| Error::Internal(e.to_string()))?,
            from_models: true,
            context,
        })
    }

    /// The settings of `konyok serve <models>` or `konyok serve --config <file>`.
    pub fn of(models: &[String], context: Option<u32>, file: Option<&Path>) -> Result<Source> {
        match file {
            Some(path) => Source::file(path),
            None if models.is_empty() => Err(Error::InvalidInput(format!(
                "nothing to serve: name a model or give --config <FILE>. Example: {EXAMPLE}"
            ))),
            None => Source::models(models, context),
        }
    }
}

/// The name requests use for `model`: the repository or file without its folder, ending and
/// `-GGUF`, in lower case.
fn short_name(model: &str) -> Result<String> {
    use konyok_pull::ModelRef;
    let stem = |path: &str| {
        let name = Path::new(path).file_stem()?;
        Some(name.to_string_lossy().into_owned())
    };
    let name = if let Ok(path) = std::fs::canonicalize(model) {
        let name = if path.is_dir() {
            path.file_name()
        } else {
            path.file_stem()
        };
        name.map(|name| name.to_string_lossy().into_owned())
    } else {
        match ModelRef::parse(model)? {
            ModelRef::Hf { repo, .. } => repo.rsplit('/').next().map(str::to_string),
            ModelRef::Url { url, .. } => stem(url.split('?').next().unwrap_or(&url)),
            ModelRef::Ollama { name, tag, .. } if tag == "latest" => Some(name),
            ModelRef::Ollama { name, tag, .. } => Some(format!("{name}-{tag}")),
        }
    };
    let name = name.unwrap_or_default().to_lowercase();
    let name = name.strip_suffix("-gguf").unwrap_or(&name);
    Ok(if name.is_empty() { "model" } else { name }.to_string())
}

/// The context length the model at `path` was trained for, if its files say it.
fn trained_context(path: &Path) -> Option<u64> {
    let source = konyok_loader::open_weights(path).ok()?;
    let facts = source.metadata();
    let gguf = facts
        .str("general.architecture")
        .map(|arch| format!("{arch}.context_length"));
    gguf.into_iter()
        .chain([
            "hf.config.max_position_embeddings".to_string(),
            "hf.config.text_config.max_position_embeddings".to_string(),
        ])
        .find_map(|key| facts.u64(&key).ok())
}

/// Refuses a `--ctx` of `tokens` above what the model was `trained` for.
fn within_trained(id: &str, tokens: u32, trained: Option<u64>) -> Result<()> {
    match trained {
        Some(most) if u64::from(tokens) > most => Err(Error::InvalidInput(format!(
            "--ctx {tokens} is too long: {id} was trained for at most {most} tokens. Use --ctx {most} or less"
        ))),
        _ => Ok(()),
    }
}

/// The device models of the command line run on when none is named: a GPU before the CPU. (`auto`
/// in a config file means something else, [`konyok_runtime::registry::run_spec`].)
fn fastest(present: &[(DeviceSpec, DeviceKind)]) -> Option<&(DeviceSpec, DeviceKind)> {
    present.iter().min_by_key(|(spec, kind)| {
        let rank = match kind {
            DeviceKind::Metal => 0,
            DeviceKind::Cuda => 1,
            DeviceKind::Rocm => 2,
            DeviceKind::Vulkan => 3,
            DeviceKind::Cpu if spec.backend == "cpu" => 4,
            DeviceKind::Cpu => 5,
        };
        (rank, spec.index)
    })
}

/// `named`, else the [`fastest`] device here; on the CPU it says that this is slow.
fn device_or_fastest(named: Option<String>) -> Result<String> {
    if let Some(device) = named {
        return Ok(device);
    }
    let present: Vec<(DeviceSpec, DeviceKind)> = BackendRegistry::all()
        .into_iter()
        .flat_map(|plugin| {
            (0..plugin.device_count()).map(move |index| {
                let backend = plugin.id().to_string();
                (DeviceSpec { backend, index }, plugin.kind())
            })
        })
        .collect();
    let (spec, kind) = fastest(&present)
        .ok_or_else(|| Error::Unsupported("this build has no device to run on".into()))?;
    if *kind == DeviceKind::Cpu {
        eprintln!(
            "warning: this build finds no GPU here. The model runs on the CPU ({spec}), which is slow."
        );
    }
    Ok(spec.to_string())
}

/// What a server of command-line models prints once it listens on `address`.
fn greeting(models: &[ModelEntry], address: SocketAddr) -> String {
    let mut lines: Vec<String> = models
        .iter()
        .map(|model| {
            let context = model.options.n_ctx;
            format!(
                "Serving {} on {}, context {context} tokens (--ctx changes it)",
                model.id, model.device
            )
        })
        .collect();
    lines.push(format!("Address: http://{address}/v1 (OpenAI API)"));
    if let Some(model) = models.first() {
        let body = serde_json::json!({
            "model": model.id,
            "messages": [{ "role": "user", "content": "Hello" }],
        });
        lines.push(format!(
            "Try it:\n  curl http://{address}/v1/chat/completions -H 'Content-Type: application/json' -d '{body}'"
        ));
    }
    lines.join("\n")
}

/// The layers of the engine config: the `[engine]` table of the serve config `source` with its
/// retired keys folded in (`konyok_server::config::engine_table`), the environment, then `flags`
/// (`path=value`). `serve` installs them, `konyok config show | check` report them. A key or a
/// value the file may not have is an error naming the file.
pub(crate) fn layers(source: Option<&Source>, flags: Vec<String>) -> Result<Layers> {
    let mut layers = Layers {
        env: konyok_config::env_layer(),
        cli: flags,
        ..Layers::default()
    };
    if let Some(source) = source {
        let named = |e: Error| {
            let reason = match e {
                Error::InvalidInput(reason) => reason,
                other => other.to_string(),
            };
            Error::InvalidInput(format!("{}: engine config: {reason}", source.name))
        };
        let table = konyok_server::config::engine_table(&source.text).map_err(named)?;
        konyok_config::EngineConfig::from_layers(&Layers {
            file: Some(table.clone()),
            ..Layers::default()
        })
        .map_err(named)?;
        if let Some(mode) = konyok_config::layers::at(&table, "quant.gemm.tops") {
            super::prefill_gemm::parse(mode.as_str().unwrap_or_default()).map_err(named)?;
        }
        layers.command = Some(konyok_server::config::engine_defaults());
        layers.file = Some(table);
    }
    Ok(layers)
}

/// Split the `[pull]` section off the serve config (it is the engine's, not konyok-server's).
fn split_pull(text: &str) -> Result<(String, crate::cmd::pull::PullSection)> {
    let mut t: toml::Table = text
        .parse()
        .map_err(|e| Error::InvalidInput(format!("serve config: {e}")))?;
    let Some(p) = t.remove("pull") else {
        return Ok((text.to_string(), Default::default()));
    };
    let rest = toml::to_string(&t).map_err(|e| Error::Internal(e.to_string()))?;
    Ok((rest, crate::cmd::pull::PullSection::from_value(p)?))
}

/// Any `[[model]]` path that is a model ref (or `[pull] serve_cached`)?
fn needs_pull(cfg: &ServeConfig, section: &crate::cmd::pull::PullSection) -> bool {
    section.serve_cached
        || cfg.registry.models.iter().any(|m| {
            m.upstream.is_none()
                && m.path
                    .to_str()
                    .is_some_and(|s| konyok_pull::looks_like_ref(s) && !m.path.exists())
        })
}

/// Refuse a `[mesh]` section: this build has none.
fn split_mesh(text: &str) -> Result<(String, Option<()>)> {
    let table: toml::Table = text
        .parse()
        .map_err(|e| Error::InvalidInput(format!("serve config: {e}")))?;
    if table.contains_key("mesh") {
        return Err(Error::InvalidInput(
            "serve config: this build has no [mesh] support".into(),
        ));
    }
    Ok((text.to_string(), None))
}

/// The server's part of a serve config, with every section parsed as [`serve`] does; nothing starts.
pub(crate) fn parsed(text: &str) -> Result<ServeConfig> {
    let (text, _) = split_mesh(text)?;
    let (text, _) = split_pull(&text)?;
    ServeConfig::from_toml(&text)
}

/// The listeners of the config (a plain one on `bind` when it names none) with the rules of each.
/// `Err` before anything is loaded when one of them would let strangers in
/// ([`konyok_server::access`]).
fn guarded_listeners(
    settings: &ServeConfig,
    bind: String,
) -> Result<Vec<(ListenerConfig, Access)>> {
    let listeners = if settings.listeners.is_empty() {
        vec![ListenerConfig {
            bind,
            ..ListenerConfig::default()
        }]
    } else {
        settings.listeners.clone()
    };
    listeners
        .into_iter()
        .map(|listener| {
            let access = Access::open(&listener, settings.server.bearer_exempt.clone())?;
            Ok((listener, access))
        })
        .collect()
}

/// The address `--bind` names: `127.0.0.1:8080` when the flag is not given, the given address
/// when the config names no `[[listener]]`, and an error when it names one (the two exclude
/// each other).
fn bind_address(bind: Option<String>, settings: &ServeConfig) -> Result<String> {
    match bind {
        None => Ok("127.0.0.1:8080".to_string()),
        Some(bind) if settings.listeners.is_empty() => Ok(bind),
        Some(_) => Err(Error::InvalidInput(
            "--bind and [[listener]] in the config file exclude each other: use one of them".into(),
        )),
    }
}

/// One INFO line per engine value that a layer above the defaults sets.
fn log_engine_values() {
    for field in konyok_config::get().report() {
        if field.source != "default" {
            let value = field.value.map(|v| v.to_string()).unwrap_or_default();
            tracing::info!(path = field.path, %value, source = field.source, "engine config");
        }
    }
}

/// Runs the server of `source`; the process's engine config is installed from it already
/// ([`layers`]). `device` is for models of the command line.
pub async fn serve(source: Source, bind: Option<String>, device: Option<String>) -> Result<()> {
    eprintln!("{}", konyok_core::ident::banner(Some(crate::GIT_SHA)));
    let (text, mesh) = split_mesh(&source.text)?;
    let (text, pull) = split_pull(&text)?;
    let mut cfg = ServeConfig::from_toml(&text)?;
    cfg.server.spec = konyok_server::config::spec_config(konyok_config::section());
    let listeners = guarded_listeners(&cfg, bind_address(bind, &cfg)?)?;
    log_engine_values();
    if source.from_models {
        let device = device_or_fastest(device)?;
        for model in &mut cfg.registry.models {
            model.device.clone_from(&device);
        }
    }
    for model in &cfg.registry.models {
        if let Some(drafts) = konyok_server::status::device_drafts(model) {
            tracing::info!(model = %model.id, %drafts, "device drafts");
        }
    }
    if needs_pull(&cfg, &pull) {
        let mut registry = cfg.registry.clone();
        cfg.registry = tokio::task::spawn_blocking(move || -> Result<_> {
            let puller = pull.puller()?;
            crate::cmd::pull::apply_to_registry(
                &mut registry,
                &pull,
                &puller,
                &crate::cmd::pull::TermProgress::new(),
            )?;
            Ok(registry)
        })
        .await
        .map_err(|e| Error::Internal(format!("model refs: {e}")))??;
    }
    if let Some(tokens) = source.context {
        for model in &cfg.registry.models {
            within_trained(&model.id, tokens, trained_context(&model.path))?;
        }
    }
    let guard = konyok_memguard::MemGuard::global();
    if let Ok(b) = guard.budget("host") {
        tracing::info!(
            enabled = guard.config().enabled,
            reserve = %b.reserve,
            available = %b.available,
            headroom = %b.headroom,
            ledger = ?guard.config().ledger,
            "memory guard"
        );
    }
    let registry = Arc::new(konyok_runtime::ModelRegistry::new(
        cfg.registry.clone(),
        konyok_runtime::MemoryManager::with_guard(guard),
    )?);
    registry.watch_pressure();
    let _pressure = konyok_memguard::pressure::Monitor::spawn(
        Arc::new(konyok_memguard::pressure::OsPressure::default()),
        Duration::from_millis(500),
        Duration::from_secs(10),
    )?;
    let grace = Duration::from_secs(cfg.server.shutdown_grace_s);
    let save = Duration::from_secs(cfg.server.shutdown_save_seconds);
    let limits = cfg.server.limits.clone().fitted(listeners.len());
    let preload = cfg.server.preload;
    let state = konyok_server::AppState::with_options(registry.clone(), cfg.server.clone())?;
    let reaper = registry.spawn_reaper();
    let sched_task = registry.spawn_scheduler();
    let mut loading = None;
    if preload {
        let reg = registry.clone();
        let state = state.clone();
        let warm = source.from_models;
        loading = Some(tokio::spawn(async move {
            let loaded = tokio::task::spawn_blocking(move || reg.preload()).await;
            for (id, r) in loaded.unwrap_or_default() {
                if let Err(e) = r {
                    tracing::error!(model = %id, %e, "preload failed");
                    continue;
                }
                tracing::info!(model = %id, "preloaded");
                if warm {
                    konyok_server::openai::warm_up(&state, &id).await;
                    eprintln!("{id} is ready.");
                }
            }
        }));
    }
    let (sd_tx, sd_rx) = tokio::sync::watch::channel(false);
    let _ = mesh;
    let mut servers = tokio::task::JoinSet::new();
    for (listener, access) in listeners {
        let bound = konyok_server::tls::bind(&listener)
            .await?
            .with_limits(limits.clone());
        tracing::info!(
            addr = %bound.addr,
            tls = listener.tls.is_some(),
            mtls = listener.tls.as_ref().is_some_and(|t| t.client_ca.is_some()),
            bearer = listener.bearer_file.is_some(),
            "konyok serving"
        );
        if listener.insecure_open != Exposure::Closed && !bound.addr.ip().is_loopback() {
            tracing::warn!(
                addr = %bound.addr,
                insecure_open = ?listener.insecure_open,
                "anyone who reaches this address may use it"
            );
        }
        if source.from_models {
            eprintln!("{}", greeting(&cfg.registry.models, bound.addr));
        }
        let router = with_access(konyok_server::router(state.clone()), access);
        servers.spawn(konyok_server::tls::serve(
            bound,
            router,
            sd_rx.clone(),
            grace,
        ));
    }
    tokio::select! {
        _ = shutdown_signal() => tracing::info!("shutting down"),
        Some(r) = servers.join_next() => {
            tracing::error!(?r, "a listener stopped");
        }
    }
    konyok_backend::trials::TRIALS.stop();
    shutdown_watchdog(grace + save, registry.clone());
    tokio::spawn(async {
        shutdown_signal().await;
        eprintln!("konyok: second signal: exiting now");
        leave(&konyok_backend::trials::TRIALS, Duration::from_secs(1));
        konyok_backend::probe::exit_now(130);
    });
    let _ = sd_tx.send(true);
    while let Some(r) = servers.join_next().await {
        if let Ok(Err(e)) = r {
            tracing::warn!(%e, "listener shutdown");
        }
    }
    reaper.abort();
    if let Some(task) = loading {
        task.abort();
    }
    if let Some(t) = sched_task {
        t.abort();
    }
    let engine = state.engine.clone();
    tokio::task::spawn_blocking(move || {
        konyok_runtime::supervise::leaving_peers(move || {
            engine.shutdown();
            let stopped = registry.shutdown();
            if !stopped.is_empty() {
                tracing::info!(?stopped, "models unloaded at shutdown");
            }
            drop(state);
            drop(registry);
        })
    })
    .await
    .map_err(|e| Error::Internal(format!("shutdown task: {e}")))?;
    tracing::info!("stopped");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leave_waits_for_a_candidate() {
        let trials = konyok_backend::trials::Trials::new();
        let trial = trials.begin().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                drop(trial);
            });
            assert!(leave(&trials, Duration::from_secs(5)));
        });
        assert!(trials.begin().is_none());
    }

    #[test]
    fn leave_gives_up_on_a_hanging_candidate() {
        let trials = konyok_backend::trials::Trials::new();
        let _hangs = trials.begin().unwrap();
        let started = std::time::Instant::now();
        assert!(!leave(&trials, Duration::from_millis(50)));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn the_pull_section_is_split_off() {
        let (rest, pull) = split_pull(
            "[[model]]\nid = \"q\"\npath = \"hf:o/r:Q4_K_M\"\n[server]\npreload = false\n[pull]\nauto_download = true\n",
        )
        .unwrap();
        assert!(pull.auto_download);
        assert!(!rest.contains("pull"), "{rest}");
        let cfg = ServeConfig::from_toml(&rest).unwrap();
        assert!(needs_pull(&cfg, &pull));
        let (_, none) = split_pull("[server]\npreload = false\n").unwrap();
        assert_eq!(none, Default::default());
        let plain =
            ServeConfig::from_toml("[[model]]\nid = \"a\"\npath = \"/m/a.gguf\"\n").unwrap();
        assert!(!needs_pull(&plain, &none));
        assert!(split_pull("[pull]\nbogus = 1\n").is_err());
    }

    #[test]
    fn an_open_address_is_refused_unless_the_owner_says_so() {
        let plain = ServeConfig::from_toml("[server]\npreload = false\n").unwrap();
        assert!(guarded_listeners(&plain, "127.0.0.1:0".into()).is_ok());
        assert!(guarded_listeners(&plain, "[::1]:0".into()).is_ok());
        for bind in ["0.0.0.0:0", "[::]:0", "192.0.2.5:0"] {
            let refusal = guarded_listeners(&plain, bind.into())
                .unwrap_err()
                .to_string();
            assert!(refusal.contains("insecure_open"), "{refusal}");
            assert!(refusal.contains("bearer_file"), "{refusal}");
            for word in ["api", "all"] {
                let text = format!("[[listener]]\nbind = \"{bind}\"\ninsecure_open = \"{word}\"\n");
                let said = ServeConfig::from_toml(&text).unwrap();
                assert!(guarded_listeners(&said, String::new()).is_ok(), "{bind}");
            }
        }
    }

    fn words(models: &[&str]) -> Vec<String> {
        models.iter().map(|model| model.to_string()).collect()
    }

    fn device(backend: &str, index: usize, kind: DeviceKind) -> (DeviceSpec, DeviceKind) {
        let backend = backend.to_string();
        (DeviceSpec { backend, index }, kind)
    }

    #[test]
    fn models_of_the_command_line_become_settings() {
        let one = Source::of(&words(&["hf:Qwen/Qwen3-0.6B-GGUF:Q8_0"]), None, None).unwrap();
        let (text, pull) = split_pull(&one.text).unwrap();
        assert!(one.from_models && pull.auto_download);
        let models = ServeConfig::from_toml(&text).unwrap().registry.models;
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "qwen3-0.6b");
        assert_eq!(
            models[0].path.to_str(),
            Some("hf:Qwen/Qwen3-0.6B-GGUF:Q8_0")
        );
        assert!(models[0].preload);

        let refs = ["hf:o/a-GGUF:Q8_0", "hf:o/a-GGUF:Q4_K_M", "ollama:b:1b"];
        let several = Source::of(&words(&refs), None, None).unwrap();
        let (text, _) = split_pull(&several.text).unwrap();
        let models = ServeConfig::from_toml(&text).unwrap().registry.models;
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
        assert_eq!(ids, ["a", "a-2", "b-1b"]);
        assert!(models.iter().all(|model| !model.preload));
    }

    /// The scheduler's limit and the load options, from which a model with a sequence of its own
    /// (Qwen4 on Metal) takes its context, say the same.
    #[test]
    fn the_context_length_reaches_both_kinds_of_models() {
        for (context, tokens) in [(Some(32768), 32768), (None, 4096)] {
            let source = Source::of(&words(&["hf:o/a:Q8_0", "hf:o/b:Q8_0"]), context, None);
            let settings = parsed(&source.unwrap().text).unwrap();
            for model in &settings.registry.models {
                assert_eq!(model.options.n_ctx, tokens);
                let scheduler = settings
                    .server
                    .scheduler_for(&model.id, model.options.n_ctx);
                assert_eq!(scheduler.n_ctx, tokens);
            }
            let said = greeting(&settings.registry.models, ([127, 0, 0, 1], 1).into());
            assert!(said.contains(&format!("context {tokens} tokens")), "{said}");
        }
    }

    #[test]
    fn a_context_beyond_the_training_is_refused() {
        assert!(within_trained("tiny", 2048, Some(2048)).is_ok());
        assert!(within_trained("tiny", 2049, None).is_ok());
        let refusal = within_trained("tiny", 2049, Some(2048)).unwrap_err();
        let refusal = refusal.to_string();
        assert!(refusal.contains("trained for at most 2048"), "{refusal}");
    }

    #[test]
    fn a_missing_or_unknown_model_is_answered_with_an_example() {
        let nothing = Source::of(&[], None, None).unwrap_err().to_string();
        assert!(nothing.contains(EXAMPLE), "{nothing}");
        let unknown = Source::of(&words(&["Qwen/Qwen3-0.6B-GGUF"]), None, None)
            .unwrap_err()
            .to_string();
        assert!(unknown.contains(EXAMPLE), "{unknown}");
    }

    #[test]
    fn names_are_short() {
        let named = [
            ("https://host/dir/Tiny-Q8_0.gguf?download=true", "tiny-q8_0"),
            ("ollama:small", "small"),
            ("hf:org/Plain", "plain"),
        ];
        for (model, name) in named {
            assert_eq!(short_name(model).unwrap(), name, "{model}");
        }
        let dir = std::env::temp_dir().join(format!("konyok-names-{}", std::process::id()));
        let snapshot = dir.join("Model-1.5B");
        std::fs::create_dir_all(&snapshot).unwrap();
        let file = dir.join("My-Model.gguf");
        std::fs::write(&file, "").unwrap();
        let short = |path: &Path| short_name(path.to_str().unwrap()).unwrap();
        let names = [short(&snapshot), short(&file)];
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(names, ["model-1.5b", "my-model"]);
    }

    #[test]
    fn a_gpu_goes_before_the_cpu() {
        let cpu = device("cpu", 0, DeviceKind::Cpu);
        let flex = device("flex", 0, DeviceKind::Cpu);
        let other = device("vulkan", 0, DeviceKind::Vulkan);
        let cuda = [
            device("cuda", 1, DeviceKind::Cuda),
            device("cuda", 0, DeviceKind::Cuda),
        ];
        let metal = device("metal", 0, DeviceKind::Metal);
        let mut present = vec![flex.clone()];
        assert_eq!(fastest(&present), Some(&flex));
        present.push(cpu.clone());
        assert_eq!(fastest(&present), Some(&cpu));
        present.push(other.clone());
        assert_eq!(fastest(&present), Some(&other));
        present.extend(cuda.clone());
        assert_eq!(fastest(&present), Some(&cuda[1]));
        assert_eq!(fastest(&[cpu, flex, metal.clone()]), Some(&metal));
        assert_eq!(fastest(&[]), None);
    }
}
