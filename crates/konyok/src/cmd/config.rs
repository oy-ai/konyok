// SPDX-License-Identifier: Apache-2.0

//! `konyok config ...`: show, document and check the engine config (
//! §3.3, tasks 6K07, 6S05). Module root (contract: arguments and dispatch).
#![allow(clippy::print_stdout, reason = "the CLI's output channel")]

use clap::{Args, Subcommand};
use konyok_config::{EngineConfig, toml};
use konyok_core::{Error, Result};
use std::path::PathBuf;

/// The arguments every `config` subcommand takes (each uses the ones it documents).
#[derive(Debug, Clone, Default, Args)]
pub struct ConfigArgs {
    /// A serve config whose `[engine]` table is the file layer.
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// `check`: print the new keys for an old serve config.
    #[arg(long)]
    pub migrate: bool,
    /// The `--engine` layer (set by `main`).
    #[arg(skip)]
    pub cli: Vec<String>,
}

#[derive(Debug, Subcommand)]
pub enum ConfigCmd {
    /// Print the effective config and the layer each value came from.
    Show(ConfigArgs),
    /// Print the config reference (markdown).
    Doc(ConfigArgs),
    /// Validate a serve config, its listeners included, and the environment; prints each model's
    /// device and memory pool.
    Check(ConfigArgs),
}

pub fn run(cmd: &ConfigCmd) -> Result<()> {
    match cmd {
        ConfigCmd::Show(a) => show(a),
        ConfigCmd::Doc(a) => doc(a),
        ConfigCmd::Check(a) => check(a),
    }
}

/// Print every field as `path value layer`: with `--config` the values a server of that file has
/// in this environment ([`EngineConfig::report`], as its `/status`). The layer is `default`,
/// `command` (a default of `serve`), `file`, the legacy name, `env` or `cli`.
pub fn show(args: &ConfigArgs) -> Result<()> {
    for field in effective(args)?.report() {
        let value = field.value.map_or("-".into(), |v| v.to_string());
        println!("{} {value} {}", field.path, field.source);
    }
    Ok(())
}

/// The engine config `konyok serve --config` would install.
fn effective(args: &ConfigArgs) -> Result<EngineConfig> {
    let file = args
        .config
        .as_deref()
        .map(super::serve::Source::file)
        .transpose()?;
    let layers = super::serve::layers(file.as_ref(), args.cli.clone())?;
    EngineConfig::from_layers(&layers)
}

pub fn doc(_: &ConfigArgs) -> Result<()> {
    print!(
        "{}",
        konyok_config::doc::markdown(&konyok_config::all_fields())
    );
    Ok(())
}

pub fn check(args: &ConfigArgs) -> Result<()> {
    if args.migrate {
        let path = args.config.as_ref().ok_or_else(|| {
            Error::InvalidInput("config check --migrate needs --config <serve.toml>".into())
        })?;
        let text =
            std::fs::read_to_string(path).map_err(|e| Error::io(path.display().to_string(), e))?;
        let t: toml::Table = toml::from_str(&text)
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", path.display())))?;
        print!("{}", migrate(&t));
        return Ok(());
    }
    effective(args)?;
    let Some(path) = &args.config else {
        return Ok(());
    };
    let text =
        std::fs::read_to_string(path).map_err(|e| Error::io(path.display().to_string(), e))?;
    let served = super::serve::parsed(&text)?;
    for listener in &served.listeners {
        listener.check()?;
    }
    let mut refused = Vec::new();
    for row in &served.registry.models {
        match placement(row) {
            Ok((device, pool)) => println!("{} device {device} pool {pool}", row.id),
            Err(error) => refused.push(format!("model {:?}: {error}", row.id)),
        }
    }
    if refused.is_empty() {
        return Ok(());
    }
    Err(Error::InvalidInput(refused.join("; ")))
}

/// Where a model row runs and the pool it reserves from; `external` when another process serves it.
fn placement(row: &konyok_runtime::ModelEntry) -> Result<(String, konyok_runtime::PoolId)> {
    let pool = konyok_runtime::entry_pool(row)?;
    if row.upstream.is_some() {
        return Ok(("external".into(), pool));
    }
    let device = konyok_runtime::run_spec(&row.device.parse()?)?;
    Ok((device.to_string(), pool))
}

/// 6S05. The new keys for the retired ones of an old serve config, as a TOML snippet (comments
/// name the old key): `[metal] precision` → `[engine] numerics` (`half` is `fast`, as 6K09
/// folds it) and `[engine.quant.gemm] tops`, `[metal] prefill_gemm` → the latter;
/// `[server.scheduler] speculative*` → `[engine.spec]`; per `[[model]]`,
/// `options.extra` `mmproj`, `image_max_tokens` (E8) and `mtp`, `dspark`, `drafter`,
/// `draft_max` (E7: `spec`; a draft source is the `mdf` patch `attach.draft.src` / `attach.mtp.src`
/// = `{ path }`, `mtp = false` the patch `attach.mtp = false` with `spec.mode` unchanged).
fn migrate(t: &toml::Table) -> String {
    use std::fmt::Write as _;
    let tbl = |v: Option<&toml::Value>| v.and_then(toml::Value::as_table).cloned();
    let mut o = String::new();
    let metal = tbl(t.get("metal")).unwrap_or_default();
    if let Some(p) = metal.get("precision") {
        let (n, mode) = match p.as_str() {
            Some("exact") => ("exact", "hilo"),
            Some("half") => ("fast", "half"),
            _ => ("fast", "int8"),
        };
        let _ = writeln!(
            o,
            "[engine]\nnumerics = \"{n}\"  # [metal] precision = {p}\n\n\
             [engine.quant.gemm]\ntops = \"{mode}\"  # [metal] precision = {p}"
        );
    } else if let Some(mode) = metal.get("prefill_gemm") {
        let _ = writeln!(
            o,
            "[engine.quant.gemm]\ntops = {mode}  # [metal] prefill_gemm"
        );
    }
    let sch = tbl(t.get("server").and_then(|s| s.get("scheduler"))).unwrap_or_default();
    let mut spec = String::new();
    if let Some(on) = sch.get("speculative") {
        let mode = if on.as_bool().unwrap_or(true) {
            "ngram"
        } else {
            "off"
        };
        let _ = writeln!(
            spec,
            "mode = \"{mode}\"  # [server.scheduler] speculative = {on}"
        );
    }
    for (old, new) in [
        ("speculative_max_draft", "n_max"),
        ("speculative_min_accept", "min_accept"),
        ("speculative_window", "window"),
        ("speculative_retry_after", "retry_after"),
    ] {
        if let Some(v) = sch.get(old) {
            let _ = writeln!(spec, "{new} = {v}  # [server.scheduler] {old}");
        }
    }
    if !spec.is_empty() {
        let _ = write!(
            o,
            "{}[engine.spec]\n{spec}",
            if o.is_empty() { "" } else { "\n" }
        );
    }
    let models = t
        .get("model")
        .and_then(toml::Value::as_array)
        .cloned()
        .unwrap_or_default();
    for m in &models {
        let extra = tbl(m.get("options").and_then(|x| x.get("extra"))).unwrap_or_default();
        let mut keys = String::new();
        if let Some(v) = extra.get("mmproj") {
            let to = if v.as_bool() == Some(false) {
                "attach.vision = false".to_string()
            } else {
                format!("attach.vision.src = {{ path = {v} }}")
            };
            let _ = writeln!(keys, "mmproj = {v}  # options.extra.mmproj; becomes {to}");
        }
        if let Some(v) = extra.get("image_max_tokens") {
            let _ = writeln!(
                keys,
                "image_max_tokens = {v}  # options.extra.image_max_tokens; becomes attach.vision.opts.max_tokens"
            );
        }
        let (mut mode, mut patches) = (None, Vec::new());
        for k in ["dspark", "drafter"] {
            if let Some(v) = extra.get(k) {
                mode = Some("drafter");
                if v.is_str() {
                    patches.push(format!("\"attach.draft.src\" = {{ path = {v} }}"));
                }
            }
        }
        match extra.get("mtp") {
            Some(toml::Value::Boolean(false)) => patches.push("\"attach.mtp\" = false".into()),
            Some(v) => {
                mode = mode.or(Some("mtp"));
                if v.is_str() {
                    patches.push(format!("\"attach.mtp.src\" = {{ path = {v} }}"));
                }
            }
            None => {}
        }
        let n_max = extra.get("draft_max");
        if mode.is_some() || n_max.is_some() {
            let mut parts = vec![];
            if let Some(md) = mode {
                parts.push(format!("mode = \"{md}\""));
            }
            if let Some(n) = n_max {
                parts.push(format!("n_max = {n}"));
            }
            let _ = writeln!(
                keys,
                "spec = {{ {} }}  # options.extra dspark / drafter / mtp / draft_max",
                parts.join(", ")
            );
        }
        if !patches.is_empty() {
            let _ = writeln!(
                keys,
                "mdf = {{ set = {{ {} }} }}  # the attachments' sources",
                patches.join(", ")
            );
        }
        if !keys.is_empty() {
            let id = m
                .get("id")
                .map_or_else(|| "\"?\"".to_string(), ToString::to_string);
            let _ = write!(
                o,
                "{}[[model]]\nid = {id}\n{keys}",
                if o.is_empty() { "" } else { "\n" }
            );
        }
    }
    if o.is_empty() {
        o.push_str("# nothing to migrate\n");
    }
    o
}
