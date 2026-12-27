// SPDX-License-Identifier: Apache-2.0

//! M1-32 (H). `konyok mdf explain --model <gguf> [--mdf <file>] [--mdf-set p=v]...`.

use super::MdfArgs;
use konyok_core::{Error, Result};
use konyok_mdf::resolved::{EmbeddedPolicy, Origin, Val};
use konyok_mdf::schema::Patch;
use konyok_mdf::{Limits, Node};
use konyok_plan::lock::{ClassLock, Header, Lock};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// M1-32. Choose the MDF ([`konyok_mdf::layering::select`]) from: `--mdf <file>`, else the sidecar
/// `<model path>.mdf.yaml` (the model's file name + `.mdf.yaml`, same directory), as the sidecar
/// layer; the embedded MDF ([`konyok_mdf::embed::read`]); the built-in whose `match` accepts the
/// model (`konyok_mdf::MdfRegistry`; the first in id order; policy `PreferRev`). Then resolve as
/// `check --model` does, with overrides from `KONYOK_MDF_SET` (layer `env`) and `--mdf-set`
/// (layer `cli`; `spec.*` is settable even when the MDF has no `spec` section), and print one JSON
/// object:
/// `{"id", "rev", "origin": "builtin" | "embedded" | "sidecar", "trusted", "sha256",
///   "overrides": [{"path", "value", "layer": "env" | "cli"}], "quirks": [ids]}`.
/// 5Y02: the model resolves through `konyok_exec::open::resolve` (quirks.d of the model's directory
/// and `$KONYOK_MDF_DIR`, attachments, a `*.mdf.yaml` compose file as `--model`), and the object
/// gains `"attach": [{"id", "kind", "src", "mdf", "taps", "opts"}]`, `"quirks_d": [file names
/// with a quirk for this MDF]` and `"seams": [{"from", "to", "have", "want"}]` (compose only).
/// `--plan` (W2-21) adds `"plan"`: the tiling per call class ([`super::trace::plan`]);
/// `--lock <file>` implies `--plan` and checks the plan against the file. 6P06: `--plan` also
/// adds `"locked"` (the id of the lock the plan was checked against, see [`lock_of`], else
/// `null`); `--lock-out <file>` implies `--plan` and writes the plan as a `plan.lock` v1
/// ([`write_lock`]). `--model` missing → `InvalidInput`. No MDF at all → the `NotFound` of
/// `select`.
pub fn explain(args: &MdfArgs) -> Result<()> {
    let Some(model) = args.model.as_deref() else {
        return Err(Error::InvalidInput("explain needs --model <gguf>".into()));
    };
    let lim = Limits::DEFAULT;
    let source = konyok_loader::open_weights(model)?;
    let meta = source.metadata();
    let read = |p: &Path| {
        std::fs::read_to_string(p).map_err(|source| Error::Io {
            context: p.display().to_string(),
            source,
        })
    };
    let side_path = match args.mdf.as_deref() {
        Some(f) => Some(f.to_path_buf()),
        None => {
            let mut name = model.as_os_str().to_owned();
            name.push(".mdf.yaml");
            Some(PathBuf::from(name)).filter(|p| p.is_file())
        }
    };
    let sidecar = match &side_path {
        Some(p) if source.format() != "mdf" => Some(read(p)?),
        _ => None,
    };
    let chosen = match source.metadata().get(konyok_mdf::embed::KEY) {
        Some(konyok_loader::MetaValue::Str(y)) if source.format() == "mdf" => {
            konyok_mdf::resolved::Chosen {
                yaml: y.clone(),
                origin: Origin::Sidecar,
                trusted: true,
            }
        }
        _ => konyok_mdf::layering::choose(
            meta,
            sidecar.as_deref(),
            None,
            EmbeddedPolicy::PreferRev,
            &lim,
        )?,
    };

    let env = konyok_config::section::<konyok_config::fixed::MdfCfg>()
        .set
        .clone();
    let mut patches = konyok_mdf::layering::overrides(None, env.as_deref(), &[], &lim)?;
    let n_env = patches.len();
    patches.extend(konyok_mdf::layering::overrides(
        None,
        None,
        &args.mdf_set,
        &lim,
    )?);
    let overrides: Vec<_> = patches
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let layer = if i < n_env { "env" } else { "cli" };
            match p {
                Patch::Set { path, to } => json!({"path": path, "value": to, "layer": layer}),
                other => json!({"path": null, "value": format!("{other:?}"), "layer": layer}),
            }
        })
        .collect();

    let doc = konyok_mdf::yaml::parse(&chosen.yaml, &lim)?;
    let sets_spec = patches
        .iter()
        .any(|p| matches!(p, Patch::Set { path, .. } if path.starts_with("spec.")));
    if sets_spec && doc.get("spec").is_none() && !konyok_mdf::compose::is_compose(&doc) {
        let open = Patch::Set {
            path: "spec".into(),
            to: Node::Map(Vec::new()),
        };
        patches.insert(0, open);
    }
    let mdf_dir = konyok_config::section::<konyok_config::fixed::MdfCfg>()
        .dir
        .clone();
    let dirs = konyok_exec::open::Dirs {
        mdf_dir: mdf_dir.clone(),
        sidecar: side_path.filter(|_| source.format() != "mdf"),
        embedded: EmbeddedPolicy::PreferRev,
    };
    let refs = |r: &str| crate::cmd::pull::which(r, &crate::cmd::pull::CacheArgs::default());
    let ti = konyok_mdf::tensors::index(&*source)?;
    let src: Arc<dyn konyok_loader::source::WeightSource> = Arc::from(source);
    let (o, _) = konyok_exec::open::resolve(src, &dirs, &patches, &refs, &lim)?;
    let r = &o.r;
    let origin = match o.origin {
        Origin::Builtin => "builtin",
        Origin::Embedded => "embedded",
        Origin::Sidecar => "sidecar",
    };
    let attach: Vec<_> = o
        .attach
        .iter()
        .map(|a| {
            let opts: serde_json::Map<String, serde_json::Value> =
                a.opts.iter().map(|(k, v)| (k.clone(), val(v))).collect();
            json!({
                "id": a.id, "kind": format!("{:?}", a.kind).to_lowercase(), "src": a.src,
                "mdf": a.part.as_ref().map(|p| p.id.clone()), "taps": a.taps, "opts": opts,
            })
        })
        .collect();
    let mut out = json!({
        "id": r.id, "rev": r.rev, "origin": origin, "trusted": o.trusted,
        "sha256": r.sha256, "overrides": overrides, "quirks": r.applied,
        "attach": attach, "quirks_d": quirk_files(model, mdf_dir.as_deref(), &r.id, &lim)?,
        "seams": o.composed.as_ref().map(super::typed_seams).transpose()?.unwrap_or_default(),
    });
    if args.plan || args.lock.is_some() || args.lock_out.is_some() {
        let (lock, locked) = lock_of(r, args.lock.as_deref())?;
        let plan = super::trace::plan(r, &ti, lock.as_ref())?;
        if let Some(f) = &args.lock_out {
            write_lock(f, r, &plan)?;
        }
        out["plan"] = plan;
        out["locked"] = locked.map_or(serde_json::Value::Null, serde_json::Value::String);
    }
    println!("{out}");
    Ok(())
}

/// The `quirks.d` files (the model's directory, then `mdf_dir`) with a quirk for MDF `id`.
fn quirk_files(
    model: &Path,
    mdf_dir: Option<&Path>,
    id: &str,
    lim: &Limits,
) -> Result<Vec<String>> {
    let home = match model.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let mut files = konyok_mdf::quirks_d::read_dir(&home.join("quirks.d"), lim)?;
    if let Some(d) = mdf_dir {
        files.extend(konyok_mdf::quirks_d::read_dir(&d.join("quirks.d"), lim)?);
    }
    let mut out = Vec::new();
    for f in files {
        let mut scratch = Node::Map(Vec::new());
        if konyok_mdf::quirks_d::append(&mut scratch, std::slice::from_ref(&f), id, lim)? > 0 {
            out.push(f.0);
        }
    }
    Ok(out)
}

/// An attachment opt as JSON.
fn val(v: &Val) -> serde_json::Value {
    match v {
        Val::Int(i) => json!(i),
        Val::Float(f) => json!(f),
        Val::Bool(b) => json!(b),
        Val::Str(s) => json!(s),
        Val::List(l) => serde_json::Value::Array(l.iter().map(val).collect()),
    }
}

/// The device class of the locks `explain` reads and writes: its planner tiles for the host
/// backend (`Backend::Burn`, [`super::trace::plan`]), the class `cpu` of `models/locks/`.
const DEVICE: &str = "cpu";

/// 6P06. The lock the plan is checked against, with its id: `--lock <file>`, else the engine
/// config's `kernels.lock`: `off` = none; `auto` = the built-in lock of `r` for [`DEVICE`]
/// (`konyok_exec::lock::pick`, id `<mdf id>.<device class>`); anything else = a file. A file's id is
/// its name without the `.lock` extension.
fn lock_of(r: &konyok_mdf::Resolved, cli: Option<&Path>) -> Result<(Option<Lock>, Option<String>)> {
    let cfg = konyok_config::section::<konyok_config::fixed::Kernels>()
        .lock
        .as_str();
    let file = match (cli, cfg) {
        (Some(f), _) => f.to_path_buf(),
        (None, "off") => return Ok((None, None)),
        (None, "auto") => {
            let l = konyok_exec::lock::pick(r, DEVICE)?;
            let id = l.as_ref().map(|_| format!("{}.{DEVICE}", r.id));
            return Ok((l, id));
        }
        (None, f) => PathBuf::from(f),
    };
    let text =
        std::fs::read_to_string(&file).map_err(|e| Error::io(file.display().to_string(), e))?;
    let l = konyok_plan::lock::parse(&text)
        .map_err(|e| Error::InvalidInput(format!("{}: {e}", file.display())))?;
    let id = file
        .file_name()
        .map(|n| n.to_string_lossy())
        .map(|n| n.strip_suffix(".lock").unwrap_or(&n).to_string());
    Ok((Some(l), id))
}

/// 6P06. `--lock-out`: `plan` (the classes of [`super::trace::plan`]) as a `plan.lock` v1 with the
/// header `engine <konyok version>`, `mdf <id> <sha256>`, `device` [`DEVICE`], `config <the
/// installed engine config's sha256>`; per class its step lines, no knob lines.
fn write_lock(f: &Path, r: &konyok_mdf::Resolved, plan: &serde_json::Value) -> Result<()> {
    let bad = || Error::Internal("explain: plan without class / lock".into());
    let classes = plan
        .as_array()
        .ok_or_else(bad)?
        .iter()
        .map(|c| {
            Ok(ClassLock {
                class: c["class"].as_str().ok_or_else(bad)?.to_string(),
                steps: c["lock"].as_str().ok_or_else(bad)?.to_string(),
                knobs: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let l = Lock {
        header: Header {
            engine: env!("CARGO_PKG_VERSION").to_string(),
            mdf: (r.id.clone(), r.sha256.clone()),
            device: DEVICE.to_string(),
            config: konyok_config::get().sha256.clone(),
        },
        classes,
    };
    std::fs::write(f, konyok_plan::lock::render(&l))
        .map_err(|e| Error::io(f.display().to_string(), e))
}
