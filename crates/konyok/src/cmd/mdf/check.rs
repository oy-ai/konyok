// SPDX-License-Identifier: Apache-2.0

//! M1-31 (H). `konyok mdf check <file> [--model <gguf>] [--mdf-set p=v]... [--strict]
//! [--types]`. `--types` (D3, for Y01–Y04): the resolved graph typed by `konyok_ir::build`.
//! 5E09: a compose document resolves through `konyok_exec::open::resolve` and prints its seams.

use super::MdfArgs;
use konyok_core::{Error, Result};
use konyok_mdf::Limits;
use konyok_mdf::resolved::{SourceIx, Sources};
use konyok_mdf::schema::Family;
use serde_json::json;
use std::collections::BTreeSet;

/// M1-31.
/// * `args.file` is required (missing → `InvalidInput`); read it, [`konyok_mdf::yaml::parse`],
///   then [`konyok_mdf::schema::from_node`].
/// * Without `--model`: print `{"ok": true, "id", "rev"}` (JSON, one line) to stdout.
/// * With `--model`: open the GGUF (`konyok_loader::open_weights`), index its tensors
///   ([`konyok_mdf::tensors::index`]), take overrides from `KONYOK_MDF_SET` and `--mdf-set`
///   ([`konyok_mdf::layering::overrides`]), [`konyok_mdf::resolve::resolve`] with `main` = the model, and
///   print `{"ok": true, "id", "rev", "sha256", "layers": <kinds count>, "nodes": <n>,
///   "weights": <n>, "applied": [quirk ids]}`.
/// * `--strict` (needs `--model`): every tensor of the model must be bound by some weight
///   (`BoundWeight::file`, or a `concat` / `scale` part of its `via`); else an error listing
///   the unbound names.
/// * `--model` may also be a header fixture (`*.json`, `konyok_loader::header::from_json`).
/// * `--host` (a GGUF or header fixture): the source `host` of an attached part (D9), as
///   `konyok_mdf::attach::resolve` gives it; `--strict` still counts the model's tensors only. A
///   `family: vision` part (CFIX2): the host's MDF (the built-in its `match` picks) binds some of
///   this file's tensors itself (`src: attach.<id>`, `inject`'s marker rows), so `--strict`
///   counts the weights of the host resolved with this file as each attachment that names this
///   MDF as bound too.
/// * `--types` (needs `--model`): `konyok_ir::build::{types, weights_in, states}` on the resolved graph;
///   the output gains `"typed": <nodes>`.
/// * A compose document (5E09; `--model` is not used): see [`composed`].
///
/// Errors propagate (the binary prints them to stderr and exits non-zero).
pub fn check(args: &MdfArgs) -> Result<()> {
    let file = args
        .file
        .as_deref()
        .ok_or_else(|| Error::InvalidInput("check needs an MDF file".into()))?;
    let text =
        std::fs::read_to_string(file).map_err(|e| Error::io(file.display().to_string(), e))?;
    let lim = Limits::DEFAULT;
    let doc = konyok_mdf::yaml::parse(&text, &lim)?;
    let mdf = konyok_mdf::schema::from_node(&doc)?;
    if konyok_mdf::compose::is_compose(&doc) {
        return composed(file, args, &lim);
    }
    if (args.strict || args.types || args.weights) && args.model.is_none() {
        return Err(Error::InvalidInput(
            "--strict, --types and --weights need --model <gguf>".into(),
        ));
    }

    let Some(model) = args.model.as_deref() else {
        let out = json!({"ok": true, "id": mdf.id, "rev": mdf.rev.unwrap_or(0)});
        println!("{out}");
        return Ok(());
    };

    let open = |model: &std::path::Path| -> Result<Box<dyn konyok_loader::source::WeightSource>> {
        if model.extension().is_some_and(|e| e == "json") {
            let text = std::fs::read_to_string(model)
                .map_err(|e| Error::io(model.display().to_string(), e))?;
            Ok(Box::new(konyok_loader::header::from_json(&text)?))
        } else {
            konyok_loader::open_weights(model)
        }
    };
    let src = open(model)?;
    let index = konyok_mdf::tensors::index(src.as_ref())?;
    let env = konyok_config::section::<konyok_config::fixed::MdfCfg>()
        .set
        .clone();
    let over = konyok_mdf::layering::overrides(None, env.as_deref(), &args.mdf_set, &lim)?;
    let mut srcs = Sources::main(src.metadata().clone(), index.clone());
    if let Some(h) = args.host.as_deref() {
        let host = open(h)?;
        let ti = konyok_mdf::tensors::index(host.as_ref())?;
        let ix = konyok_mdf::resolved::SourceIx {
            meta: host.metadata().clone(),
            ti,
        };
        srcs.0.insert("host".into(), ix);
    }
    let resolved = konyok_mdf::resolve::resolve(doc, &srcs, &over, &lim)?;

    if args.strict {
        let mut bound: BTreeSet<String> = BTreeSet::new();
        let (host, part) = (srcs.0.get("host"), srcs.0.get("main"));
        if let (Family::Vision, Some(h), Some(p)) = (resolved.family, host, part) {
            bound.extend(lent(&resolved.id, h, p, &lim)?);
        }
        for w in resolved.weights.iter().filter(|w| w.src == "main") {
            bound.extend(w.file.clone());
            if w.file.is_some() {
                parts(&w.via, &mut bound);
            }
        }
        let unbound: Vec<&str> = index
            .0
            .keys()
            .map(String::as_str)
            .filter(|n| !bound.contains(*n))
            .collect();
        if !unbound.is_empty() {
            return Err(Error::InvalidInput(format!(
                "tensors bound by no weight: {}",
                unbound.join(", ")
            )));
        }
    }

    let typed = if args.types {
        konyok_core::link_plugins!(konyok_bricks);
        let mut g = konyok_ir::build::types(&resolved)?;
        konyok_ir::build::weights_in(&mut g, &resolved, &index)?;
        konyok_ir::build::states(&mut g)?;
        Some(g.nodes.len())
    } else {
        None
    };
    let mut out = json!({
        "ok": true,
        "id": resolved.id,
        "rev": resolved.rev,
        "sha256": resolved.sha256,
        "layers": resolved.kinds.len(),
        "nodes": resolved.nodes.len(),
        "weights": resolved.weights.len(),
        "applied": resolved.applied,
    });
    if let Some(n) = typed {
        out["typed"] = json!(n);
    }
    if args.weights {
        let (bound, copy) = bound(&resolved.weights, src.as_ref())?;
        out["bound"] = bound;
        out["copy_bytes"] = json!(copy);
    }
    println!("{out}");
    Ok(())
}

/// 5E09 `--weights`: one entry per bound weight with a file (`site`, `src`, `file`, `ty` = the
/// type after its `via` chain as `<format>[dims]`, `copy` = the chain copies bytes, `view` = the
/// opposite), and the bytes the chains copy (`konyok_mdf::layout::total`, each tensor once).
fn bound(
    ws: &[konyok_mdf::resolved::BoundWeight],
    src: &dyn konyok_loader::source::WeightSource,
) -> Result<(serde_json::Value, u64)> {
    let t = Files(src);
    let mut out = Vec::new();
    for w in ws.iter().filter(|w| w.file.is_some()) {
        let p = konyok_mdf::layout::plan(w, &t)?;
        let fmt = konyok_quant::format_for_ggml(p.ty.ggml)
            .map_or_else(|_| format!("ggml{}", p.ty.ggml.0), |f| f.id().to_string());
        let dims: Vec<String> = p.ty.shape.iter().map(u64::to_string).collect();
        out.push(json!({
            "site": w.site, "src": w.src, "file": w.file,
            "ty": format!("{fmt}[{}]", dims.join(",")),
            "copy": p.copy_bytes > 0, "view": p.copy_bytes == 0,
        }));
    }
    Ok((json!(out), konyok_mdf::layout::total(ws, &t)?))
}

/// A weight source as `konyok_mdf::layout::Tensors` (`<src>/<name>` in a composite source).
struct Files<'a>(&'a dyn konyok_loader::source::WeightSource);

impl konyok_mdf::layout::Tensors for Files<'_> {
    fn ty(&self, src: &str, name: &str) -> Option<konyok_mdf::resolved::TensorTy> {
        <dyn konyok_loader::source::WeightSource as konyok_mdf::layout::Tensors>::ty(
            self.0, src, name,
        )
    }
    fn bytes(&self, src: &str, name: &str) -> Result<konyok_core::SharedBytes> {
        <dyn konyok_loader::source::WeightSource as konyok_mdf::layout::Tensors>::bytes(
            self.0, src, name,
        )
    }
}

/// 5E09. A compose document: its sources opened by `konyok_exec::sources::MdfSources::open` (`ref`
/// sources from the cache, no network), resolved with the overrides of `KONYOK_MDF_SET` and
/// `--mdf-set` by `konyok_exec::open::resolve`; every seam typed by `konyok_ir::seam::check` on the parts'
/// graphs. Prints `{"ok", "id", "rev", "sha256", "layers", "nodes", "weights", "applied",
/// "tokenizer", "copy_bytes", "seams": [{"from", "to", "have", "want"}]}` (types in the notation
/// of `konyok_ir::print::text`); `--types` adds `"typed"` (the composed graph).
fn composed(file: &std::path::Path, args: &MdfArgs, lim: &Limits) -> Result<()> {
    use std::sync::Arc;
    let refs = |r: &str| crate::cmd::pull::which(r, &crate::cmd::pull::CacheArgs::default());
    let src = Arc::new(konyok_exec::sources::MdfSources::open(file, &refs, lim)?);
    let env = konyok_config::section::<konyok_config::fixed::MdfCfg>()
        .set
        .clone();
    let over = konyok_mdf::layering::overrides(None, env.as_deref(), &args.mdf_set, lim)?;
    let dirs = konyok_exec::open::Dirs {
        mdf_dir: konyok_config::section::<konyok_config::fixed::MdfCfg>()
            .dir
            .clone(),
        ..konyok_exec::open::Dirs::default()
    };
    let (o, weights) = konyok_exec::open::resolve(src, &dirs, &over, &refs, lim)?;
    let c = o
        .composed
        .ok_or_else(|| Error::Internal("a compose document resolved without parts".into()))?;
    let seams = super::typed_seams(&c)?;
    let r = &c.r;
    let mut out = json!({
        "ok": true, "id": r.id, "rev": r.rev, "sha256": r.sha256, "layers": r.kinds.len(),
        "nodes": r.nodes.len(), "weights": r.weights.len(), "applied": r.applied,
        "tokenizer": c.tokenizer, "copy_bytes": o.copy_bytes, "seams": seams,
    });
    if args.types {
        let mut g = konyok_ir::build::types(r)?;
        konyok_ir::build::weights(&mut g, r)?;
        konyok_ir::build::states(&mut g)?;
        out["typed"] = json!(g.nodes.len());
    }
    if args.weights {
        out["bound"] = bound(&r.weights, weights.as_ref())?.0;
    }
    println!("{out}");
    Ok(())
}

/// The tensors of a vision part (`part`) that its host binds: the host's built-in MDF resolved
/// with `part` as each `attach.<id>` of kind vision whose `mdf` is `id`.
fn lent(id: &str, host: &SourceIx, part: &SourceIx, lim: &Limits) -> Result<BTreeSet<String>> {
    use konyok_mdf::schema::AttachKind;
    let pol = konyok_mdf::resolved::EmbeddedPolicy::PreferRev;
    let chosen = konyok_mdf::layering::choose(&host.meta, None, None, pol, lim)?;
    let doc = konyok_mdf::yaml::parse(&chosen.yaml, lim)?;
    let m = konyok_mdf::schema::from_node(&doc)?;
    let mut srcs = Sources::main(host.meta.clone(), host.ti.clone());
    for (k, a) in m.attach.iter() {
        if a.kind == AttachKind::Vision && a.mdf.as_deref() == Some(id) {
            srcs.0
                .insert(konyok_mdf::attach::src_id(k, a), part.clone());
        }
    }
    let r = konyok_mdf::resolve::resolve(doc, &srcs, &[], lim)?;
    Ok(r.weights
        .into_iter()
        .filter(|w| w.src != "main" && srcs.0.contains_key(&w.src))
        .filter_map(|w| w.file)
        .collect())
}

/// The tensors a `via` chain names (`concat` parts, `scale` factors; nested chains too).
fn parts(via: &[konyok_mdf::schema::Adapter], out: &mut BTreeSet<String>) {
    use konyok_mdf::schema::Adapter;
    for a in via {
        let specs: Vec<&konyok_mdf::schema::TensorSpec> = match a {
            Adapter::Concat(ts) => ts.iter().collect(),
            Adapter::Scale(t) => vec![t.as_ref()],
            _ => continue,
        };
        for t in specs {
            let f = t.full();
            out.insert(f.name);
            parts(&f.via, out);
        }
    }
}
