// SPDX-License-Identifier: Apache-2.0

//! Task 5E06 (S, konyok-m5m6 §2.3): the one place a weight source becomes a resolved model
//! definition (layering, `quirks.d`, trust, compose, attachments, layout bytes). Accept: `cargo
//! test -p konyok-exec --test m5_exec open::`.

use crate::sources::{MdfSources, Refs};
use konyok_core::{Error, Result, SharedBytes};
use konyok_loader::MetaValue;
use konyok_loader::source::WeightSource;
use konyok_mdf::attach::AttachPlan;
use konyok_mdf::compose::Composed;
use konyok_mdf::layout::Tensors;
use konyok_mdf::node::Node;
use konyok_mdf::resolved::{Chosen, EmbeddedPolicy, Origin, SourceIx, Sources, TensorTy};
use konyok_mdf::schema::Patch;
use konyok_mdf::{Limits, Resolved};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Where model definitions are looked up besides the built-ins.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Dirs {
    /// `$KONYOK_MDF_DIR`: `<id>.mdf.yaml` and `quirks.d/`.
    pub mdf_dir: Option<PathBuf>,
    /// The sidecar MDF file (`<model>.mdf.yaml`, or `--mdf <file>`).
    pub sidecar: Option<PathBuf>,
    /// `mdf.embedded`.
    pub embedded: EmbeddedPolicy,
}

/// A source's model definition, resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct Opened {
    /// The resolved graph (for a compose document: `composed.r`).
    pub r: Resolved,
    /// `Some` for a compose document.
    pub composed: Option<Composed>,
    /// `konyok_mdf::attach::resolve` of the document's `attach`.
    pub attach: Vec<AttachPlan>,
    /// The layer the document came from.
    pub origin: Origin,
    /// `false` for an embedded document (V9).
    pub trusted: bool,
    /// `konyok_mdf::layout::total` of `r.weights`: the bytes the `via` chains copy.
    pub copy_bytes: u64,
    /// M6 6S02 (O, 2026-12-09): the files of every opened source, by source id (`main`,
    /// `attach.<id>`, `sources.<id>`, compose `<id>`): `WeightSource::files` of each member. A
    /// user MDF file itself is not listed (it is the returned source's `path`).
    pub files: BTreeMap<String, Vec<PathBuf>>,
}

/// `WeightSource::files` of each member.
fn files_of(members: &BTreeMap<String, Arc<dyn WeightSource>>) -> BTreeMap<String, Vec<PathBuf>> {
    members
        .iter()
        .map(|(id, s)| (id.clone(), s.files()))
        .collect()
}

/// 5E06. `konyok_mdf::layering::choose` (a source of format `"mdf"` is a trusted sidecar: its
/// `konyok.mdf`) → `konyok_mdf::quirks_d` (the model's directory, then `dirs.mdf_dir`) →
/// `konyok_mdf::resolve::document` → `konyok_mdf::trust::check` → `konyok_mdf::compose::resolve` or
/// `konyok_mdf::resolve::resolve` → [`crate::sources::MdfSources::around`] (only when the MDF names
/// other sources) → `konyok_mdf::attach::resolve` → `konyok_mdf::layout::total`. For a compose document
/// `choose`, `quirks_d` and `trust::check` run per source inside the compose `Lookup`, not on the
/// compose document. Returns the source the model reads its weights from (`src`, or the
/// `MdfSources` around it).
pub fn resolve(
    src: Arc<dyn WeightSource>,
    dirs: &Dirs,
    over: &[Patch],
    refs: &Refs<'_>,
    lim: &Limits,
) -> Result<(Opened, Arc<dyn WeightSource>)> {
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let home = model_dir(src.path());
    let chosen = pick(src.as_ref(), dirs, lim)?;
    let doc = konyok_mdf::yaml::parse(&chosen.yaml, lim)?;
    if konyok_mdf::compose::is_compose(&doc) {
        return composed(src, doc, chosen, dirs, over, refs, lim);
    }
    let mut doc = doc;
    let quirks = quirk_files(&home, dirs, lim)?;
    let id = doc_id(&doc);
    konyok_mdf::quirks_d::append(&mut doc, &quirks, &id, lim)?;
    let main = SourceIx {
        meta: src.metadata().clone(),
        ti: konyok_mdf::tensors::index(src.as_ref())?,
    };
    let m =
        konyok_mdf::schema::from_node(&konyok_mdf::resolve::document(doc.clone(), &main, over)?.0)?;
    konyok_mdf::trust::check(&m, chosen.trusted)?;
    let names_others = m.sources.0.iter().any(|(id, _)| id != "main")
        || m.attach
            .0
            .iter()
            .any(|(id, a)| konyok_mdf::attach::src_id(id, a) != "main");
    let (srcs, members, weights): (Sources, _, Arc<dyn WeightSource>) = if names_others {
        let ms = MdfSources::around(src.clone(), &m, chosen.trusted, refs)?;
        if ms.by_id.len() > 1 {
            (ms.index()?, ms.by_id.clone(), Arc::new(ms))
        } else {
            (Sources::main(main.meta, main.ti), ms.by_id, src)
        }
    } else {
        let by_id = BTreeMap::from([("main".to_string(), src.clone())]);
        (Sources::main(main.meta, main.ti), by_id, src)
    };
    let r = konyok_mdf::resolve::resolve(doc, &srcs, over, lim)?;
    let lookup = per_source(&members, &home, dirs, lim);
    let attach = konyok_mdf::attach::resolve(&r, &m, &srcs, &lookup, lim)?;
    let copy_bytes = konyok_mdf::layout::total(&r.weights, &Files(weights.as_ref()))?;
    let opened = Opened {
        r,
        composed: None,
        attach,
        origin: chosen.origin,
        trusted: chosen.trusted,
        copy_bytes,
        files: files_of(&members),
    };
    Ok((opened, weights))
}

/// A compose document (trusted only): its sources as one [`MdfSources`] (`src` itself re-opened
/// when it is a user MDF file, else the sources around `src`); overrides by
/// `konyok_mdf::resolve::document` (so `attach.<name> = false` removes the attachment), then
/// `konyok_mdf::compose::resolve` with `choose`, `quirks_d` and `trust::check` per source.
fn composed(
    src: Arc<dyn WeightSource>,
    doc: Node,
    chosen: Chosen,
    dirs: &Dirs,
    over: &[Patch],
    refs: &Refs<'_>,
    lim: &Limits,
) -> Result<(Opened, Arc<dyn WeightSource>)> {
    if !chosen.trusted {
        return Err(Error::Unsupported(
            "an untrusted document may not compose".into(),
        ));
    }
    let ms = if src.format() == "mdf" {
        MdfSources::open(src.path(), refs, lim)?
    } else {
        MdfSources::around(
            src.clone(),
            &konyok_mdf::schema::from_node(&doc)?,
            true,
            refs,
        )?
    };
    let srcs = ms.index()?;
    let (doc, _) = konyok_mdf::resolve::document(doc, &SourceIx::default(), over)?;
    let m = konyok_mdf::schema::from_node(&doc)?;
    let home = model_dir(src.path());
    let (c, attach) = {
        let lookup = per_source(&ms.by_id, &home, dirs, lim);
        let c = konyok_mdf::compose::resolve(doc, &srcs, &lookup, &[], lim)?;
        let attach = konyok_mdf::attach::resolve(&c.r, &m, &srcs, &lookup, lim)?;
        (c, attach)
    };
    let files = files_of(&ms.by_id);
    let weights: Arc<dyn WeightSource> = if src.format() == "mdf" {
        src
    } else {
        Arc::new(ms)
    };
    let copy_bytes = konyok_mdf::layout::total(&c.r.weights, &Files(weights.as_ref()))?;
    let opened = Opened {
        r: c.r.clone(),
        composed: Some(c),
        attach,
        origin: chosen.origin,
        trusted: chosen.trusted,
        copy_bytes,
        files,
    };
    Ok((opened, weights))
}

/// The document of one source (a compose part or an attachment): `choose` on its header (`named`
/// forces a built-in), `quirks.d` of its directory then `dirs.mdf_dir`, `trust::check`.
fn per_source<'a>(
    members: &'a BTreeMap<String, Arc<dyn WeightSource>>,
    home: &'a Path,
    dirs: &'a Dirs,
    lim: &'a Limits,
) -> impl Fn(&str, &SourceIx, Option<&str>) -> Result<Node> + 'a {
    move |id, ix, named| {
        let chosen = konyok_mdf::layering::choose(&ix.meta, None, named, dirs.embedded, lim)?;
        let mut doc = konyok_mdf::yaml::parse(&chosen.yaml, lim)?;
        let dir = members
            .get(id)
            .map_or_else(|| home.to_path_buf(), |s| model_dir(s.path()));
        let quirks = quirk_files(&dir, dirs, lim)?;
        let id = doc_id(&doc);
        konyok_mdf::quirks_d::append(&mut doc, &quirks, &id, lim)?;
        konyok_mdf::trust::check(&konyok_mdf::schema::from_node(&doc)?, chosen.trusted)?;
        Ok(doc)
    }
}

/// The MDF text of `src`: a user MDF file (format `"mdf"`) is its own trusted sidecar; else
/// `konyok_mdf::layering::choose` with `dirs.sidecar` and `dirs.embedded`.
fn pick(src: &dyn WeightSource, dirs: &Dirs, lim: &Limits) -> Result<Chosen> {
    let side = if src.format() == "mdf" {
        match src.metadata().get(konyok_mdf::embed::KEY) {
            Some(MetaValue::Str(s)) => Some(s.clone()),
            _ => {
                return Err(Error::Format(format!(
                    "{}: an MDF source without `{}`",
                    src.path().display(),
                    konyok_mdf::embed::KEY
                )));
            }
        }
    } else {
        match &dirs.sidecar {
            Some(p) => Some(
                std::fs::read_to_string(p).map_err(|e| Error::io(p.display().to_string(), e))?,
            ),
            None => None,
        }
    };
    konyok_mdf::layering::choose(src.metadata(), side.as_deref(), None, dirs.embedded, lim)
}

/// `quirks.d/*.yaml` of `dir`, then of `dirs.mdf_dir`.
fn quirk_files(dir: &Path, dirs: &Dirs, lim: &Limits) -> Result<Vec<(String, String)>> {
    let mut files = konyok_mdf::quirks_d::read_dir(&dir.join("quirks.d"), lim)?;
    if let Some(d) = &dirs.mdf_dir {
        files.extend(konyok_mdf::quirks_d::read_dir(&d.join("quirks.d"), lim)?);
    }
    Ok(files)
}

/// The directory a model lives in: `path` itself when it is a directory, else its parent.
fn model_dir(path: &Path) -> PathBuf {
    if path.is_dir() {
        return path.to_path_buf();
    }
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// The document's `id` (empty when it has none; the schema refuses it later).
fn doc_id(doc: &Node) -> String {
    doc.get("id")
        .and_then(Node::as_str)
        .unwrap_or_default()
        .to_string()
}

/// A weight source as `konyok_mdf::layout::Tensors`.
pub(crate) struct Files<'a>(pub(crate) &'a dyn WeightSource);

impl Tensors for Files<'_> {
    fn ty(&self, src: &str, name: &str) -> Option<TensorTy> {
        <dyn WeightSource as Tensors>::ty(self.0, src, name)
    }
    fn bytes(&self, src: &str, name: &str) -> Result<SharedBytes> {
        <dyn WeightSource as Tensors>::bytes(self.0, src, name)
    }
}
