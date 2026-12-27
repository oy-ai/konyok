// SPDX-License-Identifier: Apache-2.0

//! Task 5E04 (S, konyok-m5m6 §2.3): [`MdfSources`], the weight source of an MDF that names
//! several sources (a user compose file, or a model with attachments): one [`WeightSource`] of
//! format `"mdf"` whose tensors are `<id>/<name>` (`konyok_mdf::layout::key`). Accept: `cargo test -p
//! konyok-exec --test m5_exec sources::`.

use konyok_core::{Error, Result};
use konyok_loader::source::{RawTensor, WeightSource, sha256_hex};
use konyok_loader::transform::InputTransform;
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::resolved::{SourceIx, Sources};
use konyok_mdf::schema::Source;
use konyok_mdf::{Limits, Mdf};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Resolves a `ref` source (`sources.<id>.ref`, a model reference) to a local path; no network
/// (the engine passes `konyok_pull::Puller::which`).
pub type Refs<'a> = dyn Fn(&str) -> Result<PathBuf> + 'a;

/// 5E07r. A process-wide `ref` resolver ([`set_refs`]): local paths only, no network.
pub type RefsHook = fn(&str) -> Result<PathBuf>;

static REFS: std::sync::OnceLock<RefsHook> = std::sync::OnceLock::new();

/// 5E07r. Install the process's `ref` resolver ONCE (the engine binary installs
/// `konyok_pull::Puller::which` at start). A second call is refused (`InvalidInput`) and leaves the
/// first. Without one, [`refs`] refuses every reference.
pub fn set_refs(f: RefsHook) -> Result<()> {
    REFS.set(f)
        .map_err(|_| Error::InvalidInput("the ref resolver is already installed".into()))
}

/// 5E07r. The installed resolver ([`set_refs`]) applied to `r`; by default every reference is
/// refused (`Unsupported`). The arch path ([`crate::arch`]) resolves `ref` sources through it.
pub fn refs(r: &str) -> Result<PathBuf> {
    match REFS.get() {
        Some(f) => f(r),
        None => Err(Error::Unsupported(format!(
            "ref source {r:?}: no ref resolver installed in this process"
        ))),
    }
}

/// The members of an MDF's sources, as one weight source.
#[derive(Debug)]
pub struct MdfSources {
    /// [`MdfSources::open`]: the MDF file; [`MdfSources::around`]: `main`'s path.
    pub path: PathBuf,
    /// See [`WeightSource::metadata`] below.
    pub meta: Metadata,
    /// Each member by source id (`main`, `attach.<id>`, `sources.<id>`).
    pub by_id: BTreeMap<String, Arc<dyn WeightSource>>,
}

impl MdfSources {
    /// 5E04. A user MDF file (trusted): parse it, open every `sources.<id>` (`path` and `sibling`
    /// relative to the file's directory, `shards` as `konyok_loader::shards`, `ref` through `refs`);
    /// a given `sha256` must equal the member's `weights_sha256()`, else `Error::Format` naming
    /// the source. Metadata: the `konyok.mdf*` keys as `konyok_mdf::embed::put` writes them for the
    /// file's text, `general.architecture` = the MDF id, and the `tokenizer.*` keys of the
    /// `tokenizer` source.
    pub fn open(file: &Path, refs: &Refs<'_>, lim: &Limits) -> Result<MdfSources> {
        let text =
            std::fs::read_to_string(file).map_err(|e| Error::io(file.display().to_string(), e))?;
        let m = konyok_mdf::schema::from_node(&konyok_mdf::yaml::parse(&text, lim)?)?;
        let dir = file.parent().unwrap_or(Path::new("."));
        let mut by_id = BTreeMap::new();
        for (id, s) in &m.sources.0 {
            let member = locate(id, s, dir, None, refs)?
                .ok_or_else(|| Error::NotFound(format!("source `{id}`: no file matches")))?;
            by_id.insert(id.clone(), member);
        }
        let mut meta = Metadata::default();
        konyok_mdf::embed::put(&mut meta, &text, m.rev.unwrap_or(0))?;
        meta.0
            .insert("general.architecture".into(), MetaValue::Str(m.id.clone()));
        if let Some(owner) = m.tokenizer.as_ref().and_then(|t| by_id.get(t)) {
            for (k, v) in owner.metadata().0.iter() {
                if k.starts_with("tokenizer.") {
                    meta.0.insert(k.clone(), v.clone());
                }
            }
        }
        Ok(MdfSources {
            path: file.to_path_buf(),
            meta,
            by_id,
        })
    }

    /// 5E04. `main` plus the sources `m` names besides it: each `attach.<id>`
    /// (`konyok_mdf::attach::src_id`; a `sibling` with no match is absent) and each extra
    /// `sources.<id>`, located relative to `main`'s directory. `trusted = false` refuses what
    /// `konyok_mdf::trust::check` refuses. Metadata: `main`'s.
    pub fn around(
        main: Arc<dyn WeightSource>,
        m: &Mdf,
        trusted: bool,
        refs: &Refs<'_>,
    ) -> Result<MdfSources> {
        konyok_mdf::trust::check(m, trusted)?;
        let dir = main.path().parent().unwrap_or(Path::new(".")).to_path_buf();
        let mut by_id = BTreeMap::new();
        by_id.insert("main".to_string(), main.clone());
        for (id, s) in m.sources.0.iter().filter(|(id, _)| id != "main") {
            let member = locate(id, s, &dir, Some(&main), refs)?
                .ok_or_else(|| Error::NotFound(format!("source `{id}`: no file matches")))?;
            by_id.insert(id.clone(), member);
        }
        for (id, a) in &m.attach.0 {
            let sid = konyok_mdf::attach::src_id(id, a);
            if by_id.contains_key(&sid) {
                continue;
            }
            if let Some(member) = locate(&sid, &a.src, &dir, Some(&main), refs)? {
                by_id.insert(sid, member);
            }
        }
        Ok(MdfSources {
            path: main.path().to_path_buf(),
            meta: main.metadata().clone(),
            by_id,
        })
    }

    /// 5E04. Every member's header (metadata, `konyok_mdf::tensors::index`), by source id.
    pub fn index(&self) -> Result<Sources> {
        let mut out = BTreeMap::new();
        for (id, s) in &self.by_id {
            let ix = SourceIx {
                meta: s.metadata().clone(),
                ti: konyok_mdf::tensors::index(s.as_ref())?,
            };
            out.insert(id.clone(), ix);
        }
        Ok(Sources(out))
    }

    /// 5E04. `konyok_loader::transform::plan_all` per member, keys `<id>/<name>`.
    pub fn transforms(&self) -> Result<BTreeMap<String, InputTransform>> {
        let mut out = BTreeMap::new();
        for (id, s) in &self.by_id {
            for (name, t) in konyok_loader::transform::plan_all(s.as_ref())? {
                out.insert(format!("{id}/{name}"), t);
            }
        }
        Ok(out)
    }
}

/// The member a locator names, relative to `dir`: `path` (with `shards: true` the split set it
/// starts), `ref` through `refs`, `sibling` (one match; none = `Ok(None)`), and `self` / bare
/// `shards` = `main` (none in a user MDF: an error). A given `sha256` is checked.
fn locate(
    id: &str,
    s: &Source,
    dir: &Path,
    main: Option<&Arc<dyn WeightSource>>,
    refs: &Refs<'_>,
) -> Result<Option<Arc<dyn WeightSource>>> {
    let file = if let Some(p) = &s.path {
        Some(dir.join(p))
    } else if let Some(r) = &s.reference {
        Some(refs(r)?)
    } else if let Some(g) = &s.sibling {
        if !konyok_mdf::trust::glob_ok(g) {
            return Err(Error::Format(format!(
                "source `{id}`: sibling glob {g:?} must be a bare file-name pattern"
            )));
        }
        let mut hits = Vec::new();
        let rd = std::fs::read_dir(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
        for ent in rd {
            let ent = ent.map_err(|e| Error::io(dir.display().to_string(), e))?;
            if let Some(n) = ent.file_name().to_str()
                && konyok_train::target::glob_match(g, n)
                && ent.path().is_file()
            {
                hits.push(ent.path());
            }
        }
        match hits.len() {
            0 => return Ok(None),
            1 => hits.pop(),
            n => {
                return Err(Error::Format(format!(
                    "source `{id}`: sibling {g:?} matches {n} files, want one"
                )));
            }
        }
    } else {
        None
    };
    let member: Arc<dyn WeightSource> = match file {
        Some(f) if s.shards == Some(true) => Arc::new(konyok_loader::shards::open(&f)?),
        Some(f) => Arc::from(konyok_loader::open_weights(&f)?),
        None => match (main, s.this == Some(true) || s.shards == Some(true)) {
            (Some(m), true) => m.clone(),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "source `{id}`: names no file (path, ref or sibling)"
                )));
            }
        },
    };
    if let Some(want) = &s.sha256 {
        let have = member.weights_sha256()?;
        if !have.eq_ignore_ascii_case(want) {
            return Err(Error::Format(format!(
                "source `{id}`: sha256 {have}, the MDF says {want}"
            )));
        }
    }
    Ok(Some(member))
}

impl MdfSources {
    /// Task T02-sha (H, konyok-modeldef.md "m3e rows";):
    /// the MODEL IDENTITY of a source set = the `main` member's own `weights_sha256()` (the file
    /// the text model is read from), also when attachments (`attach.<id>`) or other sources are
    /// present; a set without a `main` member (a user compose file) keeps the 5E04 composite
    /// (`sha256` of `"<id>  <member sha>\n"` lines in id order, the body of `weights_sha256`
    /// below). Today the graph path reports the composite for bonsai (`main` + `attach.vision`,
    /// the sibling mmproj): `konyok dump`'s `model_sha256` 000f31b6… vs the plugin's (= the
    /// file's) 3907dc16…, so `bits.sh` is red on bit-identical logits.
    ///
    ///
    pub fn identity_sha256(&self) -> Result<String> {
        if let Some(main) = self.by_id.get("main") {
            return main.weights_sha256();
        }
        let mut lines = String::new();
        for (id, s) in &self.by_id {
            lines.push_str(&format!("{id}  {}\n", s.weights_sha256()?));
        }
        Ok(sha256_hex(lines.as_bytes()))
    }
}

/// Task T02-sha (see [`MdfSources::identity_sha256`]): the attachment lines of the model `src`
/// opens as: `(attach.<id>, sha256)` per attachment member, in id order (empty without
/// attachments). Spec: `crate::arch::opened(src, &[])?`, then for each `(id, files)` of
/// `Opened::files` whose id starts with `attach.`: the sha of the member =
/// `konyok_loader::open_weights(<first file>)?.weights_sha256()?` (an id with no file:
/// `Error::Internal`). `konyok dump` writes them as `attach.<id>.sha256 <hex>` lines.
///
pub fn attach_sha256s(src: Arc<dyn WeightSource>) -> Result<Vec<(String, String)>> {
    let (o, _) = crate::arch::opened(src, &[])?;
    let mut out = Vec::new();
    for (id, files) in &o.files {
        if !id.starts_with("attach.") {
            continue;
        }
        let Some(first) = files.first() else {
            return Err(Error::Internal(format!("attachment {id:?}: no files")));
        };
        let member = konyok_loader::open_weights(first)?;
        out.push((id.clone(), member.weights_sha256()?));
    }
    Ok(out)
}

impl WeightSource for MdfSources {
    fn format(&self) -> &'static str {
        "mdf"
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn metadata(&self) -> &Metadata {
        &self.meta
    }

    /// 5E04. `<id>/<name>` of every member's tensors, sorted.
    fn tensor_names(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .by_id
            .iter()
            .flat_map(|(id, s)| {
                s.tensor_names()
                    .into_iter()
                    .map(move |n| format!("{id}/{n}"))
            })
            .collect();
        out.sort();
        out
    }

    /// 5E04. `<id>/<name>` → the member's tensor `name` (renamed `<id>/<name>`); no `/`, an
    /// unknown id or name = `NotFound`.
    fn tensor(&self, name: &str) -> Result<RawTensor> {
        let member = name
            .split_once('/')
            .filter(|(_, n)| !n.is_empty())
            .and_then(|(id, n)| Some((self.by_id.get(id)?, n)));
        let Some((s, n)) = member else {
            return Err(Error::NotFound(format!("tensor {name:?}")));
        };
        let mut t = s.tensor(n)?;
        t.name = name.to_string();
        Ok(t)
    }

    /// 5E04 + T02-sha. The model identity ([`MdfSources::identity_sha256`]): the `main`
    /// member's own sha when `main` is a member, else the 5E04 composite (sha256 of the lines
    /// `"<id>  <member weights_sha256>\n"` in id order).
    fn weights_sha256(&self) -> Result<String> {
        self.identity_sha256()
    }
}
