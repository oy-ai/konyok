// SPDX-License-Identifier: Apache-2.0

//! Task E07 (S), 5E07 (konyok-m5m6 §2.3, scope extended 2026-12-09): [`GraphArch`], the
//! `ModelArch` of an MDF run by [`crate::GraphModel`]. Resolution and load go through
//! [`crate::open::resolve`] (layering, `quirks.d`, trust, compose, attachments; a `*.mdf.yaml`
//! source is a trusted sidecar); a composed model's seams are typed ([`konyok_ir::seam::check`]) and
//! its transforms are planned per member ([`MdfSources::transforms`]). [`opened`], [`load_opened`]
//! and [`estimate`] are shared with [`crate::arch_embedded::EmbeddedArch`].

use crate::model::GraphModel;
use crate::open::{Dirs, Opened};
use crate::sources::MdfSources;
use konyok_core::{Bytes, Error, Plugin, Result};
use konyok_graph::{EstimateRequest, LoadRequest, Model, ModelArch};
use konyok_loader::ArchSpec;
use konyok_loader::arch::ResolvedArch;
use konyok_loader::source::WeightSource;
use konyok_loader::transform::InputTransform;
use konyok_mdf::schema::{Adapter, DequantTo, Patch};
use konyok_mdf::{Limits, Resolved};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

/// The architecture of compiled-in MDF `id` (`konyok_mdf::MdfRegistry`), run by [`GraphModel`]. Not
/// registered in `ArchRegistry` in M2a (the plugins still own the ids; X01 switches them).
#[derive(Debug, Clone, Copy)]
pub struct GraphArch {
    pub id: &'static str,
}

impl Plugin for GraphArch {
    fn id(&self) -> &'static str {
        self.id
    }
}

impl GraphArch {
    /// E07 / 5E07. The MDF of `src` without overrides ([`GraphArch::resolve_mdf_with`]).
    pub fn resolve_mdf(&self, src: &dyn WeightSource) -> Result<konyok_mdf::Resolved> {
        self.resolve_mdf_with(src, &[])
    }

    /// EB3 / 5E07. The document [`crate::open::resolve`] chooses for `src` (built-in; the embedded
    /// MDF when its `rev` is higher; a sidecar `<model>.mdf.yaml`; a `*.mdf.yaml` source itself),
    /// resolved with the patches `over` applied. `load` takes them from
    /// `options.extra["mdf"]["set"]` and `KONYOK_MDF_SET` (`konyok_mdf::layering::overrides`).
    pub fn resolve_mdf_with(&self, src: &dyn WeightSource, over: &[Patch]) -> Result<Resolved> {
        Ok(opened(reopen(src)?, over)?.0.r)
    }
}

impl ModelArch for GraphArch {
    /// E07: `Unsupported` (no TOML spec; detection goes through the MDF's `match`).
    fn spec(&self) -> Result<&ArchSpec> {
        Err(Error::Unsupported(format!(
            "{}: MDF architecture has no TOML spec",
            self.id
        )))
    }

    /// 5E07: [`crate::open::resolve`], described for the old interfaces ([`resolved_arch`]).
    fn resolve(&self, src: &dyn WeightSource) -> Result<ResolvedArch> {
        resolved_arch(&self.resolve_mdf(src)?)
    }

    /// The MDF patches of `extra["mdf"]` are this architecture's (see `load`).
    fn takes_mdf(&self) -> bool {
        true
    }

    /// 5E07: stored bytes of the bound tensors (each file tensor once) + `copy_bytes` (C4), with
    /// the `dense` load option applied so the memory check sees the converted sizes.
    fn estimate_bytes(&self, req: &EstimateRequest<'_>) -> Result<Bytes> {
        estimate_with(
            req.source,
            &overrides(&req.options.extra)?,
            dense_of(&req.options.extra)?,
        )
    }

    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        Ok(Box::new(self.load_graph(req)?))
    }

    /// 6S02a: [`member_files`] with the patches of `extra["mdf"]`.
    fn member_files(&self, req: &EstimateRequest<'_>) -> Result<Vec<PathBuf>> {
        member_files(req.source, &overrides(&req.options.extra)?)
    }

    /// 6S03a: [`attachments`] with the patches of `extra["mdf"]`.
    fn attachments(&self, req: &EstimateRequest<'_>) -> Result<Vec<konyok_graph::Attachment>> {
        attachments(req.source, &overrides(&req.options.extra)?)
    }
}

/// STUB 6S02a (S;  row 6S02a). Every file a load of `src` with `over` reads,
/// header-only: [`opened`]`(`[`reopen`]`(src)?, over)?` → `o.files` (every member's files, by
/// source id), flattened, plus `src.path()` when `src.format() == "mdf"` (the user MDF file
/// itself); sorted, deduplicated. Never reads a tensor.
pub(crate) fn member_files(src: &dyn WeightSource, over: &[Patch]) -> Result<Vec<PathBuf>> {
    let (o, w) = opened(reopen(src)?, over)?;
    let mut files: Vec<PathBuf> = o.files.values().flatten().cloned().collect();
    if src.format() == "mdf" {
        files.push(w.path().to_path_buf());
    }
    files.sort();
    files.dedup();
    Ok(files)
}

/// STUB 6S03a (S;  row 6S03a). The attachments of `src` with `over`,
/// header-only: per `AttachPlan` `a` of [`opened`]`(`[`reopen`]`(src)?, over)?.0.attach`, in
/// order: `konyok_graph::Attachment { id: a.id, kind: format!("{:?}", a.kind).to_lowercase(), files:
/// o.files[&a.src] }` (`files` empty when `a.src == "main"`: the model's own file).
pub(crate) fn attachments(
    src: &dyn WeightSource,
    over: &[Patch],
) -> Result<Vec<konyok_graph::Attachment>> {
    let o = opened(reopen(src)?, over)?.0;
    let mut out = Vec::with_capacity(o.attach.len());
    for a in &o.attach {
        let files = if a.src == "main" {
            Vec::new()
        } else {
            o.files.get(&a.src).cloned().unwrap_or_default()
        };
        out.push(konyok_graph::Attachment {
            id: a.id.clone(),
            kind: format!("{:?}", a.kind).to_lowercase(),
            files,
        });
    }
    Ok(out)
}

impl GraphArch {
    /// E07 + EB3 + 5E07: [`GraphModel::load`] of [`opened`] with the patches from
    /// `req.options.extra["mdf"]` (the table of the TOML config's `[model.options.extra].mdf`) and
    /// `KONYOK_MDF_SET` (inline `path=expr` pairs, `;`-separated) through
    /// [`konyok_mdf::layering::overrides`]; `mdf` is removed from the options handed to
    /// `GraphModel::load` (it refuses unknown `extra` keys). With the concrete type
    /// (`crate::train::open`, EB4, needs a [`GraphModel`]).
    ///
    /// The load holds the capture lock: its allocations and uploads never land in the open capture
    /// window of another model.
    pub fn load_graph(&self, req: LoadRequest<'_>) -> Result<GraphModel> {
        let _g = konyok_ops::graph::capture_guard(&req.device)?;
        let dense = dense_of(&req.options.extra)?;
        let over = overrides(&req.options.extra)?;
        let mut opts = req.options.clone();
        if let Some(map) = opts.extra.as_object_mut() {
            map.remove("mdf");
        }
        load_dense(
            LoadRequest {
                options: &opts,
                ..req
            },
            &over,
            dense,
        )
    }
}

/// The `dense` load option of `extra["mdf"]`: `None` when absent or null, `Some(Q8_0)` for
/// `"q8_0"`; any other value is refused (`Error::InvalidInput`). Only Q8_0 is supported.
fn dense_of(extra: &serde_json::Value) -> Result<Option<DequantTo>> {
    match extra.get("mdf").and_then(|mdf| mdf.get("dense")) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(name)) if name == "q8_0" => Ok(Some(DequantTo::Q8_0)),
        Some(value) => Err(Error::InvalidInput(format!(
            "extra.mdf.dense: {value:?} is not supported (only \"q8_0\")"
        ))),
    }
}

/// The patches of `extra["mdf"]` and `KONYOK_MDF_SET`.
fn overrides(extra: &serde_json::Value) -> Result<Vec<Patch>> {
    let cfg = mdf_cfg(extra)?;
    konyok_mdf::layering::overrides(
        cfg.as_ref(),
        konyok_config::section::<konyok_config::fixed::MdfCfg>()
            .set
            .as_deref(),
        &[],
        &Limits::DEFAULT,
    )
}

/// `src` again as a shared source, opened by its path (headers only: the tensors are mapped,
/// not read): a `*.mdf.yaml` through [`MdfSources::open`] (`ref` sources through the process's
/// resolver, [`crate::sources::refs`], 5E07r), else `konyok_loader::open_weights`.
pub(crate) fn reopen(src: &dyn WeightSource) -> Result<Arc<dyn WeightSource>> {
    if src.format() == "mdf" {
        Ok(Arc::new(MdfSources::open(
            src.path(),
            &crate::sources::refs,
            &Limits::DEFAULT,
        )?))
    } else {
        Ok(Arc::from(konyok_loader::open_weights(src.path())?))
    }
}

/// Where definitions are looked up: `KONYOK_MDF_DIR`, the sidecar `<model>.mdf.yaml`, embedded
/// MDFs when their `rev` is higher.
fn dirs(src: &dyn WeightSource) -> Dirs {
    let mut side = src.path().as_os_str().to_owned();
    side.push(".mdf.yaml");
    let side = PathBuf::from(side);
    Dirs {
        mdf_dir: konyok_config::section::<konyok_config::fixed::MdfCfg>()
            .dir
            .clone(),
        sidecar: (src.format() != "mdf" && side.is_file()).then_some(side),
        embedded: konyok_mdf::resolved::EmbeddedPolicy::PreferRev,
    }
}

/// 5E07. [`crate::open::resolve`] of `src` with `over`; the kinds of a looped MDF (dory) unrolled
/// to one per layer instance (so `info().n_layers` counts instances like the plugins'
/// `ModelInfo`; `FlatNode.kind` is the kind of the instance's file layer); a composed model's
/// seams typed by [`konyok_ir::seam::check`] on each part's own graph (C1).
pub(crate) fn opened(
    src: Arc<dyn WeightSource>,
    over: &[Patch],
) -> Result<(Opened, Arc<dyn WeightSource>)> {
    let d = dirs(src.as_ref());
    let (mut o, w) = crate::open::resolve(src, &d, over, &crate::sources::refs, &Limits::DEFAULT)?;
    let r = &mut o.r;
    let n_inst = r
        .nodes
        .iter()
        .filter_map(|n| n.layer)
        .max()
        .map_or(0, |m| m as usize + 1);
    if n_inst != r.kinds.len() {
        let mut kinds = vec![String::new(); n_inst];
        for n in &r.nodes {
            if let (Some(l), Some(k)) = (n.layer, n.kind.as_deref()) {
                let i = l as usize;
                if i < n_inst && kinds[i].is_empty() {
                    kinds[i].push_str(k);
                }
            }
        }
        r.kinds = kinds;
    }
    if let Some(c) = &o.composed {
        crate::link_bricks();
        let graphs = c
            .parts
            .iter()
            .map(|(k, p)| Ok((k.clone(), konyok_ir::build::types(p)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        konyok_ir::seam::check(c, &graphs)?;
    }
    Ok((o, w))
}

/// The old description of `r` (`ModelArch::resolve`, `LoadRequest::resolved`):
/// `konyok_mdf::compat::to_resolved_arch` without the `via` chains, which the eager loader applies
/// itself (`Loader::raw` through `konyok_mdf::layout`; an adapter it cannot apply is a loud
/// `Unsupported` at load).
pub(crate) fn resolved_arch(r: &Resolved) -> Result<ResolvedArch> {
    let mut r = r.clone();
    for w in &mut r.weights {
        w.via.retain(|a| matches!(a, Adapter::Transform(_)));
    }
    konyok_mdf::compat::to_resolved_arch(&r)
}

/// The transforms of the weights source `w`: a user MDF file plans them per member
/// (`<id>/<name>`); around a model file, `planned` (of `main`) keyed `main/<name>`.
fn transforms(
    o: &Opened,
    w: &dyn WeightSource,
    planned: BTreeMap<String, InputTransform>,
) -> Result<BTreeMap<String, InputTransform>> {
    if w.format() != "mdf" {
        return Ok(planned);
    }
    if o.composed.is_some()
        && w.path().is_file()
        && w.path().to_string_lossy().ends_with(".mdf.yaml")
    {
        return MdfSources::open(w.path(), &crate::sources::refs, &Limits::DEFAULT)?.transforms();
    }
    Ok(planned
        .into_iter()
        .map(|(k, v)| (format!("main/{k}"), v))
        .collect())
}

/// 5E07. [`GraphModel::load`] of [`opened`] (`req.options` without `mdf`).
pub(crate) fn load_opened(req: LoadRequest<'_>, over: &[Patch]) -> Result<GraphModel> {
    let dense = dense_of(&req.options.extra)?;
    load_dense(req, over, dense)
}

/// [`load_opened`] with the `dense` load option already read from the caller's own options (a
/// load through [`GraphArch::load_graph`] strips `mdf` from the options before here): the option
/// adds a `dequant` step to every dense matrix of the resolved description, so the eager loader
/// converts each matrix to the target type row by row while loading.
fn load_dense(
    request: LoadRequest<'_>,
    over: &[Patch],
    dense: Option<DequantTo>,
) -> Result<GraphModel> {
    let (mut o, w) = opened(request.source.clone(), over)?;
    if let Some(to) = dense {
        konyok_mdf::layout::convert_dense(&mut o.r, to);
    }
    let transforms = transforms(&o, w.as_ref(), request.transforms)?;
    let request = LoadRequest {
        path: request.path,
        source: w,
        resolved: resolved_arch(&o.r)?,
        transforms,
        device: request.device,
        caps: request.caps,
        options: request.options,
    };
    let (device, profile) = (request.device.clone(), request.options.numerics);
    let source = request.source.clone();
    let mut m = GraphModel::load(request, o.r.clone())?;
    attach_vision(&mut m, &o, &source, &device, profile)?;
    Ok(m)
}

/// V12-21. The language-model side of vision attachment `id` from its opts: `begin` / `end`
/// tokenized with special tokens into `lead` / `tail` (empty = none); `pad` tokenized the same
/// must be exactly one token equal to the graph's `inject` token (`inject_token`), else `Format`;
/// an empty `pad` is the `inject` token.
pub fn vision_lm_side(
    tok: &dyn konyok_tokenizer::Tokenizer,
    id: &str,
    opts: &BTreeMap<String, konyok_mdf::resolved::Val>,
    inject_token: Option<u32>,
    mrope: bool,
) -> Result<crate::encoder::LmSide> {
    let text = |k: &str| match opts.get(k) {
        Some(konyok_mdf::resolved::Val::Str(s)) => Ok(s.as_str()),
        None => Ok(""),
        Some(v) => Err(Error::Format(format!("attach {id}: opt {k} = {v:?}"))),
    };
    let ids = |s: &str| -> Result<Vec<konyok_tokenizer::TokenId>> {
        if s.is_empty() {
            Ok(Vec::new())
        } else {
            tok.encode(s, false)
        }
    };
    let want = inject_token
        .ok_or_else(|| Error::Format(format!("attach {id}: the model has no `inject` token")))?;
    if want as usize >= tok.vocab_size() {
        return Err(Error::Format(format!(
            "attach {id}: the `inject` token {want} is past the vocabulary ({})",
            tok.vocab_size()
        )));
    }
    let pad = match (text("pad")?, ids(text("pad")?)?.as_slice()) {
        ("", _) => want,
        (_, &[p]) if p == want => p,
        (s, got) => {
            return Err(Error::Format(format!(
                "attach {id}: `pad` {s:?} is {got:?}, the model's `inject` token is {want}"
            )));
        }
    };
    Ok(crate::encoder::LmSide {
        lead: ids(text("begin")?)?,
        tail: ids(text("end")?)?,
        pad,
        mrope,
    })
}

/// The encoder's source, its resolved MDF, `max_tokens` and the LM side.
type VisionParts = (
    Arc<dyn WeightSource>,
    Resolved,
    Option<u64>,
    crate::encoder::LmSide,
);

/// V12-21. The vision attachment (`AttachPlan` of kind `vision` whose source is present) of an
/// opened model: `lead`, `tail`, `pad` = its opts `begin`, `end`, `pad` tokenized with special
/// tokens (`pad` one token, the `inject` node's `token`; else `Format`), the encoder's `rows` width
/// must be the model's `media` width (else `Format`); `None` when the model takes no images (no
/// vision attachment, its file absent, or a graph without `inject` / `media`). Returns the encoder's
/// source, its resolved MDF, `max_tokens` and the LM side for [`GraphEncoder::load`].
fn vision_parts(
    o: &Opened,
    w: &Arc<dyn WeightSource>,
    tok: &dyn konyok_tokenizer::Tokenizer,
) -> Result<Option<VisionParts>> {
    let Some((plan, r)) = o.attach.iter().find_map(|p| {
        (p.kind == konyok_mdf::schema::AttachKind::Vision)
            .then_some(p.part.as_ref().map(|r| (p, r)))
            .flatten()
    }) else {
        return Ok(None);
    };
    let inject = o.r.nodes.iter().find(|n| n.op == "inject");
    let media =
        o.r.inputs()
            .iter()
            .find(|(n, _)| *n == "media")
            .map(|&(_, v)| v);
    let (Some(inject), Some(media)) = (inject, media) else {
        return Ok(None);
    };
    let composite = w.format() == "mdf";
    let src: Arc<dyn WeightSource> = match (plan.src.as_str(), composite) {
        ("main", _) => w.clone(),
        (_, true)
            if w.tensor_names()
                .iter()
                .any(|n| n.starts_with(&format!("{}/", plan.src))) =>
        {
            Arc::new(Member {
                w: w.clone(),
                src: plan.src.clone(),
                meta: Default::default(),
            })
        }
        _ => return Ok(None),
    };
    let attr = |k: &str| inject.attrs.iter().find(|(n, _)| n == k).map(|(_, v)| v);
    let token = match attr("token") {
        Some(konyok_mdf::resolved::AttrVal::Val(konyok_mdf::resolved::Val::Int(t))) => {
            u32::try_from(*t).ok()
        }
        _ => None,
    };
    let mrope = matches!(attr("pos"), Some(konyok_mdf::resolved::AttrVal::Lit(w)) if w == "mrope");
    let lm = vision_lm_side(tok, &plan.id, &plan.opts, token, mrope)?;
    let width = |r: &Resolved, v: u32| -> Result<Option<konyok_ir::ty::Dim>> {
        let g = konyok_ir::build::types(r)?;
        Ok(g.vals
            .get(v as usize)
            .and_then(|x| x.ty.dims.last().copied()))
    };
    let rows_v = r.nodes.iter().rev().find_map(|n| {
        n.outs
            .iter()
            .zip(&n.out_vals)
            .find(|(o, _)| *o == "rows")
            .map(|(_, v)| *v)
    });
    let rows_w = match rows_v {
        Some(v) => width(r, v)?,
        None => None,
    };
    let media_w = width(&o.r, media)?;
    if rows_w != media_w {
        return Err(Error::Format(format!(
            "attach {}: the encoder's rows are {rows_w:?} wide, the model's media {media_w:?}",
            plan.id
        )));
    }
    let max_tokens = match plan.opts.get("max_tokens") {
        Some(konyok_mdf::resolved::Val::Int(n)) => u64::try_from(*n).ok(),
        _ => None,
    };
    Ok(Some((src, r.clone(), max_tokens, lm)))
}

/// V12-21: [`vision_parts`] → [`GraphEncoder::load`] into `m.vision` (and its bytes). An encoder
/// whose load is not implemented yet leaves the model text-only.
fn attach_vision(
    m: &mut GraphModel,
    o: &Opened,
    w: &Arc<dyn WeightSource>,
    device: &burn::tensor::Device,
    profile: konyok_ops::NumericsProfile,
) -> Result<()> {
    let Some((src, r, max_tokens, lm)) = vision_parts(o, w, m.tokenizer.as_ref())? else {
        return Ok(());
    };
    let caps = m.kctx.caps;
    match crate::encoder::GraphEncoder::load(src, r, max_tokens, lm, device, &caps, profile) {
        Ok(enc) => {
            m.vision_bytes = enc.bytes();
            m.vision = Some(Arc::new(enc));
            Ok(())
        }
        Err(e) if e.to_string().contains("not implemented yet") => Ok(()),
        Err(e) => Err(e),
    }
}

/// V12-25's entry (`konyok vision`): the vision encoder of the model in `src` alone (the language
/// model's weights are not loaded), with the MDF patches `over` (e.g. `attach.vision.src = { path }`
/// for an explicit mmproj), on `device` with its `caps` (`konyok_backend::open_with_caps`);
/// `InvalidInput` when the model takes no images.
pub fn vision_encoder(
    src: Arc<dyn WeightSource>,
    over: &[Patch],
    device: &burn::tensor::Device,
    caps: &konyok_backend::BackendCaps,
    profile: konyok_ops::NumericsProfile,
) -> Result<crate::encoder::GraphEncoder> {
    let (o, w) = opened(src.clone(), over)?;
    let tok = konyok_tokenizer::tokenizer_for(src.as_ref())?;
    let (esrc, r, max_tokens, lm) = vision_parts(&o, &w, tok.as_ref())?.ok_or_else(|| {
        Error::InvalidInput(format!(
            "{}: no vision attachment (or its file is absent)",
            src.path().display()
        ))
    })?;
    crate::encoder::GraphEncoder::load(esrc, r, max_tokens, lm, device, caps, profile)
}

/// The MDF patches of `KONYOK_MDF_SET` (and none from options), for callers outside a model load
/// (`konyok vision`).
pub fn env_overrides() -> Result<Vec<Patch>> {
    overrides(&serde_json::Value::Null)
}

/// One member of an [`MdfSources`]-backed source: its tensors without the `<src>/` prefix.
#[derive(Debug)]
struct Member {
    w: Arc<dyn WeightSource>,
    src: String,
    meta: konyok_loader::Metadata,
}

impl WeightSource for Member {
    fn format(&self) -> &'static str {
        "mdf-member"
    }
    fn path(&self) -> &std::path::Path {
        self.w.path()
    }
    fn metadata(&self) -> &konyok_loader::Metadata {
        &self.meta
    }
    fn tensor_names(&self) -> Vec<String> {
        let p = format!("{}/", self.src);
        self.w
            .tensor_names()
            .into_iter()
            .filter_map(|n| n.strip_prefix(&p).map(str::to_string))
            .collect()
    }
    fn tensor(&self, name: &str) -> Result<konyok_loader::source::RawTensor> {
        let mut t = self
            .w
            .tensor(&konyok_mdf::layout::key(true, &self.src, name))?;
        t.name = name.to_string();
        Ok(t)
    }
    fn weights_sha256(&self) -> Result<String> {
        self.w.weights_sha256()
    }
}

/// 5E07. Stored bytes of every bound file tensor (each (source, file) once) + `copy_bytes`.
pub(crate) fn estimate(src: &dyn WeightSource, over: &[Patch]) -> Result<Bytes> {
    estimate_with(src, over, None)
}

/// [`estimate`] with the `dense` load option applied to the resolved description: a file tensor
/// whose `via` chain converts it to another type is counted at the stored size of the conversion
/// result (`copy_bytes`, recounted after the option) instead of at its file size, so the memory
/// check sees the small size. With `None` the estimate is the one of [`estimate`].
pub(crate) fn estimate_with(
    src: &dyn WeightSource,
    over: &[Patch],
    dense: Option<DequantTo>,
) -> Result<Bytes> {
    let (mut o, w) = opened(reopen(src)?, over)?;
    let tensors = crate::open::Files(w.as_ref());
    if let Some(to) = dense {
        konyok_mdf::layout::convert_dense(&mut o.r, to);
        o.copy_bytes = konyok_mdf::layout::total(&o.r.weights, &tensors)?;
    }
    let composite = w.format() == "mdf";
    let mut seen = BTreeSet::new();
    let mut total = o.copy_bytes;
    for b in &o.r.weights {
        let Some(file) = &b.file else { continue };
        if !seen.insert((b.src.clone(), file.clone())) {
            continue;
        }
        if dense.is_some() && converted(b, &tensors) {
            continue;
        }
        let n = w
            .tensor(&konyok_mdf::layout::key(composite, &b.src, file))?
            .bytes
            .len() as u64;
        total = total
            .checked_add(n)
            .ok_or_else(|| Error::Format("tensor sizes overflow".into()))?;
    }
    Ok(Bytes(total))
}

/// Whether the `via` chain of `weight` converts its file tensor to a different type: the file's
/// own bytes are then never the resident form, and the estimate counts the result instead.
fn converted(weight: &konyok_mdf::resolved::BoundWeight, tensors: &crate::open::Files<'_>) -> bool {
    let Some(file_ty) = &weight.ty else {
        return false;
    };
    konyok_mdf::layout::plan(weight, tensors).is_ok_and(|planned| planned.ty != *file_ty)
}

/// EB3. The layering config from `extra["mdf"]` (a JSON object; `None` when absent): the shape of
/// the TOML config's `[model.options.extra]` `mdf` table (`{ set, unset, quirks, file, env, ... }`),
/// as a TOML value for [`konyok_mdf::layering::overrides`] (`konyok-config` re-exports `toml`; konyok-exec has
/// no direct `toml` dependency). The `dense` key is removed: it is not a layering key and is read
/// by [`dense_of`].
fn mdf_cfg(extra: &serde_json::Value) -> Result<Option<konyok_config::toml::Value>> {
    match extra.get("mdf") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => {
            let mut cfg = json_to_toml(v)
                .ok_or_else(|| Error::InvalidInput("extra.mdf: not a TOML value".into()))?;
            if let Some(table) = cfg.as_table_mut() {
                table.remove("dense");
            }
            Ok(Some(cfg))
        }
    }
}

/// A JSON value as a TOML value (objects to tables, a number without a fractional part to an
/// integer), `None` for what TOML cannot hold (`null`, a non-finite float).
fn json_to_toml(v: &serde_json::Value) -> Option<konyok_config::toml::Value> {
    use konyok_config::toml::Value as Tv;
    use serde_json::Value as J;
    Some(match v {
        J::Null => return None,
        J::Bool(b) => Tv::Boolean(*b),
        J::Number(n) => match n.as_i64() {
            Some(i) => Tv::Integer(i),
            None => Tv::Float(n.as_f64()?),
        },
        J::String(s) => Tv::String(s.clone()),
        J::Array(a) => Tv::Array(a.iter().map(json_to_toml).collect::<Option<_>>()?),
        J::Object(m) => {
            let mut t = konyok_config::toml::map::Map::new();
            for (k, x) in m {
                t.insert(k.clone(), json_to_toml(x)?);
            }
            Tv::Table(t)
        }
    })
}
