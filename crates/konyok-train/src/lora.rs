// SPDX-License-Identifier: Apache-2.0

//! LoRA: `y = W·x + (α/r)·B·(A·x)` per adapted site, `A: [r, in]`, `B: [out, r]`.
//!
//! * Training ([`LoraTrainer`], driven by [`Lora::train`]): `A` is initialised uniform in
//!   `±1/sqrt(in)` (PEFT's `kaiming_uniform_(a = √5)` bound) from a seeded host generator, `B = 0`,
//!   so the untrained adapter is the base model exactly. Parameters are leaves on
//!   `model.device().autodiff()`; each step is one `backward` + burn's `AdamW` per tensor, inside
//!   [`guard::catch`].
//! * Saved form (PEFT layout): `adapter_model.safetensors` with F32 tensors
//!   `base_model.model.<site>.lora_A.weight` / `.lora_B.weight` (site = the logical site name),
//!   `__metadata__` `{format: pt, hh.method: lora, hh.name, lora.rank, lora.alpha}`, plus
//!   `adapter_config.json` (`peft_type: LORA`, `r`, `lora_alpha`, `target_modules`, ...). The
//!   tensors file is written in name order by `konyok_loader::safetensors::write_image`, so the same
//!   adapter always produces the same bytes; its sha256 is the adapter's identity
//!   (`<name>@sha256:<hex>`).
//! * Serving: [`LoraHook`] implements [`AdapterHook`]: `delta(site, x) = (α/r)·(x·Aᵀ)·Bᵀ` for
//!   its sites, `None` elsewhere. A model passes it per request as an
//!   [`AdapterSegment`](konyok_graph::AdapterSegment), so a batch can mix adapters.

use crate::ckpt::{DataCursor, SiteMoments, TensorMoments, TrainCheckpoint};
use crate::target::select_sites;
use crate::{
    Adapter, FineTuneMethod, FineTuneRegistry, LinearSite, StepReport, TrainBatch, TrainConfig,
    Trainable,
};
use burn::optim::{AdamW, AdamWConfig, AdamWState, Optimizer};
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Error, Plugin, Result, guard, register};
use konyok_graph::AdapterHook;
use konyok_loader::safetensors::{StTensor, write_image};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// File names of the PEFT layout.
pub const TENSORS_FILE: &str = "adapter_model.safetensors";
pub const CONFIG_FILE: &str = "adapter_config.json";

const PREFIX: &str = "base_model.model.";
const SUFFIX_A: &str = ".lora_A.weight";
const SUFFIX_B: &str = ".lora_B.weight";

/// LoRA hyper-parameters (`TrainConfig::method`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoraParams {
    pub rank: usize,
    pub alpha: f32,
    /// Must be 0 in M1 (dropout on the adapter input is not implemented; `Unsupported` otherwise).
    pub dropout: f32,
}

impl Default for LoraParams {
    fn default() -> Self {
        LoraParams {
            rank: 8,
            alpha: 16.0,
            dropout: 0.0,
        }
    }
}

impl LoraParams {
    /// The `α/r` output scale.
    pub fn scale(&self) -> f32 {
        if self.rank == 0 {
            0.0
        } else {
            self.alpha / self.rank as f32
        }
    }

    /// Parse `TrainConfig::method` (`null` = defaults) and validate.
    pub fn from_method(v: &serde_json::Value) -> Result<LoraParams> {
        let p: LoraParams = if v.is_null() {
            LoraParams::default()
        } else {
            serde_json::from_value(v.clone())
                .map_err(|e| Error::InvalidInput(format!("lora parameters {v}: {e}")))?
        };
        p.validate()?;
        Ok(p)
    }

    pub fn validate(&self) -> Result<()> {
        if self.rank == 0 || self.rank > 4096 {
            return Err(Error::InvalidInput(format!(
                "lora rank {} (want 1..=4096)",
                self.rank
            )));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "lora alpha {} (want a positive finite value)",
                self.alpha
            )));
        }
        if self.dropout != 0.0 {
            return Err(Error::Unsupported(format!(
                "lora dropout {} (only 0 is implemented)",
                self.dropout
            )));
        }
        Ok(())
    }
}

/// One site's LoRA matrices on the host, row-major: `a` is `[rank, in_features]`, `b` is
/// `[out_features, rank]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSiteHost {
    pub site: String,
    pub in_features: usize,
    pub out_features: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// One site's LoRA matrices on a device.
#[derive(Debug, Clone)]
struct SiteTensors {
    in_features: usize,
    a: Tensor<2>,
    b: Tensor<2>,
}

/// The serving (and training) view of LoRA weights: an [`AdapterHook`].
#[derive(Debug)]
pub struct LoraHook {
    id: String,
    scale: f32,
    sites: BTreeMap<String, SiteTensors>,
}

impl LoraHook {
    /// The `α/r` scale applied to every delta.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// The sites this hook touches, sorted.
    pub fn sites(&self) -> Vec<String> {
        self.sites.keys().cloned().collect()
    }
}

impl AdapterHook for LoraHook {
    fn id(&self) -> &str {
        &self.id
    }

    fn delta(&self, site: &str, x: &Tensor<2>) -> Result<Option<Tensor<2>>> {
        let Some(p) = self.sites.get(site) else {
            return Ok(None);
        };
        let [_, cols] = x.dims();
        if cols != p.in_features {
            return Err(Error::InvalidInput(format!(
                "lora {}: site {site} has {} input features, the activation has {cols}",
                self.id, p.in_features
            )));
        }
        let h = x.clone().matmul(p.a.clone().transpose());
        Ok(Some(
            h.matmul(p.b.clone().transpose()).mul_scalar(self.scale),
        ))
    }
}

/// Upload one site's host matrices to `device`.
fn upload(s: &LoraSiteHost, rank: usize, device: &Device) -> Result<SiteTensors> {
    if s.a.len() != rank * s.in_features || s.b.len() != s.out_features * rank {
        return Err(Error::InvalidInput(format!(
            "lora site {}: A has {} values (want {rank}x{}), B has {} (want {}x{rank})",
            s.site,
            s.a.len(),
            s.in_features,
            s.b.len(),
            s.out_features
        )));
    }
    Ok(SiteTensors {
        in_features: s.in_features,
        a: Tensor::<2>::from_data(TensorData::new(s.a.clone(), [rank, s.in_features]), device),
        b: Tensor::<2>::from_data(TensorData::new(s.b.clone(), [s.out_features, rank]), device),
    })
}

fn f32_le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// sha256 of `bytes`, lower-case hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// The safetensors image of an adapter (deterministic: name order, sorted metadata).
pub fn tensors_image(name: &str, params: &LoraParams, sites: &[LoraSiteHost]) -> Result<Vec<u8>> {
    let mut tensors = BTreeMap::new();
    for s in sites {
        tensors.insert(
            format!("{PREFIX}{}{SUFFIX_A}", s.site),
            StTensor {
                dtype: "F32".into(),
                shape: vec![params.rank, s.in_features],
                data: f32_le(&s.a),
            },
        );
        tensors.insert(
            format!("{PREFIX}{}{SUFFIX_B}", s.site),
            StTensor {
                dtype: "F32".into(),
                shape: vec![s.out_features, params.rank],
                data: f32_le(&s.b),
            },
        );
    }
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    meta.insert("hh.method".to_string(), "lora".to_string());
    meta.insert("hh.name".to_string(), name.to_string());
    meta.insert("lora.rank".to_string(), params.rank.to_string());
    meta.insert("lora.alpha".to_string(), params.alpha.to_string());
    write_image(&tensors, &meta)
}

/// One parsed tensor of a tensors file: shape and values.
type LoadedTensor = Option<(Vec<usize>, Vec<f32>)>;

/// Per-site `(dL/dA, dL/dB)` on the device.
type DeviceGrads = Vec<(Tensor<2>, Tensor<2>)>;

/// A trained (or loaded) LoRA adapter.
pub struct LoraAdapter {
    name: String,
    params: LoraParams,
    sites: Vec<LoraSiteHost>,
    image: Vec<u8>,
    sha256: String,
    id: String,
    device: Device,
    hook: Arc<LoraHook>,
}

impl std::fmt::Debug for LoraAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraAdapter")
            .field("id", &self.id)
            .field("params", &self.params)
            .field("sites", &self.sites.len())
            .finish()
    }
}

impl LoraAdapter {
    /// Build from host matrices (validated); the tensors image and identity are computed here.
    pub fn from_host(
        name: &str,
        params: LoraParams,
        mut sites: Vec<LoraSiteHost>,
        device: &Device,
    ) -> Result<LoraAdapter> {
        sites.sort_by(|a, b| a.site.cmp(&b.site));
        let image = tensors_image(name, &params, &sites)?;
        LoraAdapter::assemble(name, params, sites, image, device)
    }

    fn assemble(
        name: &str,
        params: LoraParams,
        sites: Vec<LoraSiteHost>,
        image: Vec<u8>,
        device: &Device,
    ) -> Result<LoraAdapter> {
        params.validate()?;
        if name.is_empty() || name.contains(['@', '/', '\\']) || name.chars().any(char::is_control)
        {
            return Err(Error::InvalidInput(format!(
                "adapter name {name:?} (non-empty, no '@', '/', '\\' or control characters)"
            )));
        }
        if sites.is_empty() {
            return Err(Error::InvalidInput(format!(
                "adapter {name:?} has no sites"
            )));
        }
        for w in sites.windows(2) {
            if let [a, b] = w
                && a.site == b.site
            {
                return Err(Error::InvalidInput(format!(
                    "duplicate lora site {:?}",
                    a.site
                )));
            }
        }
        let mut tensors = BTreeMap::new();
        for s in &sites {
            if s.site.is_empty() || s.in_features == 0 || s.out_features == 0 {
                return Err(Error::InvalidInput(format!(
                    "lora site {:?} is {}x{}",
                    s.site, s.out_features, s.in_features
                )));
            }
            if let Some(bad) = s.a.iter().chain(&s.b).find(|v| !v.is_finite()) {
                return Err(Error::InvalidInput(format!(
                    "lora site {}: non-finite value {bad}",
                    s.site
                )));
            }
            tensors.insert(s.site.clone(), upload(s, params.rank, device)?);
        }
        let sha256 = sha256_hex(&image);
        let id = format!("{name}@sha256:{sha256}");
        let hook = Arc::new(LoraHook {
            id: id.clone(),
            scale: params.scale(),
            sites: tensors,
        });
        Ok(LoraAdapter {
            name: name.to_string(),
            params,
            sites,
            image,
            sha256,
            id,
            device: device.clone(),
            hook,
        })
    }

    /// Parse a tensors image (the bytes of `adapter_model.safetensors`). `fallback` supplies rank
    /// and alpha when the image's metadata lacks them (a foreign PEFT file: they live in
    /// `adapter_config.json`). The identity is the sha256 of exactly these bytes.
    pub fn from_image(
        image: Vec<u8>,
        fallback: Option<(String, LoraParams)>,
        device: &Device,
    ) -> Result<LoraAdapter> {
        let st = safetensors::SafeTensors::deserialize(&image)
            .map_err(|e| Error::Format(format!("lora tensors: {e}")))?;
        let (_, header) = safetensors::SafeTensors::read_metadata(&image)
            .map_err(|e| Error::Format(format!("lora tensors header: {e}")))?;
        let meta = header.metadata().clone().unwrap_or_default();
        if let Some(m) = meta.get("hh.method")
            && m != "lora"
        {
            return Err(Error::Format(format!(
                "adapter method {m:?}, expected \"lora\""
            )));
        }
        let (fb_name, fb_params) = match fallback {
            Some((n, p)) => (Some(n), Some(p)),
            None => (None, None),
        };
        let name = meta
            .get("hh.name")
            .cloned()
            .or(fb_name)
            .unwrap_or_else(|| "adapter".to_string());
        let rank = match meta.get("lora.rank") {
            Some(r) => r
                .parse::<usize>()
                .map_err(|_| Error::Format(format!("lora.rank {r:?}")))?,
            None => fb_params.map(|p| p.rank).ok_or_else(|| {
                Error::Format("lora tensors: no rank (metadata or config)".into())
            })?,
        };
        let alpha = match meta.get("lora.alpha") {
            Some(a) => a
                .parse::<f32>()
                .map_err(|_| Error::Format(format!("lora.alpha {a:?}")))?,
            None => fb_params.map(|p| p.alpha).ok_or_else(|| {
                Error::Format("lora tensors: no alpha (metadata or config)".into())
            })?,
        };
        let params = LoraParams {
            rank,
            alpha,
            dropout: 0.0,
        };
        params.validate()?;

        let mut found: BTreeMap<String, (LoadedTensor, LoadedTensor)> = BTreeMap::new();
        for (key, view) in st.tensors() {
            let body = key.strip_prefix(PREFIX).ok_or_else(|| {
                Error::Format(format!("lora tensor {key:?}: no {PREFIX:?} prefix"))
            })?;
            let (site, is_a) = if let Some(s) = body.strip_suffix(SUFFIX_A) {
                (s, true)
            } else if let Some(s) = body.strip_suffix(SUFFIX_B) {
                (s, false)
            } else {
                return Err(Error::Format(format!(
                    "lora tensor {key:?}: not a lora_A / lora_B weight"
                )));
            };
            if view.dtype() != safetensors::Dtype::F32 {
                return Err(Error::Unsupported(format!(
                    "lora tensor {key:?}: dtype {:?} (F32 only)",
                    view.dtype()
                )));
            }
            let shape = view.shape().to_vec();
            if shape.len() != 2 {
                return Err(Error::Format(format!(
                    "lora tensor {key:?}: shape {shape:?}"
                )));
            }
            let (words, _) = view.data().as_chunks::<4>();
            let vals: Vec<f32> = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
            let slot = found.entry(site.to_string()).or_default();
            let entry = if is_a { &mut slot.0 } else { &mut slot.1 };
            *entry = Some((shape, vals));
        }
        let mut sites = Vec::with_capacity(found.len());
        for (site, (a, b)) in found {
            let (Some((sa, a)), Some((sb, b))) = (a, b) else {
                return Err(Error::Format(format!(
                    "lora site {site:?}: needs both lora_A and lora_B"
                )));
            };
            if sa[0] != rank || sb[1] != rank {
                return Err(Error::Format(format!(
                    "lora site {site:?}: A {sa:?} / B {sb:?} do not have rank {rank}"
                )));
            }
            sites.push(LoraSiteHost {
                site,
                in_features: sa[1],
                out_features: sb[0],
                a,
                b,
            });
        }
        LoraAdapter::assemble(&name, params, sites, image, device)
    }

    /// Load a directory written by [`Adapter::save`] (or a bare tensors file).
    pub fn load(path: &Path, device: &Device) -> Result<LoraAdapter> {
        let (file, config) = if path.is_dir() {
            (path.join(TENSORS_FILE), Some(path.join(CONFIG_FILE)))
        } else {
            (path.to_path_buf(), None)
        };
        let image = std::fs::read(&file).map_err(|e| Error::io(file.display().to_string(), e))?;
        let fallback = match config {
            Some(c) if c.is_file() => Some(read_config(&c)?),
            _ => None,
        };
        LoraAdapter::from_image(image, fallback, device)
    }

    pub fn params(&self) -> &LoraParams {
        &self.params
    }

    /// Host matrices, sorted by site.
    pub fn host_sites(&self) -> &[LoraSiteHost] {
        &self.sites
    }

    /// The tensors file bytes (what [`Adapter::save`] writes and [`Adapter::sha256`] hashes).
    pub fn image(&self) -> &[u8] {
        &self.image
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The same adapter on another device (identity unchanged).
    pub fn to_device(&self, device: &Device) -> Result<LoraAdapter> {
        LoraAdapter::assemble(
            &self.name,
            self.params,
            self.sites.clone(),
            self.image.clone(),
            device,
        )
    }

    /// The typed hook.
    pub fn lora_hook(&self) -> Arc<LoraHook> {
        Arc::clone(&self.hook)
    }

    /// The PEFT `adapter_config.json` (deterministic key order).
    pub fn peft_config(&self) -> serde_json::Value {
        serde_json::json!({
            "peft_type": "LORA",
            "r": self.params.rank,
            "lora_alpha": self.params.alpha,
            "lora_dropout": self.params.dropout,
            "target_modules": self.sites.iter().map(|s| s.site.clone()).collect::<Vec<_>>(),
            "bias": "none",
            "fan_in_fan_out": false,
            "inference_mode": true,
            "hh": {
                "method": "lora",
                "name": self.name,
                "sha256": self.sha256,
            },
        })
    }
}

/// Rank, alpha and name from a PEFT `adapter_config.json`.
fn read_config(path: &Path) -> Result<(String, LoraParams)> {
    let text =
        std::fs::read_to_string(path).map_err(|e| Error::io(path.display().to_string(), e))?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
    if let Some(t) = v.get("peft_type").and_then(|t| t.as_str())
        && t != "LORA"
    {
        return Err(Error::Format(format!(
            "{}: peft_type {t:?}, expected \"LORA\"",
            path.display()
        )));
    }
    let rank = v
        .get("r")
        .and_then(|r| r.as_u64())
        .ok_or_else(|| Error::Format(format!("{}: no integer \"r\"", path.display())))?;
    let alpha = v
        .get("lora_alpha")
        .and_then(|a| a.as_f64())
        .ok_or_else(|| Error::Format(format!("{}: no \"lora_alpha\"", path.display())))?;
    let name = v
        .pointer("/hh/name")
        .and_then(|n| n.as_str())
        .unwrap_or("adapter")
        .to_string();
    let rank = usize::try_from(rank)
        .map_err(|_| Error::Format(format!("{}: r = {rank}", path.display())))?;
    Ok((
        name,
        LoraParams {
            rank,
            alpha: alpha as f32,
            dropout: 0.0,
        },
    ))
}

/// Write `bytes` to `path` atomically (temp file + rename).
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp: PathBuf = path.to_path_buf();
    tmp.set_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| Error::io(tmp.display().to_string(), e))?;
    std::fs::rename(&tmp, path).map_err(|e| Error::io(path.display().to_string(), e))
}

impl Adapter for LoraAdapter {
    fn method(&self) -> &'static str {
        "lora"
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn sha256(&self) -> &str {
        &self.sha256
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn sites(&self) -> Vec<String> {
        self.sites.iter().map(|s| s.site.clone()).collect()
    }

    fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
        write_atomic(&dir.join(TENSORS_FILE), &self.image)?;
        let mut cfg = serde_json::to_vec_pretty(&self.peft_config())
            .map_err(|e| Error::Internal(format!("adapter config: {e}")))?;
        cfg.push(b'\n');
        write_atomic(&dir.join(CONFIG_FILE), &cfg)
    }

    fn hook(&self) -> Arc<dyn AdapterHook> {
        self.hook.clone()
    }
}

/// Deterministic xorshift64* (host-side init, identical on every backend and platform).
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng((seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-bound, bound)`.
    fn uniform(&mut self, bound: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (u * 2.0 - 1.0) * bound
    }
}

/// One trainable site: leaves on the autodiff device + AdamW states.
struct TrainSite {
    info: LinearSite,
    a: Tensor<2>,
    b: Tensor<2>,
    state_a: Option<AdamWState<2>>,
    state_b: Option<AdamWState<2>>,
}

/// Gradients of one site (host copies), from [`LoraTrainer::gradients`].
#[derive(Debug, Clone, PartialEq)]
pub struct SiteGrads {
    pub site: String,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// The LoRA training loop, step by step (what [`Lora::train`] drives; tests use it directly).
pub struct LoraTrainer<'m> {
    model: &'m dyn Trainable,
    cfg: TrainConfig,
    params: LoraParams,
    device: Device,
    sites: Vec<TrainSite>,
    optim: AdamW,
    step: usize,
    cursor: DataCursor,
    random: Rng,
}

impl std::fmt::Debug for LoraTrainer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraTrainer")
            .field("params", &self.params)
            .field("sites", &self.sites.len())
            .field("step", &self.step)
            .finish()
    }
}

fn to_host(t: Tensor<2>) -> Result<Vec<f32>> {
    t.without_autodiff()
        .into_data()
        .try_into_vec_as::<f32>()
        .map_err(|e| Error::Backend(format!("tensor download: {e:?}")))
}

impl<'m> LoraTrainer<'m> {
    /// Select the target sites, check the gradient path, initialise `A` (seeded) and `B = 0`.
    pub fn new(model: &'m dyn Trainable, cfg: &TrainConfig) -> Result<LoraTrainer<'m>> {
        let params = LoraParams::from_method(&cfg.method)?;
        cfg.validate_optimizer()?;
        if let Some(g) = cfg.max_grad_norm
            && !(g.is_finite() && g > 0.0)
        {
            return Err(Error::InvalidInput(format!("max_grad_norm {g}")));
        }
        if cfg.batch_size == 0 {
            return Err(Error::InvalidInput("batch_size 0".into()));
        }
        let all = model.linear_sites();
        let chosen = select_sites(&all, &cfg.targets)?;
        check_gradient_path(model, &chosen)?;

        let device = model.device().autodiff();
        let mut rng = Rng::new(cfg.seed);
        let mut sites = Vec::with_capacity(chosen.len());
        for info in chosen {
            let r = params.rank;
            let bound = 1.0 / (info.in_features as f32).sqrt();
            let a: Vec<f32> = (0..r * info.in_features)
                .map(|_| rng.uniform(bound))
                .collect();
            let a = Tensor::<2>::from_data(TensorData::new(a, [r, info.in_features]), &device)
                .require_grad();
            let b = Tensor::<2>::zeros([info.out_features, r], &device).require_grad();
            sites.push(TrainSite {
                info,
                a,
                b,
                state_a: None,
                state_b: None,
            });
        }
        let optim = AdamWConfig::new()
            .with_weight_decay(cfg.weight_decay as f32)
            .build();
        Ok(LoraTrainer {
            model,
            cfg: cfg.clone(),
            params,
            device,
            sites,
            optim,
            step: 0,
            cursor: DataCursor {
                batch: 0,
                accumulated: 0,
            },
            random: rng,
        })
    }

    pub fn params(&self) -> &LoraParams {
        &self.params
    }

    /// The adapted sites, in the model's forward order.
    pub fn sites(&self) -> Vec<LinearSite> {
        self.sites.iter().map(|s| s.info.clone()).collect()
    }

    /// Steps taken so far.
    pub fn steps_done(&self) -> usize {
        self.step
    }

    /// A hook over the current (autodiff) parameters.
    fn train_hook(&self) -> Arc<dyn AdapterHook> {
        let sites = self
            .sites
            .iter()
            .map(|s| {
                (
                    s.info.site.clone(),
                    SiteTensors {
                        in_features: s.info.in_features,
                        a: s.a.clone(),
                        b: s.b.clone(),
                    },
                )
            })
            .collect();
        Arc::new(LoraHook {
            id: format!("{}@training:{}", self.cfg.name, self.step),
            scale: self.params.scale(),
            sites,
        })
    }

    /// Mean loss over `batches` with the current parameters, on the autodiff device.
    fn loss(&self, batches: &[&TrainBatch]) -> Result<Tensor<1>> {
        if batches.is_empty() {
            return Err(Error::InvalidInput("no training batches".into()));
        }
        let hook = self.train_hook();
        let mut total: Option<Tensor<1>> = None;
        for b in batches {
            let l = self.model.loss(b, &hook)?;
            if l.dims() != [1] {
                return Err(Error::Internal(format!(
                    "model loss has shape {:?}, expected [1]",
                    l.dims()
                )));
            }
            total = Some(match total {
                None => l,
                Some(t) => t + l,
            });
        }
        let total = total.ok_or_else(|| Error::Internal("empty loss".into()))?;
        Ok(total.div_scalar(batches.len() as f64))
    }

    /// Loss and per-tensor gradients for `batches` (no update).
    fn loss_and_grads(&self, batches: &[&TrainBatch]) -> Result<(f64, DeviceGrads)> {
        let loss = self.loss(batches)?;
        if !loss.is_tracked() {
            return Err(Error::Internal(
                "the loss does not depend on the adapter (no autodiff graph): the model never applied the hook"
                    .into(),
            ));
        }
        let grads = loss.backward();
        let value = loss
            .without_autodiff()
            .into_data()
            .try_into_vec_as::<f32>()
            .map_err(|e| Error::Backend(format!("loss download: {e:?}")))?
            .first()
            .copied()
            .ok_or_else(|| Error::Internal("empty loss tensor".into()))?;
        if !value.is_finite() {
            return Err(Error::Internal(format!(
                "non-finite loss {value} at step {}",
                self.step
            )));
        }
        let mut out = Vec::with_capacity(self.sites.len());
        for s in &self.sites {
            let (Some(ga), Some(gb)) = (s.a.grad(&grads), s.b.grad(&grads)) else {
                return Err(Error::Internal(format!(
                    "site {} received no gradient: the model's forward never applied the adapter there",
                    s.info.site
                )));
            };
            out.push((ga, gb));
        }
        Ok((value as f64, out))
    }

    /// Gradients of the mean loss over `batches` w.r.t. every `A` and `B`, on the host.
    pub fn gradients(&self, batches: &[&TrainBatch]) -> Result<(f64, Vec<SiteGrads>)> {
        guard::catch("lora gradients", || {
            let (loss, grads) = self.loss_and_grads(batches)?;
            let mut out = Vec::with_capacity(grads.len());
            for (s, (ga, gb)) in self.sites.iter().zip(grads) {
                out.push(SiteGrads {
                    site: s.info.site.clone(),
                    a: to_host(ga)?,
                    b: to_host(gb)?,
                });
            }
            Ok((loss, out))
        })
    }

    /// One optimiser step on `batches` (their mean loss). On `Err` the trainer must be dropped.
    pub fn step(&mut self, batches: &[&TrainBatch]) -> Result<StepReport> {
        guard::catch("lora training step", || {
            let (loss, grads) = self.loss_and_grads(batches)?;
            let mut sq = 0.0f64;
            for (ga, gb) in &grads {
                for g in [ga, gb] {
                    let v = g
                        .clone()
                        .square()
                        .sum()
                        .into_data()
                        .try_into_vec_as::<f32>()
                        .map_err(|e| Error::Backend(format!("grad norm: {e:?}")))?;
                    sq += v.first().copied().unwrap_or(0.0) as f64;
                }
            }
            let grad_norm = sq.sqrt();
            if !grad_norm.is_finite() {
                return Err(Error::Internal(format!(
                    "non-finite gradient norm at step {}",
                    self.step
                )));
            }
            let clip = match self.cfg.max_grad_norm {
                Some(max) if grad_norm > max => Some(max / grad_norm),
                _ => None,
            };
            let lr = self.cfg.learning_rate;
            for (s, (ga, gb)) in self.sites.iter_mut().zip(grads) {
                let (ga, gb) = match clip {
                    Some(c) => (ga.mul_scalar(c), gb.mul_scalar(c)),
                    None => (ga, gb),
                };
                let (a, st) =
                    self.optim
                        .step(lr, s.a.clone().without_autodiff(), ga, s.state_a.take());
                s.a = a.autodiff().require_grad();
                s.state_a = st;
                let (b, st) =
                    self.optim
                        .step(lr, s.b.clone().without_autodiff(), gb, s.state_b.take());
                s.b = b.autodiff().require_grad();
                s.state_b = st;
            }
            let report = StepReport {
                step: self.step,
                loss,
                grad_norm,
            };
            self.step += 1;
            self.cursor = DataCursor {
                batch: self.cursor.batch + batches.len(),
                accumulated: (self.cursor.accumulated + batches.len()) % self.cfg.batch_size,
            };
            Ok(report)
        })
    }

    /// The current parameters on the host, in forward order.
    pub fn host_sites(&self) -> Result<Vec<LoraSiteHost>> {
        self.sites
            .iter()
            .map(|s| {
                Ok(LoraSiteHost {
                    site: s.info.site.clone(),
                    in_features: s.info.in_features,
                    out_features: s.info.out_features,
                    a: to_host(s.a.clone())?,
                    b: to_host(s.b.clone())?,
                })
            })
            .collect()
    }

    /// The trained adapter, served on the model's (plain) device.
    pub fn adapter(&self) -> Result<LoraAdapter> {
        LoraAdapter::from_host(
            &self.cfg.name,
            self.params,
            self.host_sites()?,
            &self.model.device(),
        )
    }

    /// The autodiff device the parameters live on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The data cursor: batches consumed and position in the current accumulation group.
    pub fn cursor(&self) -> DataCursor {
        self.cursor
    }

    /// A checkpoint of the current state: the adapter in PEFT layout, the AdamW moments, the
    /// step count, the random-source state, the data cursor and the settings hash. A job that
    /// pauses here and resumes here continues without drift.
    pub fn checkpoint(&self) -> Result<TrainCheckpoint> {
        guard::catch("lora checkpoint", || {
            let adapter = self.adapter()?;
            let mut moments = Vec::with_capacity(adapter.host_sites().len());
            for host in adapter.host_sites() {
                let site = self
                    .sites
                    .iter()
                    .find(|entry| entry.info.site == host.site)
                    .ok_or_else(|| {
                        Error::Internal(format!("site {} has no training state", host.site))
                    })?;
                let (Some(first_state), Some(second_state)) =
                    (site.state_a.as_ref(), site.state_b.as_ref())
                else {
                    return Err(Error::InvalidInput(format!(
                        "site {} has no optimizer state",
                        host.site
                    )));
                };
                moments.push(SiteMoments {
                    site: host.site.clone(),
                    first_tensor: TensorMoments::from_state(first_state, site.a.dims())?,
                    second_tensor: TensorMoments::from_state(second_state, site.b.dims())?,
                });
            }
            Ok(TrainCheckpoint {
                adapter: Some(adapter),
                moments,
                steps: self.step,
                random_state: self.random.0,
                cursor: self.cursor,
                spec_hash: TrainCheckpoint::spec_hash(&self.cfg)?,
            })
        })
    }

    /// Resume a paused job from a checkpoint directory written by [`TrainCheckpoint::save`].
    /// A settings-hash mismatch with the trainer's settings is [`Error::InvalidInput`].
    pub fn resume(&mut self, dir: &Path) -> Result<()> {
        guard::catch("lora resume", || {
            let loaded = TrainCheckpoint::load(dir, &self.device)?;
            let want = TrainCheckpoint::spec_hash(&self.cfg)?;
            if loaded.spec_hash != want {
                return Err(Error::InvalidInput(format!(
                    "checkpoint settings hash {} differs from this trainer's {}",
                    loaded.spec_hash, want
                )));
            }
            let Some(adapter) = loaded.adapter.as_ref() else {
                return Err(Error::Internal("checkpoint carries no adapter".into()));
            };
            let rank = self.params.rank;
            for site in self.sites.iter_mut() {
                let host = adapter
                    .host_sites()
                    .iter()
                    .find(|host| host.site == site.info.site)
                    .ok_or_else(|| {
                        Error::InvalidInput(format!("no checkpoint site {}", site.info.site))
                    })?;
                let moments = loaded
                    .moments
                    .iter()
                    .find(|entry| entry.site == site.info.site)
                    .ok_or_else(|| {
                        Error::InvalidInput(format!("no optimizer state for {}", site.info.site))
                    })?;
                site.a = Tensor::<2>::from_data(
                    TensorData::new(host.a.clone(), [rank, host.in_features]),
                    &self.device,
                )
                .require_grad();
                site.b = Tensor::<2>::from_data(
                    TensorData::new(host.b.clone(), [host.out_features, rank]),
                    &self.device,
                )
                .require_grad();
                site.state_a = Some(moments.first_tensor.to_state(&self.device)?);
                site.state_b = Some(moments.second_tensor.to_state(&self.device)?);
            }
            self.step = loaded.steps;
            self.cursor = loaded.cursor;
            self.random.0 = loaded.random_state;
            Ok(())
        })
    }
}

/// Every site from the first adapted one onwards (forward order) must carry gradients to its
/// input, or the adapters before it would train on truncated gradients.
fn check_gradient_path(model: &dyn Trainable, chosen: &[LinearSite]) -> Result<()> {
    let mut seen_first = false;
    let mut bad: Vec<String> = Vec::new();
    model.visit_linears(&mut |l| {
        let is_target = chosen.iter().any(|c| c.site == l.site());
        if seen_first && !l.kernel().input_differentiable() {
            bad.push(format!(
                "{} ({})",
                l.site(),
                konyok_core::Plugin::id(l.kernel())
            ));
        }
        if is_target {
            seen_first = true;
        }
    });
    if bad.is_empty() {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "these sites downstream of an adapted site run kernels that cut the autodiff graph, so \
             earlier adapters would get truncated gradients: {bad:?}. Build the model with \
             LinearFactory::with_force(Some({:?})) for training, or adapt only sites after them.",
            crate::kernel::QMatmulAutodiff::ID
        )))
    }
}

/// The LoRA method plugin.
#[derive(Debug)]
pub struct Lora;

impl Plugin for Lora {
    fn id(&self) -> &'static str {
        "lora"
    }
    fn description(&self) -> &'static str {
        "low-rank adapters on linear sites (burn autodiff, AdamW, PEFT safetensors)"
    }
}

impl FineTuneMethod for Lora {
    fn train(
        &self,
        model: &dyn Trainable,
        batches: &[TrainBatch],
        cfg: &TrainConfig,
        on_step: &mut dyn FnMut(&StepReport),
    ) -> Result<Box<dyn Adapter>> {
        if batches.is_empty() {
            return Err(Error::InvalidInput("no training batches".into()));
        }
        let mut trainer = LoraTrainer::new(model, cfg)?;
        let n = cfg.batch_size;
        for step in 0..cfg.steps {
            let group: Vec<&TrainBatch> = (0..n)
                .map(|i| &batches[(step * n + i) % batches.len()])
                .collect();
            let report = trainer.step(&group)?;
            on_step(&report);
        }
        Ok(Box::new(trainer.adapter()?))
    }

    fn load(&self, path: &Path, device: &Device) -> Result<Box<dyn Adapter>> {
        Ok(Box::new(LoraAdapter::load(path, device)?))
    }
}

register!(FineTuneRegistry, Lora);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_and_registry() {
        assert_eq!(LoraParams::default().scale(), 2.0);
        assert!(FineTuneRegistry::get("lora").is_some());
    }

    #[test]
    fn params_parse_and_validate() {
        let p = LoraParams::from_method(&serde_json::json!({"rank": 4, "alpha": 8})).unwrap();
        assert_eq!((p.rank, p.alpha, p.scale()), (4, 8.0, 2.0));
        assert!(LoraParams::from_method(&serde_json::json!({"rank": 0})).is_err());
        assert!(LoraParams::from_method(&serde_json::json!({"alpha": -1})).is_err());
        assert!(LoraParams::from_method(&serde_json::json!({"rnak": 4})).is_err());
        let e = LoraParams::from_method(&serde_json::json!({"dropout": 0.1})).unwrap_err();
        assert_eq!(e.kind(), konyok_core::ErrorKind::Unsupported);
        assert_eq!(
            LoraParams::from_method(&serde_json::Value::Null).unwrap(),
            LoraParams::default()
        );
    }

    #[test]
    fn rng_is_deterministic_and_bounded() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..1000 {
            let (x, y) = (a.uniform(0.5), b.uniform(0.5));
            assert_eq!(x.to_bits(), y.to_bits());
            assert!((-0.5..0.5).contains(&x));
        }
        assert_ne!(Rng::new(1).next_u64(), Rng::new(2).next_u64());
    }
}
