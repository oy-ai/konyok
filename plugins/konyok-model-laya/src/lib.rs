// SPDX-License-Identifier: Apache-2.0

//! Laya plugin: the S1 decider behind `/v1/systemone` (milestone M1a).
//!
//! Reference implementation: `laya[serve]==0.3.10` inside image `laya-reference:0.3.10`
//! (`/usr/local/lib/python3.12/site-packages/laya/`: `serve.py` routes, `router.py` checkpoint
//! routing, `lang.py` script/stopword language detection, `common.py` `DecisionModel` +
//! `build_sequence`, `agent.py` post-processing) on torch 2.14.1 CPU / transformers 5.19.0. The port
//! matches it per DoD L1 on the golden corpus `golden/laya/` (token ids and routing identical,
//! probabilities within 1e-3, same JSON fields).
//!
//! Modules:
//! * [`py`]: the CPython semantics the reference relies on (Unicode predicates from Python's own
//!   tables, `json.dumps`, `repr`, `round`);
//! * [`lang`] + [`router`]: checkpoint routing, line for line;
//! * [`question`]: question validation, option texts, `build_sequence`;
//! * [`encoder`] (ModernBERT), [`head`] (decision head), [`attn`] (varlen self-attention), on
//!   konyok-graph blocks (`Linear`, `LayerNorm`, `Embedding`, `GluFfn`) and konyok-attn kernels;
//! * [`checkpoint`]: one checkpoint (english = snapshot root, multilingual = `multilingual/`, each its
//!   own `WeightSource`); [`calibration`]: temperatures; [`answer`]: post-processing;
//! * [`service`]: the loaded model ([`ServiceModel`](konyok_graph::ServiceModel) `systemone`);
//!   [`systemone`]: the `ApiPlugin` mounting `POST /v1/systemone` and `GET /v1/systemone/health`;
//! * [`train`]: `konyok_train::Trainable` over one checkpoint's sites (head LoRA).
//!
//! Numerics: fp32 compute from F16 weights (`TorchF32`; matmuls on `qmatmul_dense`), exact-erf GELU,
//! SDPA through konyok-attn (`attn_burn` on Flex), HF rotary convention.

pub mod answer;
pub mod attn;
pub mod calibration;
pub mod checkpoint;
pub mod encoder;
pub mod head;
pub mod knobs;
pub mod lang;
pub mod profile;
pub mod py;
pub mod question;
pub mod router;
pub mod service;
pub mod systemone;
pub mod train;
pub mod weights;

use checkpoint::LayaCheckpoint;
use konyok_core::{Bytes, Error, Plugin, Result, register};
use konyok_graph::{
    ArchRegistry, EstimateRequest, LoadRequest, Model, ModelArch, ModelInfo, detect_arch,
};
use konyok_loader::ArchSpec;
use konyok_loader::source::WeightSource;
use konyok_ops::{KernelCtx, NumericsProfile};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

konyok_core::plugin_anchor!();

/// The embedded architecture description.
pub const SPEC_TOML: &str = include_str!("../arch/laya.toml");

/// The second checkpoint's directory inside the snapshot.
pub const MULTILINGUAL_DIR: &str = "multilingual";

static SPEC: OnceLock<std::result::Result<ArchSpec, String>> = OnceLock::new();

/// The Laya architecture plugin.
#[derive(Debug)]
pub struct Laya;

impl Plugin for Laya {
    fn id(&self) -> &'static str {
        "laya"
    }
    fn description(&self) -> &'static str {
        "Laya S1 decider: ModernBERT/mmBERT encoder + decision head, routed per request"
    }
}

fn snapshot_dir(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent().map(Path::to_path_buf).unwrap_or_default()
    }
}

/// A second checkpoint: its directory, weight source and resolved spec.
type Opened = (
    PathBuf,
    Arc<dyn WeightSource>,
    konyok_loader::arch::ResolvedArch,
);

/// The multilingual checkpoint of a snapshot, opened as its own weight source, when present.
fn open_multilingual(root: &Path) -> Result<Option<Opened>> {
    let dir = snapshot_dir(root).join(MULTILINGUAL_DIR);
    if !dir.join("rl_agent_config.json").is_file() {
        return Ok(None);
    }
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&dir)?);
    let arch = detect_arch(source.metadata())?;
    if arch.id() != "laya" {
        return Err(Error::Format(format!(
            "{}: detected as {}, expected a laya checkpoint",
            dir.display(),
            arch.id()
        )));
    }
    let resolved = arch.resolve(source.as_ref())?;
    Ok(Some((dir, source, resolved)))
}

/// Device bytes of one checkpoint once loaded: every tensor at F32 except the token embedding,
/// which stays in its stored form (F16 rows decoded per lookup).
pub(crate) fn checkpoint_estimate(
    source: &dyn WeightSource,
    resolved: &konyok_loader::arch::ResolvedArch,
) -> Result<u64> {
    let emb = resolved
        .tensors
        .get("tok_embeddings")
        .map(|t| t.name.as_str());
    let mut total = 0u64;
    for name in source.tensor_names() {
        let t = source.tensor(&name)?;
        let elems: u64 = t.shape.iter().map(|&d| d as u64).product();
        total = total.saturating_add(if Some(name.as_str()) == emb {
            t.bytes.len() as u64
        } else {
            4 * elems
        });
    }
    Ok(total)
}

/// sha256 over both checkpoints' weight files: the sorted lines `"<relative file>  <sha256>\n"`
/// (the shard rule of `WeightSource::weights_sha256`, ARCHITECTURE.md §6.1).
pub fn combined_sha256(english: &str, multilingual: Option<&str>) -> String {
    let mut lines = vec![format!("model.safetensors  {english}\n")];
    if let Some(m) = multilingual {
        lines.push(format!("{MULTILINGUAL_DIR}/model.safetensors  {m}\n"));
    }
    lines.sort();
    let mut h = Sha256::new();
    for l in &lines {
        h.update(l.as_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Build the Laya model (both checkpoints) from a load request.
pub fn load_laya(req: LoadRequest<'_>) -> Result<service::LayaModel> {
    let numerics = match req.options.numerics {
        p @ (NumericsProfile::TorchF32 | NumericsProfile::F32) => p,
        other => {
            return Err(Error::Unsupported(format!(
                "laya computes fp32 as its torch reference (TorchF32 / F32), not {other:?}"
            )));
        }
    };
    let kctx = KernelCtx {
        caps: req.caps,
        numerics,
    };
    let qforce = req.options.kernel_force.get("qmatmul").cloned();
    let aforce = req
        .options
        .kernel_force
        .get("attention")
        .map(String::as_str);
    let english = LayaCheckpoint::load(
        req.path,
        req.source.clone(),
        &req.resolved,
        &req.device,
        kctx,
        qforce.clone(),
        aforce,
    )?;
    let multilingual = match open_multilingual(req.path)? {
        Some((dir, source, resolved)) => Some(LayaCheckpoint::load(
            &dir,
            source,
            &resolved,
            &req.device,
            kctx,
            qforce,
            aforce,
        )?),
        None => None,
    };
    let sha = combined_sha256(
        &english.weights_sha256,
        multilingual.as_ref().map(|m| m.weights_sha256.as_str()),
    );
    let info = ModelInfo {
        arch: "laya".into(),
        family: req.resolved.family,
        n_layers: english.encoder.cfg.n_layer,
        vocab_size: Some(english.encoder.cfg.vocab),
        n_ctx_train: Some(english.max_len),
        weights_sha256: Some(sha),
        numerics,
    };
    Ok(service::LayaModel {
        english,
        multilingual,
        info,
        device: format!("{:?}", req.device),
    })
}

/// Open a Laya snapshot directory on `device` directly (tests, benches, tools): open → detect →
/// resolve → [`load_laya`].
pub fn open(
    path: &Path,
    device: &str,
    options: &konyok_graph::LoadOptions,
) -> Result<service::LayaModel> {
    let spec: konyok_backend::DeviceSpec = device.parse()?;
    let (device, caps) = konyok_backend::open_with_caps(&spec)?;
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(path)?);
    let arch = detect_arch(source.metadata())?;
    if arch.id() != "laya" {
        return Err(Error::Format(format!(
            "{}: detected as {}, not laya",
            path.display(),
            arch.id()
        )));
    }
    let resolved = arch.resolve(source.as_ref())?;
    load_laya(LoadRequest {
        path,
        source,
        resolved,
        transforms: Default::default(),
        device,
        caps,
        options,
    })
}

impl ModelArch for Laya {
    fn spec(&self) -> Result<&ArchSpec> {
        SPEC.get_or_init(|| ArchSpec::from_toml(SPEC_TOML).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| Error::Internal(format!("embedded laya spec: {e}")))
    }

    fn resolve(&self, src: &dyn WeightSource) -> Result<konyok_loader::arch::ResolvedArch> {
        konyok_graph::resolve_builtin_mdf(self.id(), src)
    }

    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        Ok(Box::new(load_laya(req)?))
    }

    /// Both checkpoints at F32 (the files are F16: x2), the embeddings at their stored size.
    fn estimate_bytes(&self, req: &EstimateRequest<'_>) -> Result<Bytes> {
        let mut total = checkpoint_estimate(req.source, req.resolved)?;
        if let Some((_, source, resolved)) = open_multilingual(req.path)? {
            total = total.saturating_add(checkpoint_estimate(source.as_ref(), &resolved)?);
        }
        Ok(Bytes(total))
    }
}

register!(ArchRegistry, Laya);

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_loader::source::{MetaValue, Metadata};

    fn english_meta() -> Metadata {
        let mut m = Metadata::default();
        let mut put = |k: &str, v: MetaValue| {
            m.0.insert(k.to_string(), v);
        };
        put(
            "hf.encoder.config.model_type",
            MetaValue::Str("modernbert".into()),
        );
        for (k, v) in [
            ("num_hidden_layers", 28u64),
            ("hidden_size", 1024),
            ("num_attention_heads", 16),
            ("intermediate_size", 2624),
            ("vocab_size", 50368),
            ("global_attn_every_n_layers", 3),
            ("local_attention", 128),
            ("pad_token_id", 50283),
        ] {
            put(&format!("hf.encoder.config.{k}"), MetaValue::UInt(v));
        }
        put("hf.encoder.config.norm_eps", MetaValue::Float(1e-5));
        put(
            "hf.encoder.config.rope_parameters.full_attention.rope_theta",
            MetaValue::Float(160000.0),
        );
        put(
            "hf.encoder.config.rope_parameters.sliding_attention.rope_theta",
            MetaValue::Float(10000.0),
        );
        put("hf.rl_agent_config.head_layers", MetaValue::UInt(2));
        put("hf.rl_agent_config.max_len", MetaValue::UInt(512));
        put("hf.rl_agent_config.head_max_len", MetaValue::UInt(192));
        put(
            "hf.rl_agent_config.temperature",
            MetaValue::Array(vec![MetaValue::Float(1.0)]),
        );
        m
    }

    #[test]
    fn spec_resolves_modernbert_large() {
        let a = ArchRegistry::require("laya").unwrap();
        let spec = a.spec().unwrap();
        assert!(spec.matches(&english_meta()));
        let r = spec.resolve(&english_meta()).unwrap();
        assert_eq!(r.layers.len(), 28);
        let global: Vec<usize> = r
            .layers
            .iter()
            .filter(|l| l.kind == "global")
            .map(|l| l.index)
            .collect();
        assert_eq!(&global[..4], &[0, 3, 6, 9]);
        assert!(r.layers[0].tensors["attn_norm"].optional);
        assert_eq!(
            r.layers[5].tensors["wqkv"].name,
            "encoder.layers.5.attn.Wqkv.weight"
        );
        assert_eq!(r.hp_f64("rope_theta_local").unwrap(), 10000.0);
    }

    #[test]
    fn combined_sha_is_order_independent_lines() {
        let a = combined_sha256("aa", Some("bb"));
        assert_eq!(a.len(), 64);
        assert_ne!(a, combined_sha256("aa", None));
    }
}
