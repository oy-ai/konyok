// SPDX-License-Identifier: Apache-2.0

//! Ollama registry (OCI distribution API): the manifest of `<namespace>/<name>:<tag>` and its GGUF
//! layer (`application/vnd.ollama.image.model`), plus the read-only view of a local Ollama store
//! (`~/.ollama/models`: `manifests/registry.ollama.ai/<ns>/<name>/<tag>`, `blobs/sha256-<hex>`).
//!
//! * `GET {registry}/v2/{ns}/{name}/manifests/{tag}` (Accept: the docker v2 manifest type)
//! * `GET {registry}/v2/{ns}/{name}/blobs/sha256:<hex>` -> usually a redirect to the CDN

use crate::error::{PullError, Result};
use crate::http::Client;
use std::path::{Path, PathBuf};

pub(crate) const MANIFEST_ACCEPT: &str = "application/vnd.docker.distribution.manifest.v2+json";
const MODEL_LAYER: &str = "application/vnd.ollama.image.model";

/// The model layer of a manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelLayer {
    /// Lower-case hex of `sha256:<hex>`.
    pub sha256: String,
    pub size: u64,
}

fn parse_manifest(v: &serde_json::Value, what: &str) -> Result<ModelLayer> {
    let layers = v
        .get("layers")
        .and_then(|l| l.as_array())
        .ok_or_else(|| PullError::Protocol(format!("{what}: manifest without layers")))?;
    let layer = layers
        .iter()
        .find(|l| l.get("mediaType").and_then(|m| m.as_str()) == Some(MODEL_LAYER))
        .ok_or_else(|| {
            PullError::NotFound(format!("{what}: no GGUF model layer ({MODEL_LAYER})"))
        })?;
    let digest = layer
        .get("digest")
        .and_then(|d| d.as_str())
        .unwrap_or_default();
    let hexpart = digest
        .strip_prefix("sha256:")
        .filter(|h| h.len() == 64 && h.chars().all(|c| c.is_ascii_hexdigit()))
        .ok_or_else(|| PullError::Protocol(format!("{what}: bad layer digest {digest:?}")))?;
    let size = layer
        .get("size")
        .and_then(|s| s.as_u64())
        .ok_or_else(|| PullError::Protocol(format!("{what}: layer without size")))?;
    Ok(ModelLayer {
        sha256: hexpart.to_ascii_lowercase(),
        size,
    })
}

pub(crate) fn manifest(
    client: &Client,
    registry: &str,
    ns: &str,
    name: &str,
    tag: &str,
) -> Result<(ModelLayer, String)> {
    let url = format!(
        "{}/v2/{ns}/{name}/manifests/{tag}",
        registry.trim_end_matches('/')
    );
    let what = format!("ollama:{ns}/{name}:{tag}");
    let (v, _) = client
        .get_json(&url, &[("Accept", MANIFEST_ACCEPT)])
        .map_err(|e| match e {
            PullError::Http { status: 404, .. } => {
                PullError::NotFound(format!("{what}: no such model or tag"))
            }
            other => other,
        })?;
    let digest = crate::store::sha256_str(&v.to_string());
    Ok((parse_manifest(&v, &what)?, digest))
}

pub(crate) fn blob_url(registry: &str, ns: &str, name: &str, sha256: &str) -> String {
    format!(
        "{}/v2/{ns}/{name}/blobs/sha256:{sha256}",
        registry.trim_end_matches('/')
    )
}

/// The blob in a local Ollama store, if there with the right size.
pub(crate) fn store_blob(store: &Path, layer: &ModelLayer) -> Option<PathBuf> {
    let p = store.join("blobs").join(format!("sha256-{}", layer.sha256));
    std::fs::metadata(&p)
        .ok()
        .filter(|m| m.is_file() && m.len() == layer.size)
        .map(|_| p)
}

/// Offline: the model layer of `ns/name:tag` from a local Ollama store's manifest.
pub(crate) fn store_manifest(store: &Path, ns: &str, name: &str, tag: &str) -> Option<ModelLayer> {
    let p = store
        .join("manifests/registry.ollama.ai")
        .join(ns)
        .join(name)
        .join(tag);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p).ok()?).ok()?;
    parse_manifest(&v, name).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_model_layer() {
        let h = "a".repeat(64);
        let v = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                {"mediaType": "application/vnd.ollama.image.template", "digest": format!("sha256:{}", "b".repeat(64)), "size": 10},
                {"mediaType": MODEL_LAYER, "digest": format!("sha256:{h}"), "size": 1234},
            ]
        });
        assert_eq!(
            parse_manifest(&v, "x").unwrap(),
            ModelLayer {
                sha256: h,
                size: 1234
            }
        );
        let none = serde_json::json!({"layers": []});
        assert!(matches!(
            parse_manifest(&none, "x"),
            Err(PullError::NotFound(_))
        ));
    }
}
