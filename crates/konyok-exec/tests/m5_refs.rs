// SPDX-License-Identifier: Apache-2.0

//! 5E07r (konyok-m5m6): with the process's ref resolver installed (`konyok_exec::sources::set_refs`,
//! as the engine binary does), a `*.mdf.yaml` whose source is a `ref` loads through the generic
//! arch path (`detect_arch` → `resolve` → `estimate_bytes` → `load`, as `konyok_graph::load_model`
//! after the engine's reader opened it). Accept: `cargo test -p konyok-exec --test m5_refs`
//! (and `--test m5_refs_default`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_graph::{EstimateRequest, LoadRequest};
use konyok_loader::source::WeightSource;
use konyok_ops::NumericsProfile;
use m5::*;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// Where the test's resolver points `REF` (one checkpoint per process).
static TARGET: OnceLock<PathBuf> = OnceLock::new();

fn resolver(r: &str) -> konyok_core::Result<PathBuf> {
    match (r, TARGET.get()) {
        (REF, Some(p)) => Ok(p.clone()),
        _ => Err(konyok_core::Error::NotFound(format!("ref {r:?}"))),
    }
}

const REF: &str = "tiny/qwen3:F32";

/// The identity composition of tiny qwen3 whose only source is `{ref: tiny/qwen3:F32}`, opened
/// as the engine's reader does (refs resolve to the copy next to the file).
fn opened() -> (Arc<dyn WeightSource>, PathBuf) {
    let t = tiny("qwen3", false);
    let d = konyok_testkit::tiny::scratch_dir("m5-refs");
    let a = d.join("a.gguf");
    std::fs::copy(&t, &a).unwrap();
    let l = n_layers("qwen3", &t);
    let f = compose_file(
        &d,
        "refd.mdf.yaml",
        &[("a", &format!("{{ref: \"{REF}\"}}"))],
        "a",
        &identity_parts(l / 2, l),
    );
    TARGET.set(a).unwrap();
    konyok_exec::sources::set_refs(resolver).unwrap();
    let src: Arc<dyn WeightSource> = Arc::new(
        konyok_exec::sources::MdfSources::open(&f, &konyok_exec::sources::refs, &LIM).unwrap(),
    );
    (src, t)
}

#[test]
fn an_installed_resolver_serves_the_load_model_path() {
    let (src, t) = opened();
    assert!(konyok_exec::sources::set_refs(resolver).is_err());
    let arch = konyok_graph::detect_arch(src.metadata()).unwrap();
    let resolved = arch.resolve(src.as_ref()).unwrap();
    let o = opts(NumericsProfile::F32);
    let est = arch
        .estimate_bytes(&EstimateRequest {
            path: src.path(),
            source: src.as_ref(),
            resolved: &resolved,
            options: &o,
        })
        .unwrap();
    assert!(est.0 > 0);
    let (device, caps) = dev();
    let m = arch
        .load(LoadRequest {
            path: src.path(),
            source: src.clone(),
            resolved,
            transforms: konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
            device,
            caps,
            options: &o,
        })
        .unwrap();
    let plain = load_graph("qwen3", &t, &o);
    same_steps(
        "ref identity qwen3",
        &steps(plain.as_causal_lm().unwrap(), 9, 4),
        &steps(m.as_causal_lm().unwrap(), 9, 4),
    );
}
