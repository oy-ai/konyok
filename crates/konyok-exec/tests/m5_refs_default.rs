// SPDX-License-Identifier: Apache-2.0

//! 5E07r (konyok-m5m6): without an installed resolver (`konyok_exec::sources::set_refs`), every
//! `ref` is refused, also on the arch path (a separate process from `m5_refs`, which installs
//! one). Accept: `cargo test -p konyok-exec --test m5_refs_default`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_core::Error;
use konyok_loader::source::WeightSource;
use m5::*;
use std::path::PathBuf;
use std::sync::Arc;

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
    let refs = |r: &str| -> konyok_core::Result<PathBuf> {
        assert_eq!(r, REF);
        Ok(a.clone())
    };
    let src: Arc<dyn WeightSource> =
        Arc::new(konyok_exec::sources::MdfSources::open(&f, &refs, &LIM).unwrap());
    (src, t)
}

#[test]
fn the_default_refuses_a_ref() {
    let e = konyok_exec::sources::refs(REF).unwrap_err();
    assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
}

#[test]
fn the_arch_path_refuses_without_a_resolver() {
    let (src, _) = opened();
    let arch = konyok_graph::detect_arch(src.metadata()).unwrap();
    let e = fails(arch.resolve(src.as_ref()));
    assert!(e.to_string().contains("no ref resolver"), "{e}");
}
