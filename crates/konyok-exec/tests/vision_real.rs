// SPDX-License-Identifier: Apache-2.0

//! GV-1 (konyok-m3v.md §7): the vision encoders on the REAL mmprojs (release, flex) against
//! llama.cpp 0.9.0 mtmd's rows of `tools/vision/rows.sh --real` (CPU, flash attention off, one
//! thread; `<path>`, listed with their sha256 in
//! `fixtures/vision/real-rows.json`): `GraphEncoder::rows` of the VC-preprocessed image (the size
//! must be mtmd's) has mean row cosine ≥ 0.9999 and no row under 0.999.
//!
//! Rows × images: bonsai (`qwen35v`, Q8_0), qwen38 (`qwen35v`, BF16), gemma4 (`gemma4v`, F16) × icon,
//! chart. Inputs (a case whose mmproj or golden is absent is skipped, printing why):
//! * goldens: `KONYOK_VISION_REAL` (a dir), else `$KONYOK_GOLDEN_DIR/m3v`. A golden whose sha256 is not
//!   the manifest's fails the case unless `KONYOK_VISION_REAL_UNPINNED=1` (a regenerate elsewhere,
//!   e.g. another llama.cpp or another CPU: the band is then only a measurement);
//! * mmprojs: `$KONYOK_MODELS_BONSAI/Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`,
//!   `$KONYOK_MODELS_QWEN38/mmproj-BF16.gguf`, `$KONYOK_MODELS_GEMMA4/mmproj-gemma-4-26B-A4B-F16.gguf`
//!   (`scripts/cargo.sh` with `KONYOK_MOUNT_MODELS=1` mounts the first two on the Linux CUDA box).
//!
//! Release only: `cargo test --release -p konyok-exec --test vision_real -- --nocapture`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_exec::encoder::{GraphEncoder, LmSide};
use konyok_ops::NumericsProfile;
use std::path::PathBuf;

/// Group `exec.vision_real` (GV-1): where the real mmprojs and their goldens are. Env only (E3);
/// defined here, its only reader.
#[derive(Debug, Clone, PartialEq, konyok_config::Knobs)]
#[knobs(section = "exec.vision_real")]
pub struct VisionReal {
    /// Directory of `rows.sh --real`'s goldens (default `$KONYOK_GOLDEN_DIR/m3v`).
    #[knob(env_only, legacy = "KONYOK_VISION_REAL", rule = "parse")]
    pub goldens: Option<PathBuf>,
    /// Accept goldens whose sha256 is not `fixtures/vision/real-rows.json`'s.
    #[knob(
        default = false,
        env_only,
        legacy = "KONYOK_VISION_REAL_UNPINNED",
        rule = "parse"
    )]
    pub unpinned: bool,
    /// Directory holding Qwen3.8-27B's `mmproj-BF16.gguf`.
    #[knob(env_only, legacy = "KONYOK_MODELS_QWEN38", rule = "parse")]
    pub models_qwen38: Option<PathBuf>,
    /// Directory holding gemma4's `mmproj-gemma-4-26B-A4B-F16.gguf`.
    #[knob(env_only, legacy = "KONYOK_MODELS_GEMMA4", rule = "parse")]
    pub models_gemma4: Option<PathBuf>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The mmproj of `row`, if present.
fn mmproj(row: &str) -> Option<PathBuf> {
    let k = konyok_config::section::<VisionReal>();
    let (dir, file) = match row {
        "bonsai" => (
            konyok_testkit::knobs::test::get().models_bonsai.clone(),
            "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf",
        ),
        "qwen38" => (k.models_qwen38.clone(), "mmproj-BF16.gguf"),
        _ => (k.models_gemma4.clone(), "mmproj-gemma-4-26B-A4B-F16.gguf"),
    };
    Some(dir?.join(file)).filter(|p| p.is_file())
}

/// The golden of `name` (`<row>.<image>.json`), if present.
fn golden(name: &str) -> Option<PathBuf> {
    let dir = konyok_config::section::<VisionReal>()
        .goldens
        .clone()
        .or_else(|| {
            konyok_testkit::knobs::test::get()
                .golden_dir
                .as_ref()
                .map(|d| d.join("m3v"))
        })?;
    Some(dir.join(name)).filter(|p| p.is_file())
}

/// Per-row cosines of `got` against `want` (rows of `dim`).
fn cosines(got: &[f32], want: &[f32], dim: usize) -> Vec<f64> {
    got.chunks(dim)
        .zip(want.chunks(dim))
        .map(|(a, b)| {
            let dot: f64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum();
            let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-30)
        })
        .collect()
}

/// One row: every image of `images` whose golden is present; skipped without the mmproj.
fn case(row: &str, id: &str, images: &[&str]) {
    let Some(proj) = mmproj(row) else {
        eprintln!(
            "skipped vision_real {row}: mmproj not mounted (KONYOK_MODELS_* / KONYOK_MOUNT_MODELS=1)"
        );
        return;
    };
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("fixtures/vision/real-rows.json")).unwrap(),
    )
    .unwrap();
    let mut enc = None;
    for image in images {
        let name = format!("{row}.{image}.json");
        let Some(path) = golden(&name) else {
            eprintln!(
                "skipped vision_real {name}: golden absent (tools/vision/rows.sh --real; KONYOK_VISION_REAL or $KONYOK_GOLDEN_DIR/m3v)"
            );
            continue;
        };
        let pin = &manifest["files"][&name];
        let sha = konyok_loader::source::sha256_file(&path).unwrap();
        let pinned = pin["sha256"].as_str() == Some(sha.as_str());
        assert!(
            pinned || konyok_config::section::<VisionReal>().unpinned,
            "{name}: sha256 {sha} is not the manifest's (KONYOK_VISION_REAL_UNPINNED=1 to measure anyway)"
        );
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let (n, dim) = (
            v["n"].as_u64().unwrap() as usize,
            v["dim"].as_u64().unwrap() as usize,
        );
        assert_eq!(
            (pin["n"].as_u64(), pin["dim"].as_u64()),
            (Some(n as u64), Some(dim as u64)),
            "{name}: manifest"
        );
        let want: Vec<f32> = v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
            })
            .collect();
        drop(v);
        assert_eq!(want.len(), n * dim, "{name}: rows");
        let enc: &GraphEncoder = enc.get_or_insert_with(|| {
            let (src, r) = resolved(id, &proj);
            let lm = LmSide {
                lead: vec![],
                tail: vec![],
                pad: 0,
                mrope: id == "qwen35v",
            };
            let (device, caps) = dev();
            GraphEncoder::load(src, r, None, lm, &device, &caps, NumericsProfile::F32).unwrap()
        });
        let bytes = std::fs::read(root().join(format!("fixtures/vision/{image}.png"))).unwrap();
        let pre =
            konyok_media::preprocess(&konyok_media::decode(&bytes).unwrap(), &enc.pre).unwrap();
        assert_eq!(pre.entries.len(), 1, "{name}: one encoder image");
        let img = &pre.entries[0];
        let want_pre = [
            pin["pre"][0].as_u64().unwrap() as u32,
            pin["pre"][1].as_u64().unwrap() as u32,
        ];
        assert_eq!(
            [img.w, img.h],
            want_pre,
            "{name}: the VC preprocess size = mtmd's"
        );
        let t = std::time::Instant::now();
        let got = enc.rows(img).unwrap();
        assert_eq!((got.n, got.dim), (n, dim), "{name}: rows x width");
        let cos = cosines(&got.data, &want, dim);
        let mean = cos.iter().sum::<f64>() / cos.len() as f64;
        let (worst, at) =
            cos.iter().enumerate().fold(
                (f64::MAX, 0),
                |m, (i, c)| if *c < m.0 { (*c, i) } else { m },
            );
        let under = cos.iter().filter(|c| **c < 0.999).count();
        eprintln!(
            "vision_real {name}: {n} rows x {dim}, mean cos {mean:.7}, min {worst:.7} (row {at}), {under} under 0.999, \
             {} golden, encode {:.1}s on {}",
            if pinned { "pinned" } else { "UNPINNED" },
            t.elapsed().as_secs_f64(),
            device_name()
        );
        assert!(mean >= 0.9999, "{name}: mean cosine {mean}");
        assert!(worst >= 0.999, "{name}: row {at} cosine {worst}");
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "release only (GV-1): cargo test --release -p konyok-exec --test vision_real"
)]
fn bonsai() {
    case("bonsai", "qwen35v", &["icon", "chart"]);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "release only (GV-1): cargo test --release -p konyok-exec --test vision_real"
)]
fn qwen38() {
    case("qwen38", "qwen35v", &["icon", "chart"]);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "release only (GV-1): cargo test --release -p konyok-exec --test vision_real"
)]
fn gemma4() {
    case("gemma4", "gemma4v", &["icon", "chart"]);
}
