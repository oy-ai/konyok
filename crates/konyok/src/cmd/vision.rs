// SPDX-License-Identifier: Apache-2.0

//! Task V12-25 (S; konyok-m3v §5.1): `konyok vision`,
//! the engine-side twin of `tools/ds-vision/vision_ref.cpp` for `tools/gates/vision.sh`.
//!
//! `konyok vision --model <gguf> [--mmproj <gguf>] --image <file> [--dump <prefix>] [--reps N]
//! [--device D]`:
//! 1. `konyok_loader::open_weights(--model)`; the MDF patches = `konyok_exec::arch::env_overrides()`
//!    (`KONYOK_MDF_SET`) plus, with `--mmproj <p>`, `konyok_mdf::patch::parse_set(
//!    "attach.vision.src={path: \"<p>\"}", &Limits::DEFAULT)` (the shape the registry's `mmproj =`
//!    key gives).
//! 2. `konyok_exec::arch::vision_encoder(src, &patches, &device, &caps, NumericsProfile::F32)` (the encoder
//!    alone, the LM's weights are not loaded; `InvalidInput` naming the model when it takes no
//!    images); `--device` opened with `konyok_backend::open_with_caps(&device.parse()?)`.
//! 3. read `--image`; `konyok_media::decode` → the decoded RGB; `VisionEncoder::prepare` → `Media`
//!    (its `pre.entries[0]` is the preprocessed image); `encode` → `Rows`, timed `--reps` times
//!    (best wall time, as vision_ref's `best`).
//! 4. with `--dump <p>`: write `<p>.u8` (int32 nx, ny, then the RGB bytes), `<p>.pre` (int32 nx, ny,
//!    then the f32 RGBRGB… image), `<p>.emb` (int32 n_tok, n_embd, then the f32 rows), all
//!    little-endian: the layouts of `vision_ref.cpp:7–9`.
//! 5. return the JSON line of `vision_ref.cpp:136–137`: `{"src":[nx,ny],"pre":[w,h],"n_tok":n,
//!    "n_embd":d,"preprocess_s":t,"encode_s":t,"backend":"<device>"}` (`main.rs` prints it).
//!

use konyok_core::{Error, Result};
use konyok_media::VisionEncoder;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// The arguments of `konyok vision`.
#[derive(Debug, Clone, clap::Args)]
pub struct VisionArgs {
    /// The language model (GGUF) whose MDF names the vision attachment.
    #[arg(long)]
    pub model: PathBuf,
    /// The encoder file (overrides the attachment's source, e.g. a sibling mmproj).
    #[arg(long)]
    pub mmproj: Option<PathBuf>,
    /// The image file (PNG, JPEG, WebP).
    #[arg(long)]
    pub image: PathBuf,
    /// Write `<prefix>.u8`, `<prefix>.pre`, `<prefix>.emb`.
    #[arg(long)]
    pub dump: Option<PathBuf>,
    /// Encode this many times; the best wall time is reported.
    #[arg(long, default_value_t = 1)]
    pub reps: usize,
    /// Device selector (`flex`, `metal:0`, …).
    #[arg(long, default_value = "flex")]
    pub device: String,
}

/// V12-25. See the module doc.
pub fn run(a: &VisionArgs) -> Result<serde_json::Value> {
    let mut patches = konyok_exec::arch::env_overrides()?;
    if let Some(p) = &a.mmproj {
        patches.push(konyok_mdf::patch::parse_set(
            &format!("attach.vision.src={{path: \"{}\"}}", p.display()),
            &konyok_mdf::Limits::DEFAULT,
        )?);
    }
    let spec: konyok_backend::DeviceSpec = a.device.parse()?;
    let (device, caps) = konyok_backend::open_with_caps(&spec)?;
    let src = Arc::from(konyok_loader::open_weights(&a.model)?);
    let enc = konyok_exec::arch::vision_encoder(
        src,
        &patches,
        &device,
        &caps,
        konyok_ops::NumericsProfile::F32,
    )?;
    let bytes = std::fs::read(&a.image)
        .map_err(|e| Error::io(format!("reading the image {}", a.image.display()), e))?;
    let rgb = konyok_media::decode(&bytes)?;
    let t0 = Instant::now();
    let media = enc.prepare(&bytes)?;
    let preprocess_s = t0.elapsed().as_secs_f64();
    let pre = media
        .pre
        .entries
        .first()
        .ok_or_else(|| Error::InvalidInput("the image preprocessed to nothing".into()))?;
    if a.reps == 0 {
        return Err(Error::InvalidInput("--reps must be > 0".into()));
    }
    let mut best = f64::MAX;
    let mut rows = None;
    for _ in 0..a.reps {
        let t1 = Instant::now();
        let r = enc.encode(&media)?;
        best = best.min(t1.elapsed().as_secs_f64());
        rows = Some(r);
    }
    let rows = rows.ok_or_else(|| Error::Internal("no rows".into()))?;
    if let Some(prefix) = &a.dump {
        let mut u8 = i32s(&[rgb.w as i32, rgb.h as i32]);
        u8.extend_from_slice(&rgb.px);
        write_dump(prefix, "u8", &u8)?;
        let mut pre_b = i32s(&[pre.w as i32, pre.h as i32]);
        for x in &pre.data {
            pre_b.extend_from_slice(&x.to_le_bytes());
        }
        write_dump(prefix, "pre", &pre_b)?;
        let mut emb = i32s(&[rows.n as i32, rows.dim as i32]);
        for x in &rows.data {
            emb.extend_from_slice(&x.to_le_bytes());
        }
        write_dump(prefix, "emb", &emb)?;
    }
    Ok(serde_json::json!({
        "src": [rgb.w, rgb.h],
        "pre": [pre.w, pre.h],
        "n_tok": rows.n,
        "n_embd": rows.dim,
        "preprocess_s": preprocess_s,
        "encode_s": best,
        "backend": a.device,
    }))
}

/// The little-endian int32 header of a dump file.
fn i32s(v: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(4 * v.len());
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// Writes `<prefix>.<ext>` (appended, as `vision_ref.cpp` does).
fn write_dump(prefix: &std::path::Path, ext: &str, bytes: &[u8]) -> Result<()> {
    let mut os = prefix.as_os_str().to_os_string();
    os.push(".");
    os.push(ext);
    let path = std::path::PathBuf::from(os);
    std::fs::write(&path, bytes)
        .map_err(|e| Error::io(format!("writing the dump {}", path.display()), e))
}
