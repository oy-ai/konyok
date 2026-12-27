// SPDX-License-Identifier: Apache-2.0

//! Real model files for tests that need them. `scripts/cargo.sh` mounts them read-only when
//! `KONYOK_MOUNT_MODELS=1` and always exports their mount points (`KONYOK_MODELS_BONSAI`,
//! `KONYOK_MODELS_LAYA`); a test calls these helpers and returns early ("skipped: ...") on `None`.

use std::path::PathBuf;

/// The bonsai GGUF file name.
pub const BONSAI_GGUF: &str = "Ternary-Bonsai-2-27B-PQ2_0.gguf";

/// The Laya HF repo directory inside the hub cache.
pub const LAYA_REPO: &str = "hub/models--convaiinnovations--laya";

/// The bonsai GGUF, if mounted.
pub fn bonsai_gguf() -> Option<PathBuf> {
    let dir = crate::knobs::test::get().models_bonsai.clone()?;
    let p = dir.join(BONSAI_GGUF);
    p.is_file().then_some(p)
}

/// The Laya snapshot root (english checkpoint; `multilingual/` inside), if mounted. The snapshot is
/// the one `refs/main` names.
pub fn laya_snapshot() -> Option<PathBuf> {
    let root = crate::knobs::test::get()
        .models_laya
        .clone()?
        .join(LAYA_REPO);
    let rev = std::fs::read_to_string(root.join("refs/main")).ok()?;
    let p = root.join("snapshots").join(rev.trim());
    p.join("model.safetensors").is_file().then_some(p)
}

/// Print a skip note (visible with `--nocapture`) and return `None`-propagating unit.
pub fn skip(test: &str, what: &str) {
    eprintln!("skipped {test}: {what} not mounted (run with KONYOK_MOUNT_MODELS=1)");
}
