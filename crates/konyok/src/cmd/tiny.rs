// SPDX-License-Identifier: Apache-2.0

//! `konyok tiny <arch> <out> [--seed N]`: write a tiny synthetic checkpoint for the gate rows
//! that name one (`toy-flex`: `KONYOK_TINY_GGUF`; `franken-tiny-flex`: `FRANKEN_A` / `FRANKEN_C`).
//! Contract: (O); body: row 6T01 ().

use konyok_core::{Error, Result};
use std::path::{Path, PathBuf};

/// The architectures [`tiny`] writes.
pub const ARCHS: [&str; 3] = ["qwen3", "qwen35", "qwen35moe"];

/// 6T01 (H). Write the tiny checkpoint of `arch` into the directory `out` (created if
/// missing) with `seed` and return its path, through konyok-testkit's writers, unchanged:
/// `qwen3`, `qwen35moe` → `konyok_testkit::tiny::mdf::write(arch, out, seed)` (`tiny-<arch>.gguf`);
/// `qwen35` → `konyok_testkit::tiny::qwen35::write(out, seed)` (`tiny-qwen35.gguf`). Any other
/// `arch` → `Error::InvalidInput` naming it and [`ARCHS`]. `out` that exists and is not a
/// directory → `Error::InvalidInput`.
pub fn tiny(arch: &str, out: &Path, seed: u64) -> Result<PathBuf> {
    if out.exists() && !out.is_dir() {
        return Err(Error::InvalidInput(format!(
            "tiny: `{}` exists and is not a directory",
            out.display()
        )));
    }
    std::fs::create_dir_all(out).map_err(|e| Error::Io {
        context: format!("create tiny output dir `{}`", out.display()),
        source: e,
    })?;
    match arch {
        "qwen3" | "qwen35moe" => konyok_testkit::tiny::mdf::write(arch, out, seed),
        "qwen35" => konyok_testkit::tiny::qwen35::write(out, seed),
        other => Err(Error::InvalidInput(format!(
            "tiny: unknown arch `{other}`; expected one of {}",
            ARCHS.join(", ")
        ))),
    }
}
