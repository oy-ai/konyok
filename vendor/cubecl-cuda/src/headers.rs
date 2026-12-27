// SPDX-License-Identifier: Apache-2.0

//! Where NVRTC finds NVIDIA's headers for half and bfloat values, and what to tell the user when
//! they are missing. Uses only `std`, so `crates/konyok-backend/tests/cuda_headers.rs` tests it on
//! every system.

use std::path::{Path, PathBuf};

/// The headers a kernel with half or bfloat values includes.
pub const HALF_HEADERS: [&str; 4] = [
    "cuda_fp16.h",
    "cuda_fp16.hpp",
    "cuda_bf16.h",
    "cuda_bf16.hpp",
];

const ARCHIVE: &str = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-13.0.96-archive.zip";
const LICENSE: &str = "https://docs.nvidia.com/cuda/eula/index.html";

/// The names from [`HALF_HEADERS`] that are not files in `dir`.
pub fn missing_in(dir: &Path) -> Vec<&'static str> {
    HALF_HEADERS
        .into_iter()
        .filter(|name| !dir.join(name).is_file())
        .collect()
}

/// The first folder that has every header.
pub fn find(candidates: &[PathBuf]) -> Option<&PathBuf> {
    candidates.iter().find(|dir| missing_in(dir).is_empty())
}

/// Whether `source` includes one of NVIDIA's `cuda_*` headers.
pub fn needed_by(source: &str) -> bool {
    source
        .lines()
        .any(|line| line.starts_with("#include <cuda_"))
}

/// `source` with the `cuda_*` headers of `folder` in place of the lines that include them. For a
/// folder NVRTC cannot open: on Windows it reads paths in the system's code page, so a user name in
/// another script is out of its reach.
///
/// # Errors
///
/// When a header cannot be read as text.
pub fn inlined(source: &str, folder: &Path) -> std::io::Result<String> {
    expand(source, folder, MAX_DEPTH)
}

const MAX_DEPTH: usize = 6;

fn expand(source: &str, folder: &Path, depth: usize) -> std::io::Result<String> {
    let mut text = String::with_capacity(source.len());
    for line in source.lines() {
        let header = included(line).map(|name| folder.join(name));
        match header.filter(|path| depth > 0 && path.is_file()) {
            Some(path) => {
                let content = std::fs::read_to_string(path)?;
                text.push_str(&expand(&content, folder, depth - 1)?);
            }
            None => text.push_str(line),
        }
        text.push('\n');
    }
    Ok(text)
}

/// The `cuda_*` header a preprocessor line includes.
fn included(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix('#')?.trim_start();
    let quoted = rest.strip_prefix("include")?.trim_start();
    let inner = quoted.strip_prefix(['<', '"'])?;
    let (name, _) = inner.split_once(['>', '"'])?;
    name.starts_with("cuda_").then_some(name)
}

/// The folder for the headers next to `program`.
pub fn next_to(program: &Path) -> Option<PathBuf> {
    program.parent().map(|dir| dir.join("include"))
}

/// The `include` folder of every toolkit version under `root` (`v13.0`, `v13.2`), newest first.
pub fn installed_versions(root: &Path) -> Vec<PathBuf> {
    let mut found: Vec<((u32, u32), PathBuf)> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let version = version_of(entry.file_name().to_str()?)?;
            Some((version, entry.path().join("include")))
        })
        .collect();
    found.sort_by_key(|(version, _)| std::cmp::Reverse(*version));
    found.into_iter().map(|(_, dir)| dir).collect()
}

fn version_of(folder: &str) -> Option<(u32, u32)> {
    let (major, minor) = folder.strip_prefix('v')?.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// What is missing where, and the steps that put it right by hand.
pub fn how_to_get_them(candidates: &[PathBuf]) -> String {
    let mut text = String::from("NVIDIA's header files for half precision were not found.\n");
    for dir in candidates {
        let names = missing_in(dir).join(", ");
        text.push_str(&format!("  {}: missing {names}\n", dir.display()));
    }
    text.push_str(&format!("To fix it, download {ARCHIVE}\n"));
    text.push_str("and copy these files from its include folder: ");
    text.push_str(&HALF_HEADERS.join(", "));
    if let Some(first) = candidates.first() {
        text.push_str(&format!("\ninto {}", first.display()));
    }
    text.push_str(&format!(
        "\nor set CUDA_PATH to the folder of an installed CUDA toolkit. NVIDIA's licence: {LICENSE}"
    ));
    text
}
