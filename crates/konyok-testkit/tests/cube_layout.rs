// SPDX-License-Identifier: Apache-2.0

//! Source guard: every CubeCL kernel output in this workspace is allocated CONTIGUOUS.
//!
//! CubeCL's "optimized" allocations (`empty_device` / `empty_device_dtype`, `Client::empty_tensor`,
//! `Client::create_tensor`, `into_contiguous_aligned`) are row-PITCHED on CUDA and ROCm: the last
//! dimension is padded to a multiple of `next_power_of_two(row bytes)` clamped to `[16, 512]`
//! bytes, and the strides say so. Our `#[cube]` kernels index their outputs linearly
//! (`out[t·rows + r]`), so on a pitched buffer every row after the first lands in the padding and
//! the read-back (which honours the strides) returns garbage — exactly the 11-05 CUDA failures
//! (qmatmul_cube wrong for every token after the first whenever the `rows·4`-byte row is padded,
//! `short_conv_cube` rel 5, the tiny-qwen35 smoke |dlogit| > 1). The CPU, Metal and wgpu runtimes always allocate contiguously, so no cube-cpu kernel
//! test can see this; this guard fails on the source instead, and konyok-backend's
//! `kernel_out` tests apply CUDA's own allocator policy to the one layout every kernel output uses.
//! Allocate kernel outputs with `konyok_backend::kernel_output` (or `into_contiguous`), or mark a line
//! that really wants a pitched buffer (and indexes it through its strides) with `// pitched-ok`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

const PITCHED: [&str; 8] = [
    "empty_device(",
    "empty_device_contiguous_dtype(",
    "empty_device::<",
    "empty_device_dtype(",
    "empty_device_optimized",
    ".empty_tensor(",
    ".create_tensor(",
    "into_contiguous_aligned(",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn cube_kernel_outputs_are_never_pitched() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().and_then(Path::parent).unwrap();
    let mut files = Vec::new();
    for top in ["crates", "plugins"] {
        for krate in std::fs::read_dir(root.join(top)).unwrap().flatten() {
            rust_files(&krate.path().join("src"), &mut files);
        }
    }
    assert!(
        files
            .iter()
            .any(|f| f.ends_with("konyok-quant/src/cube/mod.rs")),
        "the scan did not reach the kernel crates (root {})",
        root.display()
    );
    let mut bad = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        for (i, line) in text.lines().enumerate() {
            let code = line.trim_start();
            if code.starts_with("//") || line.contains("pitched-ok") {
                continue;
            }
            if let Some(p) = PITCHED.iter().find(|p| line.contains(*p)) {
                bad.push(format!(
                    "{}:{}: {p}",
                    f.strip_prefix(root).unwrap_or(f).display(),
                    i + 1
                ));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "pitched (row-padded on CUDA/ROCm) allocations in kernel code — use \
         konyok_backend::kernel_output:\n{}",
        bad.join("\n")
    );
}

/// The guard itself: it would have caught the 11-05 code (`empty_device_dtype(` in konyok-quant/konyok-gdn).
#[test]
fn the_guard_matches_the_bug_it_was_written_for() {
    let old =
        "    let out = empty_device_dtype(client.clone(), dev.clone(), [t, r].into(), DType::F32);";
    assert!(PITCHED.iter().any(|p| old.contains(p)));
    let new =
        "    let out = kernel_output(client.clone(), dev.clone(), [t, r].into(), DType::F32);";
    assert!(!PITCHED.iter().any(|p| new.contains(p)));
}
