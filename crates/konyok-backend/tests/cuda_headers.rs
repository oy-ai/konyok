// SPDX-License-Identifier: Apache-2.0

//! Where the vendored cubecl-cuda looks for NVIDIA's headers, and what it says when they are missing.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "../../../vendor/cubecl-cuda/src/headers.rs"]
mod headers;

use std::path::{Path, PathBuf};

fn folder(name: &str, files: &[&str]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("cuda_headers")
        .join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    for file in files {
        std::fs::write(dir.join(file), "").unwrap();
    }
    dir
}

#[test]
fn the_first_complete_folder_wins() {
    let first = folder("first", &headers::HALF_HEADERS);
    let second = folder("second", &headers::HALF_HEADERS);
    assert_eq!(headers::find(&[first.clone(), second]), Some(&first));
}

#[test]
fn an_incomplete_folder_is_skipped() {
    let partial = folder("partial", &headers::HALF_HEADERS[..3]);
    let complete = folder("complete", &headers::HALF_HEADERS);
    assert_eq!(headers::find(&[partial, complete.clone()]), Some(&complete));
}

#[test]
fn the_message_names_files_address_and_folder() {
    let dir = folder("one_missing", &headers::HALF_HEADERS[..3]);
    let text = headers::how_to_get_them(std::slice::from_ref(&dir));
    assert!(text.contains("missing cuda_bf16.hpp\n"), "{text}");
    assert!(text.contains("cuda_cudart-windows-x86_64-13.0.96-archive.zip"));
    assert!(text.contains(&format!("into {}", dir.display())));
    assert!(text.contains("CUDA_PATH"));
}

#[test]
fn only_half_kernels_need_the_headers() {
    assert!(headers::needed_by(
        "typedef int x;\n#include <cuda_fp16.h>\nvoid f() {}"
    ));
    assert!(!headers::needed_by("typedef int x;\nvoid f() {}"));
}

#[test]
fn the_folder_next_to_the_program() {
    let program = Path::new("some").join("place").join("konyok");
    let expected = Path::new("some").join("place").join("include");
    assert_eq!(headers::next_to(&program), Some(expected));
}

#[test]
fn the_newest_installed_version_comes_first() {
    let root = folder("versions", &[]);
    for name in ["v13.2", "v13.10", "v9.0", "tools"] {
        std::fs::create_dir(root.join(name)).unwrap();
    }
    let expected: Vec<PathBuf> = ["v13.10", "v13.2", "v9.0"]
        .iter()
        .map(|name| root.join(name).join("include"))
        .collect();
    assert_eq!(headers::installed_versions(&root), expected);
    assert!(headers::installed_versions(&root.join("none")).is_empty());
}

#[test]
fn a_folder_out_of_reach_goes_into_the_source() {
    let dir = folder("inlined", &headers::HALF_HEADERS);
    std::fs::write(
        dir.join("cuda_fp16.h"),
        "half;\n  # include \"cuda_fp16.hpp\"\n",
    )
    .unwrap();
    std::fs::write(dir.join("cuda_fp16.hpp"), "body;").unwrap();
    let source = "#include <cuda_fp16.h>\n#include <cuda_other.h>\n#include <math.h>\nkernel;";
    assert_eq!(
        headers::inlined(source, &dir).unwrap(),
        "half;\nbody;\n\n\n#include <cuda_other.h>\n#include <math.h>\nkernel;\n"
    );
}
