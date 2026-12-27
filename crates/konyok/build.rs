// SPDX-License-Identifier: Apache-2.0

//! Bakes the git commit into the binary (`--version`, the serve banner) as `KONYOK_GIT_SHA`.
//! Outside a git checkout (a source tarball) it is `KONYOK_GIT_SHA` from the environment, or empty.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let o = Command::new("git").args(args).output().ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn main() {
    println!("cargo:rerun-if-env-changed=KONYOK_GIT_SHA");
    let sha = std::env::var("KONYOK_GIT_SHA")
        .ok()
        .or_else(|| git(&["rev-parse", "--short=12", "HEAD"]))
        .unwrap_or_default();
    let watch = |f: String| {
        if std::path::Path::new(&f).exists() {
            println!("cargo:rerun-if-changed={f}");
        }
    };
    for p in ["HEAD", "packed-refs"] {
        if let Some(f) = git(&["rev-parse", "--git-path", p]) {
            watch(f);
        }
    }
    if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"])
        && let Some(f) = git(&["rev-parse", "--git-path", &r])
    {
        watch(f);
    }
    println!("cargo:rustc-env=KONYOK_GIT_SHA={sha}");
}
