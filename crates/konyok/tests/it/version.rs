// SPDX-License-Identifier: Apache-2.0

//! `konyok --version`: the engine names itself (product name, version, commit, license, URL).

use std::process::Command;

#[test]
fn version_names_the_product() {
    for flag in ["--version", "-V"] {
        let o = Command::new(env!("CARGO_BIN_EXE_konyok"))
            .arg(flag)
            .output()
            .unwrap();
        assert!(o.status.success(), "{flag}: {o:?}");
        let out = String::from_utf8_lossy(&o.stdout);
        let first = out.lines().next().unwrap_or_default();
        assert_eq!(
            first,
            format!("konyok {}", env!("CARGO_PKG_VERSION")),
            "{out}"
        );
        assert!(out.contains("\ncommit: "), "{out}");
        assert!(out.contains("license: Apache-2.0"), "{out}");
        assert!(out.contains("https://github.com/oy-ai/konyok"), "{out}");
    }
}
