// SPDX-License-Identifier: Apache-2.0

//! The architecture registry of a build with konyok-exec serves the shipped architectures whose
//! only registration is `konyok_exec::arch_plan`: `ArchRegistry` resolves the id and `detect_arch`
//! finds it from the checkpoint's `general.architecture`. A dropped registration removes an
//! architecture silently (a load then fails with "no architecture plugin matches"); this test
//! fails instead.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_graph::{ArchRegistry, detect_arch};
use konyok_loader::{MetaValue, Metadata};

const SHIPPED: [&str; 3] = ["deepseek41", "qwen4exp", "hy_v4"];

#[test]
fn arch_registry_lists_and_detects_shipped_architectures() {
    std::hint::black_box(konyok_core::link_plugins!(konyok_exec));
    ArchRegistry::validate().unwrap();
    for id in SHIPPED {
        let listed = ArchRegistry::require(id).unwrap();
        assert_eq!(konyok_core::Plugin::id(listed), id);
        let mut meta = Metadata::default();
        meta.0.insert(
            "general.architecture".to_owned(),
            MetaValue::Str(id.to_owned()),
        );
        let detected = detect_arch(&meta).unwrap();
        assert_eq!(konyok_core::Plugin::id(detected), id);
    }
}
