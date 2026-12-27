// SPDX-License-Identifier: Apache-2.0

//! Task 5E08 (S, konyok-m5m6 §2.3): a user MDF file (`*.mdf.yaml`) is a weight source, so every
//! command that takes `--model` takes a compose file. Accept: `cargo test -p konyok --test
//! m5_cli open::`.

use konyok_core::{Plugin, Result};
use konyok_loader::FormatRegistry;
use konyok_loader::source::{FormatReader, WeightSource};
use std::path::Path;

/// The reader of `*.mdf.yaml` (id `mdf`).
#[derive(Debug)]
pub struct MdfReader;

impl Plugin for MdfReader {
    fn id(&self) -> &'static str {
        "mdf"
    }

    fn description(&self) -> &'static str {
        "a user MDF file (*.mdf.yaml) naming its sources: one source of tensors <id>/<name>"
    }
}

impl FormatReader for MdfReader {
    /// A file whose name ends in `.mdf.yaml`.
    fn can_open(&self, path: &Path) -> bool {
        path.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".mdf.yaml"))
    }

    /// 5E08. `konyok_exec::sources::MdfSources::open(path, refs, &Limits::DEFAULT)` with
    /// `konyok_pull::Puller::which` (the default puller; no network) as `refs`.
    fn open(&self, path: &Path) -> Result<Box<dyn WeightSource>> {
        let refs = |r: &str| crate::cmd::pull::which(r, &crate::cmd::pull::CacheArgs::default());
        let s = konyok_exec::sources::MdfSources::open(path, &refs, &konyok_mdf::Limits::DEFAULT)?;
        Ok(Box::new(s))
    }
}

konyok_core::register!(FormatRegistry, MdfReader);
