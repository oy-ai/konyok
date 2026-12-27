// SPDX-License-Identifier: Apache-2.0

//! M1-33 (H). `konyok mdf extract --model <gguf> [--out <file>]`.

use super::MdfArgs;
use konyok_core::{Error, Result};
use konyok_mdf::Limits;
use std::io::Write;

/// M1-33. [`konyok_mdf::embed::read`] on the model's metadata; write the YAML text exactly (no
/// added newline) to `--out`, else to stdout. No embedded MDF → `Error::NotFound`
/// ("no embedded MDF in <path>"); `--model` missing → `InvalidInput`.
pub fn extract(args: &MdfArgs) -> Result<()> {
    let Some(model) = args.model.as_deref() else {
        return Err(Error::InvalidInput("extract needs --model <gguf>".into()));
    };
    let source = konyok_loader::open_weights(model)?;
    let embedded = konyok_mdf::embed::read(source.metadata(), &Limits::DEFAULT)?
        .ok_or_else(|| Error::NotFound(format!("no embedded MDF in {}", model.display())))?;
    match args.out.as_deref() {
        Some(out) => std::fs::write(out, embedded.yaml.as_bytes()).map_err(|source| Error::Io {
            context: out.display().to_string(),
            source,
        }),
        None => {
            let mut stdout = std::io::stdout().lock();
            stdout
                .write_all(embedded.yaml.as_bytes())
                .and_then(|()| stdout.flush())
                .map_err(|source| Error::io("stdout", source))
        }
    }
}
