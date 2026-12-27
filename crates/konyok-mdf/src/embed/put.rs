// SPDX-License-Identifier: Apache-2.0

//! M1-28 (H). Write the embedding keys.

use crate::limits::Limits;
use crate::schema::{MDF_VERSION, OPSET};
use konyok_core::{Error, Result};
use konyok_loader::MetaValue;
use konyok_loader::Metadata;
use konyok_loader::source::sha256_hex;

/// M1-28. Set the five keys of [`super`] in `meta` (replacing old values): the text,
/// `UInt(MDF_VERSION)`, `UInt(OPSET)`, `UInt(rev)`, the sha256 hex. An empty text or one larger
/// than `Limits::DEFAULT.max_bytes` → `Error::InvalidInput` (meta unchanged).
pub fn put(meta: &mut Metadata, yaml: &str, rev: u32) -> Result<()> {
    let max = Limits::DEFAULT.max_bytes;
    if yaml.is_empty() {
        return Err(Error::InvalidInput("embedded MDF text is empty".into()));
    }
    if yaml.len() > max {
        return Err(Error::InvalidInput(format!(
            "embedded MDF text is {} bytes, the limit is {max}",
            yaml.len()
        )));
    }
    let m = &mut meta.0;
    m.insert(super::KEY.into(), MetaValue::Str(yaml.into()));
    m.insert(
        super::KEY_VERSION.into(),
        MetaValue::UInt(u64::from(MDF_VERSION)),
    );
    m.insert(super::KEY_OPSET.into(), MetaValue::UInt(u64::from(OPSET)));
    m.insert(super::KEY_REV.into(), MetaValue::UInt(u64::from(rev)));
    m.insert(
        super::KEY_SHA256.into(),
        MetaValue::Str(sha256_hex(yaml.as_bytes())),
    );
    Ok(())
}
