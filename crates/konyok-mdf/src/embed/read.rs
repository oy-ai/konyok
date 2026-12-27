// SPDX-License-Identifier: Apache-2.0

//! M1-27 (H). Read an embedded MDF.

use crate::limits::Limits;
use crate::resolved::Embedded;
use crate::schema::{MDF_VERSION, OPSET};
use konyok_core::{Error, Result};
use konyok_loader::source::sha256_hex;
use konyok_loader::{MetaValue, Metadata};

/// M1-27. `None` when [`super::KEY`] is absent. Otherwise:
/// * `KEY` must be a string of at most `lim.max_bytes` bytes;
/// * `KEY_VERSION`, `KEY_OPSET`, `KEY_REV` must be present unsigned ints that fit u32;
///   `KEY_SHA256` a string;
/// * version > `schema::MDF_VERSION` or opset > `schema::OPSET` → `Error::Unsupported` saying a
///   newer engine is needed;
/// * `KEY_SHA256` must equal the sha256 of the text (`konyok_loader::source::sha256_hex`).
///
/// Other errors are `Error::Format`.
pub fn read(meta: &Metadata, lim: &Limits) -> Result<Option<Embedded>> {
    let Some(value) = meta.get(super::KEY) else {
        return Ok(None);
    };
    let MetaValue::Str(yaml) = value else {
        return Err(bad(super::KEY, "must be a string"));
    };
    if yaml.len() > lim.max_bytes {
        return Err(bad(
            super::KEY,
            &format!(
                "is {} bytes, over the limit of {}",
                yaml.len(),
                lim.max_bytes
            ),
        ));
    }
    let version = uint(meta, super::KEY_VERSION)?;
    let opset = uint(meta, super::KEY_OPSET)?;
    let rev = uint(meta, super::KEY_REV)?;
    let sha256 = match meta.get(super::KEY_SHA256) {
        Some(MetaValue::Str(s)) => s.clone(),
        _ => return Err(bad(super::KEY_SHA256, "must be a string")),
    };
    if version > MDF_VERSION {
        return Err(Error::Unsupported(format!(
            "embedded MDF version {version} is newer than {MDF_VERSION}: a newer engine is needed"
        )));
    }
    if opset > OPSET {
        return Err(Error::Unsupported(format!(
            "embedded MDF opset {opset} is newer than {OPSET}: a newer engine is needed"
        )));
    }
    let actual = sha256_hex(yaml.as_bytes());
    if actual != sha256 {
        return Err(bad(
            super::KEY_SHA256,
            &format!("{sha256} does not match the text ({actual})"),
        ));
    }
    Ok(Some(Embedded {
        yaml: yaml.clone(),
        version,
        opset,
        rev,
        sha256,
    }))
}

/// An unsigned int under `key` that fits u32.
fn uint(meta: &Metadata, key: &str) -> Result<u32> {
    match meta.get(key) {
        Some(MetaValue::UInt(v)) => {
            u32::try_from(*v).map_err(|_| bad(key, &format!("{v} does not fit u32")))
        }
        _ => Err(bad(key, "must be an unsigned int")),
    }
}

fn bad(key: &str, why: &str) -> Error {
    Error::Format(format!("embedded MDF key {key} {why}"))
}
