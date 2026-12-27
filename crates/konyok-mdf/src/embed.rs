// SPDX-License-Identifier: Apache-2.0

//! An MDF embedded in a GGUF (2.3 "In GGUF"). Module root (contract: keys and declarations).

mod put;
mod read;

pub use put::put;
pub use read::read;

/// The YAML text (string).
pub const KEY: &str = "konyok.mdf";
/// Schema major (u32); a reader refuses a higher one.
pub const KEY_VERSION: &str = "konyok.mdf.version";
/// Brick opset (u32).
pub const KEY_OPSET: &str = "konyok.mdf.opset";
/// The MDF's `rev` (u32).
pub const KEY_REV: &str = "konyok.mdf.rev";
/// Lower-case hex sha256 of the YAML text (string).
pub const KEY_SHA256: &str = "konyok.mdf.sha256";
