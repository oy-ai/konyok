// SPDX-License-Identifier: Apache-2.0

//! Engine-wide error type.
//!
//! Rules (ARCHITECTURE.md §4):
//! * library code returns `Result<T, konyok_core::Error>` (or a crate-local thiserror enum that converts
//!   into it with `#[from]`); no `unwrap`/`expect`/`panic!` on anything that depends on input
//!   (workspace clippy lints deny them outside tests);
//! * every error has a stable [`ErrorKind`]; L7 maps kinds to HTTP status codes, the CLI to exit codes;
//! * messages name the offending thing (tensor name, file, plugin id) and never contain secrets.

use std::fmt;

/// Stable classification of an [`Error`]. Adding a kind is an API change (L7 maps every kind).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The caller sent something malformed or out of range (HTTP 400/422).
    InvalidInput,
    /// A model, plugin, tensor or file does not exist (HTTP 404).
    NotFound,
    /// The request is well-formed but this build/backend/format cannot do it (HTTP 501).
    Unsupported,
    /// A weight / tokenizer / config file is malformed (HTTP 500 at load time).
    Format,
    /// Filesystem or network I/O failed (HTTP 500).
    Io,
    /// A memory budget would be exceeded and the policy refused (HTTP 503 + Retry-After).
    OutOfMemory,
    /// All slots / the model is busy and the queue is full (HTTP 429/503).
    Busy,
    /// A deadline passed (HTTP 504).
    Timeout,
    /// The tensor backend (burn / CubeCL runtime) failed (HTTP 500).
    Backend,
    /// A broken invariant inside the engine: a bug (HTTP 500).
    Internal,
}

impl ErrorKind {
    /// The HTTP status code L7 answers with for this kind.
    pub const fn http_status(self) -> u16 {
        match self {
            ErrorKind::InvalidInput => 400,
            ErrorKind::NotFound => 404,
            ErrorKind::Unsupported => 501,
            ErrorKind::OutOfMemory | ErrorKind::Busy => 503,
            ErrorKind::Timeout => 504,
            ErrorKind::Format | ErrorKind::Io | ErrorKind::Backend | ErrorKind::Internal => 500,
        }
    }
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ErrorKind::InvalidInput => "invalid_input",
            ErrorKind::NotFound => "not_found",
            ErrorKind::Unsupported => "unsupported",
            ErrorKind::Format => "format",
            ErrorKind::Io => "io",
            ErrorKind::OutOfMemory => "out_of_memory",
            ErrorKind::Busy => "busy",
            ErrorKind::Timeout => "timeout",
            ErrorKind::Backend => "backend",
            ErrorKind::Internal => "internal",
        };
        f.write_str(s)
    }
}

/// The engine-wide error.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("format error: {0}")]
    Format(String),
    #[error("i/o error ({context}): {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error("memory budget exceeded: {0}")]
    OutOfMemory(String),
    #[error("busy: {0}")]
    Busy(String),
    #[error("timeout: {0}")]
    Timeout(String),
    #[error("backend error: {0}")]
    Backend(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl Error {
    /// The stable kind of this error.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Error::InvalidInput(_) => ErrorKind::InvalidInput,
            Error::NotFound(_) => ErrorKind::NotFound,
            Error::Unsupported(_) => ErrorKind::Unsupported,
            Error::Format(_) => ErrorKind::Format,
            Error::Io { .. } => ErrorKind::Io,
            Error::OutOfMemory(_) => ErrorKind::OutOfMemory,
            Error::Busy(_) => ErrorKind::Busy,
            Error::Timeout(_) => ErrorKind::Timeout,
            Error::Backend(_) => ErrorKind::Backend,
            Error::Internal(_) => ErrorKind::Internal,
        }
    }

    /// An I/O error with a context string (usually the path).
    pub fn io(context: impl Into<String>, source: std::io::Error) -> Self {
        Error::Io {
            context: context.into(),
            source,
        }
    }

    /// The error a skeleton stub returns until its task implements it. Builders replace every call
    /// site; `grep -rn not_yet` must be empty at milestone acceptance.
    pub fn not_yet(what: impl Into<String>) -> Self {
        Error::Unsupported(format!("not implemented yet: {}", what.into()))
    }
}

/// `Result` with [`Error`] as the default error type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_map_to_http() {
        assert_eq!(Error::InvalidInput("x".into()).kind().http_status(), 400);
        assert_eq!(Error::OutOfMemory("x".into()).kind().http_status(), 503);
        assert_eq!(Error::not_yet("x").kind(), ErrorKind::Unsupported);
    }
}
