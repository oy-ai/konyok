// SPDX-License-Identifier: Apache-2.0

//! The pull client's errors. Each converts into the engine-wide [`konyok_core::Error`] (the CLI's exit
//! code and the server's HTTP status follow its kind).

/// Why a pull, lookup or removal failed.
#[derive(Debug, thiserror::Error)]
pub enum PullError {
    /// The ref does not parse.
    #[error("bad model ref {0:?}: {1}")]
    BadRef(String, String),
    /// Offline mode and the files are not in the cache (no network call was made).
    #[error("offline: {0}")]
    Offline(String),
    /// The ref (repo, revision, file, quant, tag) does not exist, or nothing is cached for it.
    #[error("not found: {0}")]
    NotFound(String),
    /// The ref matches several files; the message lists them.
    #[error("ambiguous: {0}")]
    Ambiguous(String),
    /// The server answered with an error status.
    #[error("HTTP {status} from {url}: {hint}")]
    Http {
        status: u16,
        url: String,
        hint: String,
    },
    /// Transport failure (DNS, connect, TLS, proxy, reset) after the retries.
    #[error("network: {0}")]
    Network(String),
    /// The downloaded bytes do not hash to the published digest. The partial file was deleted.
    #[error("integrity: {file}: expected {algo} {expected}, got {got}")]
    Integrity {
        file: String,
        algo: &'static str,
        expected: String,
        got: String,
    },
    /// Not enough free space on the cache volume.
    #[error("disk space: need {need} bytes, {free} free on {path}")]
    NoSpace { need: u64, free: u64, path: String },
    /// Another process is downloading the same file.
    #[error("busy: {0}")]
    Busy(String),
    /// The server's answer is not what the protocol says (bad JSON, bad Content-Range, ...).
    #[error("protocol: {0}")]
    Protocol(String),
    #[error("i/o ({0}): {1}")]
    Io(String, #[source] std::io::Error),
}

impl PullError {
    pub(crate) fn io(ctx: impl Into<String>, e: std::io::Error) -> Self {
        PullError::Io(ctx.into(), e)
    }
}

/// `Result` with [`PullError`].
pub type Result<T, E = PullError> = std::result::Result<T, E>;

impl From<PullError> for konyok_core::Error {
    fn from(e: PullError) -> Self {
        use konyok_core::Error as E;
        match e {
            PullError::BadRef(..) | PullError::Ambiguous(_) => E::InvalidInput(e.to_string()),
            PullError::NotFound(_) => E::NotFound(e.to_string()),
            PullError::Http { status: 404, .. } => E::NotFound(e.to_string()),
            PullError::Offline(_) => E::Unsupported(e.to_string()),
            PullError::Integrity { .. } | PullError::Protocol(_) => E::Format(e.to_string()),
            PullError::NoSpace { .. } => E::OutOfMemory(e.to_string()),
            PullError::Busy(_) => E::Busy(e.to_string()),
            PullError::Io(ctx, source) => E::Io {
                context: ctx,
                source,
            },
            PullError::Http { .. } | PullError::Network(_) => {
                E::io("download", std::io::Error::other(e.to_string()))
            }
        }
    }
}
