// SPDX-License-Identifier: Apache-2.0

//! How the engine names itself: the `Server` header, the startup banner, `--version`,
//! `/v1/models` `owned_by`. One place, so a rename touches one file.

/// The product name (crates keep their internal `konyok-*` names).
pub const NAME: &str = "konyok";
/// The workspace version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// SPDX expression of the engine's own code (vendored code keeps its own, see `NOTICE`).
pub const LICENSE: &str = "Apache-2.0";
/// Project home page.
pub const URL: &str = "https://github.com/oy-ai/konyok";
/// The repository `NOTICE` file; authorship lives there, not in source files.
pub const NOTICE: &str = include_str!("../../../NOTICE");

/// The copyright line of `NOTICE`, for `--version`.
pub fn copyright() -> &'static str {
    NOTICE
        .lines()
        .find(|l| l.starts_with("Copyright"))
        .unwrap_or("")
        .trim_end_matches('.')
}

/// `konyok/0.1.0`: the HTTP `Server` header value.
pub fn server_header() -> String {
    format!("{NAME}/{VERSION}")
}

/// One line for logs and banners: `konyok 0.1.0 (<git sha>) Apache-2.0 https://github.com/oy-ai/konyok`.
pub fn banner(git_sha: Option<&str>) -> String {
    match git_sha {
        Some(sha) if !sha.is_empty() => format!("{NAME} {VERSION} ({sha}) {LICENSE} {URL}"),
        _ => format!("{NAME} {VERSION} {LICENSE} {URL}"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn identity_strings() {
        assert_eq!(super::server_header(), format!("konyok/{}", super::VERSION));
        assert!(
            super::banner(Some("abc123"))
                .contains("(abc123) Apache-2.0 https://github.com/oy-ai/konyok")
        );
        assert!(!super::banner(None).contains('('));
        assert!(super::copyright().starts_with("Copyright "));
    }
}
