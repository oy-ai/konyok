// SPDX-License-Identifier: Apache-2.0

//! `konyok`: the composition root of the engine — the crate that links
//! every runtime and plugin crate and runs the `konyok` command-line
//! interface (`serve`, `pull`, `inspect`, `mdf`, `plugins`, `dump`,
//! `bench`).
//!
//! Backend runtimes are selected with cargo features (`flex`, the pure-Rust
//! CPU backend, is the default; see the README). The binary lives in
//! `main.rs`; this library target carries the crate-level documentation.
