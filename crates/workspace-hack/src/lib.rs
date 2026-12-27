// SPDX-License-Identifier: Apache-2.0

//! Feature unification for every build selection in the workspace.
//!
//! Every workspace member depends on this crate, so a `-p <crate>` build and a full workspace
//! build resolve the same feature set for each third-party dependency. The dependency lists are
//! generated: `cargo hakari generate` rewrites the `Cargo.toml` section between the HAKARI
//! markers (the union of the feature sets that diverge across selections), `cargo hakari
//! manage-deps` wires this crate into the members, and `cargo hakari verify` checks the result.
//! Settings live in `.config/hakari.toml`; see docs/CI.md.
