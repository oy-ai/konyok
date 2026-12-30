// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! The ref-resolver-default and the GGML-thread oracle tests in a program of their own: the
//! first needs no ref resolver installed (the shared program installs one for its own tests),
//! the second sets the thread-count environment and loads a model before any other thread
//! touches either, so both keep the process to themselves.

#[path = "../it/common/mod.rs"]
mod common;
#[path = "../it/m5/mod.rs"]
mod m5;
#[path = "../it/m5_refs_default.rs"]
mod m5_refs_default;
#[path = "../it/tiny_oracle.rs"]
mod tiny_oracle;
