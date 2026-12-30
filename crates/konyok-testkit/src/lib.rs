// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]
#![allow(rustdoc::broken_intra_doc_links)]

//! `konyok-testkit`: shared test machinery (ARCHITECTURE.md §10).
//!
//! * [`accept`]: the final acceptance judges (DoD L1-L7 from raw recorded outputs; bin
//!   `konyok-accept`, task integration).
//! * [`compare`]: tolerance checks used by every golden test (max |Δ|, top-1 agreement with
//!   pre-registered near-tie exemptions, greedy-sequence agreement) and the definition-of-done
//!   rules L2/L3 over whole dumps, with reports that say where and by how much — a golden test never
//!   prints just "false".
//! * [`golden`]: the on-disk golden format (JSON header + little-endian f32 payload) and the dump
//!   directory contract shared by the reference drivers in `tools/` (llama.cpp-hh CPU/CUDA dumps,
//!   Laya corpus recorder) and `konyok dump`.
//! * the `konyok-golden` binary (`src/bin/konyok-golden.rs`): the same checks from the command line, for
//!   the oracle spike and the job-runner jobs' verdicts.
//! * small committed goldens (tokenizer corpus + ids, chat-template renders) live in this crate's
//!   `golden/` directory ([`golden_dir`]).
//! * conformance suites live in `tests/conformance/` and iterate EVERY registered plugin of each
//!   registry, so a new plugin is tested the moment it is linked.
//! * [`tiny`]: a GGUF writer for tiny random qwen35-shaped models and a safetensors writer for tiny
//!   ModernBERT+head (Laya) snapshots, so model plugins have fast, model-file-free tests.
//! * [`fake_upstream`]: a stand-in for a llama.cpp server (health, chat, embeddings) that a test
//!   binary re-executes as a child, for the registry's supervised-upstream tests (no model files).
//! * [`wait`]: waiting for a named condition, without a guess how long it takes.
//! * [`models`]: where the real models are mounted (`KONYOK_MOUNT_MODELS=1`), for tests that skip
//!   when they are not.

pub mod accept;
pub mod compare;
pub mod fake_upstream;
pub mod golden;
pub mod knobs;
pub mod l3;
pub mod models;
pub mod tiny;
pub mod wait;

/// The committed golden directory (`crates/konyok-testkit/golden`).
pub fn golden_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("golden")
}
