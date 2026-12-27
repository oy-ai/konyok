// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs, rustdoc::private_intra_doc_links)]

//! The model definition format (MDF): a model is data ( §2, `docs/mdf.md`).
//!
//! Pipeline (all header-only, before a weight byte is read): text → [`yaml::parse`] → [`node::Node`]
//! → overrides ([`patch`]) → [`quirk`]s → [`schema::from_node`] → [`hparam`]s → [`kinds`] →
//! [`expand`] → [`expand::ssa`] → [`bind`] → [`resolved::Resolved`] ([`resolve::resolve`]).
//!
//! Contract files (O only): `node.rs`, `limits.rs`, `schema.rs`, `resolved.rs`, and the module
//! roots that only declare submodules and re-export (`expr.rs`, `hparam.rs`, `patch.rs`,
//! `expand.rs`, `adapter.rs`, `embed.rs`, `layering.rs`, `lib.rs`), and the M5 contracts
//! `layout.rs`, `compose.rs`, `attach.rs` ( 2.2).
//! Every other file is the `out` file of one task; its stubs return `Error::not_yet("<task id>")`.

pub mod adapter;
pub mod attach;
pub mod bind;
pub mod compat;
pub mod compose;
pub mod embed;
pub mod expand;
pub mod expr;
pub mod hparam;
pub mod kinds;
pub mod layering;
pub mod layout;
pub mod limits;
pub mod node;
pub mod patch;
pub mod path;
pub mod pred;
pub mod preprocess;
pub mod quirk;
pub mod quirks_d;
pub mod resolve;
pub mod resolved;
pub mod schema;
pub mod spec;
pub mod template;
pub mod tensors;
pub mod tiny;
pub mod trust;
pub mod yaml;

pub use limits::Limits;
pub use node::Node;
pub use resolved::{BuiltinLock, BuiltinMdf, LockRegistry, MdfRegistry, Resolved};
pub use schema::Mdf;

/// Register a compiled-in MDF: `mdf_model!("arch_a", 1, "../../../models/arch_a.mdf.yaml")`
/// (id, rev, path for `include_str!`). Crate konyok-models generates one call per
/// `models/*.mdf.yaml` in its `build.rs`; the caller must depend on konyok-core.
#[macro_export]
macro_rules! mdf_model {
    ($id:literal, $rev:literal, $path:expr) => {
        ::konyok_core::register!(
            $crate::resolved::MdfRegistry,
            $crate::resolved::BuiltinMdf {
                id: $id,
                rev: $rev,
                yaml: include_str!($path),
            }
        );
    };
}

/// Register a compiled-in `plan.lock` (M6 6P02): `lock_model!("toyllama.cpu",
/// "../../../models/locks/toyllama.cpu.lock")` (the file stem `<mdf id>.<device class>`, path for
/// `include_str!`). Crate konyok-models generates one call per `models/locks/*.lock` in its `build.rs`;
/// the caller must depend on konyok-core.
#[macro_export]
macro_rules! lock_model {
    ($id:literal, $path:expr) => {
        ::konyok_core::register!(
            $crate::resolved::LockRegistry,
            $crate::resolved::BuiltinLock {
                id: $id,
                text: include_str!($path),
            }
        );
    };
}
