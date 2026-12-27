// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O): `plan.lock`, the pinned tiling. `text.rs` (W2-03) and `check.rs` (W2-04) are
//! H files; `parse.rs` (6P01) too.
//!
//! M6 6P00 ( §3.2): `plan.lock` v1 is text. Header lines, in this order:
//!
//! ```text
//! engine <engine version>
//! mdf <mdf id> <mdf sha256>
//! device <device class>
//! config <engine config sha256>
//! ```
//!
//! then per call class a `class <label>` line, the step lines of [`text`] for that class verbatim
//! (W2-03: `<kernel id> <root node name> <class>`), then zero or more `knob <path> <value>` lines
//! (the knob values the class ran with; `<value>` is the rest of the line). Blank lines and lines
//! starting with `#` are ignored; any other line is an error naming its number. A class label occurs
//! once. The step check of a class is W2-04's [`check`] on its step lines.

mod check;
mod parse;
mod text;

pub use check::check;
pub use parse::{parse, render};
pub use text::text;

use crate::plan::Plan;
use konyok_core::Result;
use konyok_ir::Graph;

/// The header of a `plan.lock` (v1).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Header {
    /// `engine <version>`.
    pub engine: String,
    /// `mdf <id> <sha256>`: the MDF id and the sha256 of its resolved document.
    pub mdf: (String, String),
    /// `device <class>`.
    pub device: String,
    /// `config <sha256>`: `konyok_config::EngineConfig::sha256`.
    pub config: String,
}

/// One call class of a `plan.lock`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClassLock {
    /// The label after `class`.
    pub class: String,
    /// The class's step lines ([`text`]), each ending with `\n`.
    pub steps: String,
    /// `knob <path> <value>` lines, in file order.
    pub knobs: Vec<(String, String)>,
}

/// A parsed `plan.lock` (v1).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Lock {
    pub header: Header,
    pub classes: Vec<ClassLock>,
}

impl Lock {
    /// 6P01. The class `label`, if the lock has it.
    pub fn class(&self, label: &str) -> Option<&ClassLock> {
        self.classes.iter().find(|c| c.class == label)
    }

    /// 6P01. W2-04's [`check`] of `p` against the step lines of class `label`; a lock without the
    /// class is `InvalidInput` naming it.
    pub fn check_class(&self, label: &str, p: &Plan, g: &Graph) -> Result<()> {
        let c = self.class(label).ok_or_else(|| {
            konyok_core::Error::InvalidInput(format!("plan.lock has no class `{label}`"))
        })?;
        check(&c.steps, p, g)
    }
}
