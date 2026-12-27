// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file): [`Pat`] and [`Match`]. [`find`] is task I06
//! (`pat/find.rs`).

mod find;
pub use find::find;

use crate::ty::{NodeId, ValId};

/// A kernel's pattern over the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pat {
    /// A node of brick `brick` whose inputs match `args` (as many args as inputs), bound as
    /// `bind`; `export` = its outputs may be read outside the match.
    Op {
        brick: &'static str,
        args: &'static [Pat],
        bind: &'static str,
        export: bool,
    },
    /// Any value, bound to the name; a name bound twice must be the same value.
    Any(&'static str),
    /// The pattern if it matches here, else any (unbound) value.
    Opt(&'static Pat),
    /// Top level only: every node of the brick reading the same first input.
    Fan(&'static str),
    /// Only as the last arg of an `Op`: zero or more further inputs, unbound (3v NV1).
    Rest,
}

/// A node of a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MNode {
    pub bind: &'static str,
    pub id: NodeId,
    pub export: bool,
}

/// Where a pattern matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Match {
    pub root: NodeId,
    /// Matched nodes, root first, then in the order matched.
    pub nodes: Vec<MNode>,
    /// `Any` bindings in first-bind order, no repeats.
    pub vals: Vec<(&'static str, ValId)>,
}
