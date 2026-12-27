// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O). Compose documents (2.4;  D3–D5): `compose` concatenates
//! segments of the sources' own resolved graphs into one [`Resolved`]. Results travel in
//! [`Composed`]; no field is added to the frozen structs. [`crate::resolve::resolve`] keeps
//! refusing `compose`: this is its entry point ([`resolve`]).

use crate::node::Node;
use crate::resolved::{Resolved, Segment, SourceIx, StateDecl};
use konyok_core::Result;
use std::collections::BTreeMap;
use std::ops::Range;

mod adapt;
mod resolve;
mod stream;
mod take;
mod tok;

pub use adapt::lower;
pub use resolve::resolve;
pub use stream::{carried, stream, unify};
pub use take::{layer_files, take};
pub use tok::{check, vocab_hash};

/// The name of every source's residual stream in a composed graph (D4).
pub const STREAM: &str = "stream";

/// One `take`: a segment of a source, and for `layers` the half-open range `[lo, hi)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartRef {
    pub src: String,
    pub segment: Segment,
    pub layers: Option<(u32, u32)>,
}

/// A boundary between two parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seam {
    pub from: PartRef,
    pub to: PartRef,
    /// The lowered `adapt` nodes in `Composed::r.nodes` (empty: none).
    pub adapt: Range<usize>,
    /// The first node of `to`.
    pub node: usize,
}

/// A resolved compose document.
#[derive(Debug, Clone, PartialEq)]
pub struct Composed {
    pub r: Resolved,
    pub seams: Vec<Seam>,
    /// The source that owns the tokenizer (C2).
    pub tokenizer: String,
    /// Each taken source resolved alone on its own header, by source id.
    pub parts: BTreeMap<String, Resolved>,
}

/// The composer's cursor while parts are appended (D4, D5).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct At {
    pub run: u32,
    /// The next composed layer index.
    pub layer: u32,
    pub segment: Segment,
    pub states: Vec<StateDecl>,
    pub kinds: Vec<String>,
}

/// The MDF document of a source: (source id, its header, its `mdf` id if named) → document.
pub type Lookup<'a> = dyn Fn(&str, &SourceIx, Option<&str>) -> Result<Node> + 'a;

/// Whether `doc` is a compose document (a non-empty `compose` list).
pub fn is_compose(doc: &Node) -> bool {
    doc.get("compose")
        .and_then(Node::as_seq)
        .is_some_and(|s| !s.is_empty())
}
