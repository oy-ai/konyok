// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). Value and weight types, the flat typed [`Graph`],
//! and the host values that [`crate::Brick::eval`] computes on.

use konyok_core::GgmlType;
pub use konyok_graph::cache::RowsPlace;
use konyok_mdf::resolved::{AttrVal, StateDecl};
use smallvec::SmallVec;
use std::ops::Range;

/// Index of a node in [`Graph::nodes`] (= its index in `Resolved::nodes`).
pub type NodeId = u32;
/// SSA value id (`konyok_mdf::expand::ssa`): `0` is `tokens`, index into [`Graph::vals`].
pub type ValId = u32;
/// One flag per node (`find`'s `used`); index = [`NodeId`].
pub type BitSet = Vec<bool>;

/// A dimension: `T` = the rows of this call, else a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dim {
    T,
    C(u32),
}

/// What a value holds (2.2 values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VKind {
    /// Activation rows `a[T,…]`.
    Act,
    /// Token ids `ids[T]`.
    Ids,
    /// Expert picks `sel[T,K]` (ids + weights).
    Sel,
    /// Key rows `idx[T,M]`.
    Idx,
    /// Positions `pos[T,4]`: t, h, w, e.
    Pos,
    /// A preprocessed image.
    Pix,
}

/// A value type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VTy {
    pub kind: VKind,
    pub dims: SmallVec<[Dim; 4]>,
}

impl VTy {
    pub fn new(kind: VKind, dims: &[Dim]) -> VTy {
        VTy {
            kind,
            dims: dims.into(),
        }
    }
}

/// A weight slot a brick needs: row-major shape (GGUF `ne` reversed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WTy {
    pub slot: &'static str,
    pub shape: Vec<u64>,
    pub optional: bool,
}

/// The state kind a brick reads or writes (the sizes come from the MDF's `StateDecl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateKind {
    Kv,
    Recurrent,
    Rows(RowsUse),
}

impl StateKind {
    /// Rows read in `place`, each written row covering `writes` positions (see [`RowsUse`]).
    pub const fn rows(place: RowsPlace, writes: Option<u32>) -> StateKind {
        StateKind::Rows(RowsUse { place, writes })
    }
}

/// How a brick uses its `Rows` state. Bricks that share a state must name the same place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowsUse {
    /// Where the brick reads the rows: `Host` for host work (hashing token ids), `Device` for a
    /// kernel.
    pub place: RowsPlace,
    /// Positions one row written by this brick covers: `Some(1)` = one row per row of the call,
    /// the only form the sequence cache stores; `None` = the brick only reads the state.
    pub writes: Option<u32>,
}

impl RowsUse {
    /// One row per row of the call, kept in `place`.
    pub const fn per_position(place: RowsPlace) -> RowsUse {
        RowsUse {
            place,
            writes: Some(1),
        }
    }
}

/// What [`crate::Brick::infer`] returns: output types, weight slots, state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sig {
    pub outs: Vec<VTy>,
    pub weights: Vec<WTy>,
    pub state: Option<StateKind>,
}

/// A node's attrs after expansion (`FlatNode::attrs`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Attrs(pub Vec<(String, AttrVal)>);

impl Attrs {
    pub fn get(&self, name: &str) -> Option<&AttrVal> {
        self.0.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }
}

/// One brick application.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// The brick id (`FlatNode::op`, as registered).
    pub op: &'static str,
    /// `FlatNode::id`.
    pub name: String,
    pub layer: Option<u32>,
    pub ins: Vec<ValId>,
    pub outs: Vec<ValId>,
    pub attrs: Attrs,
    pub sig: Sig,
    /// Per `sig.weights` slot: index into `Resolved::weights`; `None` until bound, or optional
    /// and absent (set by `build::weights`).
    pub w: Vec<Option<u32>>,
    /// `FlatNode::state` (qualified state id).
    pub state_id: Option<String>,
    /// Index into [`Graph::states`] (set by `build::states`).
    pub state: Option<u32>,
}

/// A value: its type and the node that writes it (`None` = graph input, i.e. `tokens`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    pub ty: VTy,
    pub src: Option<NodeId>,
}

/// The typed flat graph of one resolved MDF.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub vals: Vec<Value>,
    /// `Resolved::states`, in order.
    pub states: Vec<StateDecl>,
    /// Per entry of `states`: its cache slot (`None`: a state outside the layers). Set by
    /// `build::states`, the only place that numbers slots; everything else reads it.
    pub state_slots: Vec<Option<u32>>,
    /// The last value written under the name `logits`, if any.
    pub logits: Option<ValId>,
    /// `Resolved::taps` (LA-TAPS): the canonical tap names the executor may emit; `None` = all.
    pub taps: Option<Vec<String>>,
}

/// A host value; shapes are row-major with `T` made concrete.
#[derive(Debug, Clone, PartialEq)]
pub enum HostVal {
    F32 {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    U32 {
        shape: Vec<usize>,
        data: Vec<u32>,
    },
    /// `sel[T,K]`: expert ids and their weights, row-major.
    Sel {
        k: usize,
        ids: Vec<u32>,
        w: Vec<f32>,
    },
}

/// A weight as stored in the file (the brick decodes it through konyok-quant).
#[derive(Debug, Clone, Copy)]
pub struct HostW<'a> {
    pub shape: &'a [u64],
    pub ggml: GgmlType,
    pub bytes: &'a [u8],
}

/// A state instance on the host: one buffer per sequence slot, laid out by its brick.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HostState {
    pub per_seq: Vec<Vec<f32>>,
}

/// The rows of one sequence in this call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqRows {
    pub rows: Range<usize>,
    /// Position of the first row.
    pub pos0: usize,
    /// Index into [`HostState::per_seq`].
    pub slot: usize,
    /// Rows minus positions consumed before this call (an M-RoPE image of gh×gw rows takes
    /// max(gh, gw) positions). The rope position of the first row is `pos0 - shift`; 0 for text.
    pub shift: usize,
}
