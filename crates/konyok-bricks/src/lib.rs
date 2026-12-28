// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]
#![allow(rustdoc::broken_intra_doc_links)]

//! The brick catalog ( §2.2): one file per brick id in `src/bricks/`,
//! each `impl Brick` + `register!(BrickRegistry, ..)`, found by `build.rs` (no list to edit).
//! `infer` refuses bad attrs or input types with `Error::Format`; `eval` is the host reference
//! that every kernel of the brick is tested against.
//!
//! Host state layouts (shared by the bricks that read one state; the executor allocates
//! `per_seq[slot]` before the call):
//! * `Kv`: per position, the key row (`Hk·D`) then the value row (`Hk·D`); `kv_append` keeps the
//!   vector at exactly `(pos0 + rows) · 2·Hk·D` values.
//! * `Recurrent`: `[window | cells]` of the MDF's `StateDecl` (zeros for a new sequence);
//!   `short_conv` owns the first `(taps−1)·C` values, `gdn` the last `Gv·d·d`.
//!
//! Contract files (O only): `lib.rs`, `attr.rs`. Every `src/bricks/<id>.rs` is the `out` file of
//! one task (T-B), accepted by `cargo test -p konyok-bricks --test b_<id>`.

pub mod attr;
mod gated;
mod pure;

/// One module per brick file.
pub mod bricks {
    include!(concat!(env!("OUT_DIR"), "/bricks.rs"));
}

konyok_core::plugin_anchor!();
