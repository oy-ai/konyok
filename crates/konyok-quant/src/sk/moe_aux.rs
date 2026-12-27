// SPDX-License-Identifier: Apache-2.0

//! The skeleton's MoE auxiliaries (konyok M4-K04, split in two rows): `moe_route`, `moe_map`,
//! `moe_swiglu`, `moe_combine`, moved verbatim from `crates/konyok-quant/src/cube/moe_cube.rs` (at
//! `4c1df10`; the old copies stay until X11). `route.rs` is M4-K04a, `rest.rs` is M4-K04b; this
//! facade is O (the two files keep the rows' hunks apart).

mod rest;
mod route;

pub use rest::{moe_combine, moe_map, moe_swiglu};
pub use route::moe_route;
