// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O): the Metal device layer of the plan executor (M3 W1, moved from the three
//! native engines;  §3.1) and its [`Encoder`](konyok_ir::kernel::Encoder)
//! ([`enc_dev`], W2-13). Every file below is the `out` file of one task.

pub mod buf;
pub mod ctx;
pub mod cube;
pub mod enc;
pub mod enc_dev;
pub mod fmt;
pub mod io;
pub mod map;
pub mod par;
pub mod plan_dev;
pub mod preread;
pub mod wmask;

pub use buf::Buf;
pub use ctx::Ctx;
pub use enc::Enc;
pub use fmt::Fmt;
