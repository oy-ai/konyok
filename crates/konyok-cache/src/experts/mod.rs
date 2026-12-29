// SPDX-License-Identifier: Apache-2.0

//! Expert offload building blocks: [`trace`] records routing decisions, [`stats`] summarises
//! them, [`promote`] ranks experts by decayed use, [`seed`] seeds slots from a prefill's
//! routing counts, [`waves`] splits a step's distinct experts into waves when they outnumber
//! the slots, [`alloc`] splits a slot budget across layers, [`place`] decides where one
//! expert's work runs and [`resident`] turns routed expert ids into slot ids; [`bank`],
//! [`sim`], [`predict`] and [`prefetch`] are reserved for the offload tasks.

pub mod alloc;
pub mod bank;
pub mod place;
pub mod predict;
pub mod prefetch;
pub mod promote;
pub mod resident;
pub mod seed;
pub mod sim;
pub mod stats;
pub mod trace;
pub mod waves;
