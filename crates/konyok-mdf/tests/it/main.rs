// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-mdf: the former tests/<name>.rs files, one module each.

mod adapter_a;
mod adapter_b;
mod attach_false;
mod attach_ports;
mod bind;
mod common;
mod compat;
mod compat_inst;
mod derive;
mod embed;
mod expand_ctl;
mod expand_layers;
mod expand_op;
mod expand_range;
mod expand_use;
mod expr_eval;
mod expr_fn;
mod expr_lex;
mod expr_parse;
mod expr_pow;
mod hparam;
mod kinds;
mod layering;
mod m5;
mod m5_attach;
mod m5_compose;
mod m5_layout;
mod m5_quirks;
mod m5_sidecar;
mod m5_stream_renamed;
mod m5_take_loops;
mod patch;
mod patch_set;
mod path;
mod pred;
mod preprocess;
mod quirk;
mod registry;
mod resolve;
mod scalar;
mod schema;
mod schema_json;
mod sites_b;
mod spec;
mod ssa;
mod template;
mod tensors;
mod tiny;
mod tiny_b;
mod yaml;
