// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok: the former tests/<name>.rs files, one module each.

mod bench_median;
mod children;
mod cli_basics;
mod cli_contract;
mod cli_device;
mod cli_vision;
mod config_cli;
mod config_secrets;
mod dump_settings;
mod inspect;
mod m5_cli;
mod mdf_cli;
mod mdf_types;
mod mdf_types_b;
mod perplexity_base;
mod pull;
mod serve;
mod tiny_cli;
mod tune_cache_default;
mod version;
