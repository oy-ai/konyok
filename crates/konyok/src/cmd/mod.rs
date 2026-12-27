// SPDX-License-Identifier: Apache-2.0

//! One module per subcommand, so tasks owning different subcommands never edit the same file.
//! Owners: `plugins` = integration, `inspect` = storage, `serve` = server, `dump` = bonsai
//! (golden-format logit dumps from the engine, compared by konyok-testkit), `pull` = pull (the model
//! download client: `pull`, `list`, `rm`, `which`, refs in the serve config).

pub mod bench;
/// `config`: the engine config (tasks 6K07, 6S05).
pub mod config;
pub mod dump;
pub mod guard;
pub mod inspect;
/// `kld`: the `llama-perplexity` base-file reader and scorer.
pub mod kld;
/// `mdf`: model definitions (tasks M1-31..35).
pub mod mdf;
/// `perplexity`: score a model against a base file.
pub mod perplexity;
pub mod plugins;
pub mod prefill_gemm;
pub mod pull;
pub mod serve;
pub mod spec;
/// `tiny`: tiny synthetic checkpoints for the gate rows (6T01).
pub mod tiny;
/// `vision`: the vision encoder on one image (task V12-25).
pub mod vision;
