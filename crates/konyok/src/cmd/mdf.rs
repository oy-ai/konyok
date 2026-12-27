// SPDX-License-Identifier: Apache-2.0

//! `konyok mdf ...`: check, explain, extract, header and embed model definitions
//! ( §2, `docs/mdf.md`). Module root (contract: arguments and dispatch);
//! each subcommand is one task's file (M1-31..35).

use clap::{Args, Subcommand};
use konyok_core::Result;
use konyok_mdf::compose::{Composed, PartRef};
use konyok_mdf::resolved::Segment;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[allow(clippy::print_stdout, reason = "the CLI's output channel")]
mod check;
mod embed;
#[allow(clippy::print_stdout, reason = "the CLI's output channel")]
mod explain;
mod extract;
#[allow(clippy::print_stdout, reason = "the CLI's output channel")]
mod header;
pub mod trace;

pub use check::check;
pub use embed::embed;
pub use explain::explain;
pub use extract::extract;
pub use header::header;

/// The arguments every `mdf` subcommand takes (each uses the ones it documents).
#[derive(Debug, Clone, Default, Args)]
pub struct MdfArgs {
    /// An MDF file (`check`).
    pub file: Option<PathBuf>,
    /// A GGUF model (header only; `explain`, `extract`, `header`, `embed`, optional for `check`).
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// `check`: the host model of an attached part (`family: drafter`): source `host`.
    #[arg(long)]
    pub host: Option<PathBuf>,
    /// An MDF file that overrides every other layer (`explain`, `embed`).
    #[arg(long)]
    pub mdf: Option<PathBuf>,
    /// `path=<yaml flow value>` overrides (repeatable; after `KONYOK_MDF_SET`).
    #[arg(long = "mdf-set")]
    pub mdf_set: Vec<String>,
    /// Output file (`extract`, `header`, `embed`); stdout when absent.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// `check`: a tensor of the model that no weight slot binds is an error.
    #[arg(long)]
    pub strict: bool,
    /// `check`: also type the graph with `Brick::infer` (needs konyok-ir).
    #[arg(long)]
    pub types: bool,
    /// `check`: list every bound weight (site, source, file, final type, view or copy) and the
    /// bytes the `via` chains copy.
    #[arg(long)]
    pub weights: bool,
    /// `explain`: print the tiling per call class (`trace::plan`).
    #[arg(long)]
    pub plan: bool,
    /// `explain`: check the plan against this `plan.lock` (implies `--plan`).
    #[arg(long)]
    pub lock: Option<PathBuf>,
    /// `explain`: write the plan as a `plan.lock` to this file (implies `--plan`).
    #[arg(long = "lock-out")]
    pub lock_out: Option<PathBuf>,
    /// `embed`: the `rev` written to `konyok.mdf.rev` (default: the MDF's `rev`, else 0).
    #[arg(long)]
    pub rev: Option<u32>,
}

/// `trace-same`: two recorded dispatch traces (`KONYOK_DISPATCH_TRACE` JSONL).
#[derive(Debug, Clone, Args)]
pub struct TraceArgs {
    pub a: PathBuf,
    pub b: PathBuf,
}

#[derive(Debug, Clone, Subcommand)]
pub enum MdfCmd {
    /// Validate an MDF file; with --model, resolve it against the model's header.
    Check(MdfArgs),
    /// Show which MDF a model resolves through, its origin, overrides and quirks.
    Explain(MdfArgs),
    /// Print the MDF embedded in a GGUF.
    Extract(MdfArgs),
    /// Print a GGUF's header (metadata and tensor index) as JSON.
    Header(MdfArgs),
    /// Write a copy of a GGUF with an MDF embedded.
    Embed(MdfArgs),
    /// Compare two dispatch traces, alias-insensitive.
    TraceSame(TraceArgs),
}

pub fn run(cmd: &MdfCmd) -> Result<()> {
    match cmd {
        MdfCmd::Check(a) => check(a),
        MdfCmd::Explain(a) => explain(a),
        MdfCmd::Extract(a) => extract(a),
        MdfCmd::Header(a) => header(a),
        MdfCmd::Embed(a) => embed(a),
        MdfCmd::TraceSame(t) => trace::trace_same(&t.a, &t.b),
    }
}

/// The seams of a compose document, typed by `konyok_ir::seam::check` on its parts' graphs:
/// `{"from", "to", "have", "want"}` each, types in the notation of `konyok_ir::print::text`.
fn typed_seams(composed: &Composed) -> Result<Vec<serde_json::Value>> {
    konyok_core::link_plugins!(konyok_bricks);
    let mut graphs = BTreeMap::new();
    for (id, part) in &composed.parts {
        graphs.insert(id.clone(), konyok_ir::build::types(part)?);
    }
    let types = konyok_ir::seam::check(composed, &graphs)?;
    let show = konyok_ir::print::show_ty;
    Ok(composed
        .seams
        .iter()
        .zip(&types)
        .map(|(seam, typed)| {
            json!({"from": part_name(&seam.from), "to": part_name(&seam.to),
                   "have": show(&typed.have), "want": show(&typed.want)})
        })
        .collect())
}

/// `a.pre`, `a.layers [lo, hi)`, `a.post` (as `konyok_ir::seam` names parts).
fn part_name(part: &PartRef) -> String {
    match (part.segment, part.layers) {
        (Segment::Pre, _) => format!("{}.pre", part.src),
        (Segment::Post, _) => format!("{}.post", part.src),
        (Segment::Layers, Some((low, high))) => format!("{}.layers [{low}, {high})", part.src),
        (Segment::Layers, None) => format!("{}.layers", part.src),
    }
}
