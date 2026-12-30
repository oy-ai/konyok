// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Truncated real checkpoints (the first layers of a release GGUF) on the Metal plan executor.

#![allow(clippy::unwrap_used)]

use konyok_exec::plan::opts::{Drafter, Opts};
use konyok_exec::plan::run::PlanModel;
use konyok_loader::source::WeightSource;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Group `exec.plan_solo_real`: where the truncated checkpoints are. Env only; defined here, its
/// only reader.
#[derive(Debug, Clone, PartialEq, konyok_config::Knobs)]
#[knobs(section = "exec.plan_solo_real")]
pub struct PlanSoloReal {
    /// Directory of the truncated checkpoints.
    #[knob(env_only, legacy = "KONYOK_M3_TRUNC", rule = "parse")]
    pub checkpoints: Option<PathBuf>,
}

/// The truncated checkpoint `file`; panics when it is absent.
pub fn checkpoint(file: &str) -> PathBuf {
    let found = konyok_config::section::<PlanSoloReal>()
        .checkpoints
        .clone()
        .map(|dir| dir.join(file))
        .filter(|path| path.is_file());
    assert!(found.is_some(), "{file}: absent (KONYOK_M3_TRUNC)");
    found.unwrap()
}

/// A model of `slots` sequences of `context` positions over one pool of `pool`, with prefill calls
/// of `rows` rows.
pub fn open_pooled(
    id: &str,
    path: &Path,
    pool: (usize, usize),
    context: (usize, usize),
) -> PlanModel {
    open_with(id, path, pool, context, (Drafter::Ngram, Some(7)))
}

/// [`open_pooled`] whose decode calls have rows for the drafts of the model's own head.
#[allow(dead_code)]
pub fn open_drafting(
    id: &str,
    path: &Path,
    pool: (usize, usize),
    context: (usize, usize),
) -> PlanModel {
    open_with(id, path, pool, context, (Drafter::Model, None))
}

fn open_with(
    id: &str,
    path: &Path,
    (slots, pool): (usize, usize),
    (context, rows): (usize, usize),
    (drafter, draft_max): (Drafter, Option<u32>),
) -> PlanModel {
    konyok_core::link_plugins!(
        konyok_exec,
        konyok_models,
        konyok_format_kquant,
        konyok_format_prism
    );
    let source: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(path).unwrap());
    let limits = konyok_mdf::Limits::DEFAULT;
    let def = konyok_mdf::MdfRegistry::require(id).unwrap().def();
    let doc = konyok_mdf::yaml::parse(def.yaml, &limits).unwrap();
    let sources = konyok_mdf::resolved::Sources::main(
        source.metadata().clone(),
        konyok_mdf::tensors::index(source.as_ref()).unwrap(),
    );
    let resolved = konyok_mdf::resolve::resolve(doc, &sources, &[], &limits).unwrap();
    let opts = Opts {
        n_ctx: context,
        ubatch: rows,
        slots,
        pool_ctx: pool,
        mtp: true,
        drafter,
        draft_max,
        residency: true,
        ..Opts::default()
    };
    PlanModel::open_metal(resolved, source, opts).unwrap()
}
