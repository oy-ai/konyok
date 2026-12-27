// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Continuous batching on a Cube plan: one [`CubeBatch::step`] advances every live sequence.
//!
//! The rows of the live sequences are concatenated into one call: row-parallel rules (linear,
//! MoE, norms) run once over all rows, the rules of sequence-dependent bricks (attention, KV
//! append, recurrent cores) run once per sequence on its own cache and position (`run`). Plans
//! are built once per call class and kept with their arenas, so sequences join and leave between
//! steps without a re-plan: one decode plan serves every live set of up to [`FEW_ROWS`] rows.
//!
//! A call of several sequences holds decode or verify rows only ([`SeqBucket::Many`]: at most
//! [`FEW_ROWS`] rows in all); a prefill chunk runs alone, so a row's bits never depend on the rows
//! beside it.

use super::{Arena, CubeLoader, CubeRun, Form, Val};
use burn::tensor::{Int, Tensor, TensorData};
use konyok_backend::burn_cubecl::CubeBackend;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_core::{Error, Result};
use konyok_graph::SequenceCache;
use konyok_ir::kernel::Numerics;
use konyok_ir::ty::{Graph, SeqRows};
use konyok_ir::{CallClass, Kernel, SeqBucket, TBucket};
use konyok_kernel::launch::LaunchCx;
use konyok_plan::plan::Plan;
use std::collections::{BTreeMap, BTreeSet};

/// The most rows of a [`TBucket::Few`] call, and of a call over several sequences.
pub const FEW_ROWS: usize = 8;

/// The plans of one graph by call class, each with its arena, built on first use.
pub struct CubeBatch {
    ks: Vec<&'static dyn Kernel>,
    off: BTreeSet<&'static str>,
    numerics: Numerics,
    max_rows: usize,
    max_ctx: usize,
    plans: BTreeMap<CallClass, (Plan, Arena)>,
}

impl std::fmt::Debug for CubeBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CubeBatch")
            .field("max_rows", &self.max_rows)
            .field("max_ctx", &self.max_ctx)
            .field("plans", &self.plans.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl CubeBatch {
    /// Plans tiled with `ks` (normally [`super::kernels`]) minus the ids in `off`, under
    /// `numerics`; a prefill chunk holds at most `max_rows` rows, a sequence at most `max_ctx`
    /// positions.
    pub fn new(
        ks: Vec<&'static dyn Kernel>,
        off: BTreeSet<&'static str>,
        numerics: Numerics,
        max_rows: usize,
        max_ctx: usize,
    ) -> CubeBatch {
        CubeBatch {
            ks,
            off,
            numerics,
            max_rows: max_rows.max(1),
            max_ctx,
            plans: BTreeMap::new(),
        }
    }

    /// The call class of `seqs` (in row order): a lone sequence by its rows, several sequences
    /// [`SeqBucket::Many`] with at most [`FEW_ROWS`] rows in all.
    pub fn class_of(seqs: &[SeqRows]) -> Result<CallClass> {
        let rows: usize = seqs.iter().map(|s| s.rows.len()).sum();
        if seqs.len() > 1 && rows > FEW_ROWS {
            return Err(Error::InvalidInput(format!(
                "cube batch: {} sequences with {rows} rows (a call of several sequences holds at \
                 most {FEW_ROWS} decode or verify rows; a prefill chunk runs alone)",
                seqs.len()
            )));
        }
        Ok(CallClass {
            t: match rows {
                0..=1 => TBucket::One,
                2..=FEW_ROWS => TBucket::Few,
                _ => TBucket::Many,
            },
            seqs: if seqs.len() > 1 {
                SeqBucket::Many
            } else {
                SeqBucket::One
            },
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        })
    }

    /// The rows a plan of row bucket `t` is sized for: every call of that bucket fits.
    fn rows_of(&self, t: TBucket) -> usize {
        match t {
            TBucket::One => 1,
            TBucket::Few => FEW_ROWS,
            TBucket::Many => self.max_rows.max(FEW_ROWS + 1),
        }
    }

    /// The number of plans built so far (one per call class seen).
    pub fn plans(&self) -> usize {
        self.plans.len()
    }

    /// The plan of `class`, built and kept on first use.
    pub fn plan(
        &mut self,
        g: &Graph,
        loader: &mut CubeLoader,
        class: CallClass,
    ) -> Result<&(Plan, Arena)> {
        if !self.plans.contains_key(&class) {
            let rows = self.rows_of(class.t);
            let caps = loader.caps.clone();
            let plan = super::plan(
                g,
                class,
                self.numerics,
                &self.ks,
                &self.off,
                &caps,
                loader,
                rows,
                self.max_ctx,
            )?;
            let launch = LaunchCx {
                client: &loader.client,
                device: &loader.device,
                caps: &loader.caps,
            };
            let arena = Arena::new(&launch, &plan.arena.bytes)?;
            self.plans.insert(class, (plan, arena));
        }
        self.plans
            .get(&class)
            .ok_or_else(|| Error::Internal("cube batch: plan not kept".into()))
    }

    /// One step: `chunks[i] = (slot, tokens)` appends `tokens` to the sequence of
    /// `caches[slot]` at its current position, every chunk in one call, then advances each of
    /// those caches by its tokens. Returns the logits, one row per chunk in `chunks` order (the
    /// last row of each).
    pub fn step(
        &mut self,
        g: &Graph,
        loader: &mut CubeLoader,
        chunks: &[(usize, &[u32])],
        caches: &mut [&mut dyn SequenceCache],
    ) -> Result<CubeTensor> {
        let mut seqs = Vec::with_capacity(chunks.len());
        let mut seen = BTreeSet::new();
        let mut tokens = Vec::new();
        for &(slot, chunk) in chunks {
            let cache = caches
                .get(slot)
                .ok_or_else(|| Error::InvalidInput(format!("cube batch: no cache {slot}")))?;
            if chunk.is_empty() || !seen.insert(slot) {
                return Err(Error::InvalidInput(format!(
                    "cube batch: sequence {slot} empty or given twice"
                )));
            }
            let start = tokens.len();
            tokens.extend_from_slice(chunk);
            seqs.push(SeqRows {
                rows: start..tokens.len(),
                pos0: cache.n_past(),
                slot,
                shift: 0,
            });
        }
        let class = Self::class_of(&seqs)?;
        let ids = token_ids(&tokens, &loader.device)?;
        let (plan, arena) = self.plan(g, loader, class)?;
        let mut vals: Vec<Option<Val>> = vec![None; g.vals.len()];
        if let Some(first) = vals.first_mut() {
            *first = Some(Val {
                t: ids,
                form: Form::F32,
            });
        }
        super::run(
            plan,
            &mut CubeRun {
                g,
                seqs: &seqs,
                caches: &mut *caches,
                tap: None,
                vals: &mut vals,
                arena,
                ld: loader,
            },
        )?;
        for s in &seqs {
            caches[s.slot].advance(s.rows.len())?;
        }
        let logits = g
            .logits
            .ok_or_else(|| Error::Unsupported("cube batch: a graph without logits".into()))?;
        vals.get_mut(logits as usize)
            .and_then(Option::take)
            .map(|v| v.t)
            .ok_or_else(|| Error::Internal("cube batch: the logits were not written".into()))
    }
}

/// `tokens` on `device` as `i32[n]`.
fn token_ids(tokens: &[u32], device: &konyok_backend::Device) -> Result<CubeTensor> {
    let ids = tokens
        .iter()
        .map(|&token| {
            i32::try_from(token)
                .map_err(|_| Error::InvalidInput(format!("cube batch: token {token} past i32")))
        })
        .collect::<Result<Vec<_>>>()?;
    let n = ids.len();
    Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), device)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("cube batch: ids not on a CubeCL device ({e:?})")))
}
