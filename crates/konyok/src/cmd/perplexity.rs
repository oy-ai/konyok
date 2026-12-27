// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `konyok perplexity --kl-divergence-base FILE`: run a model on the tokens of a
//! `llama-perplexity` base file and score it against the stored log probabilities.
//!
//! Chunking and the BOS overwrite follow `llama-perplexity`: every chunk of `context` tokens starts
//! from an empty cache, its first token is replaced by BOS when the vocabulary adds one, and
//! positions `context / 2 .. context - 1` are scored against the file's own next tokens. Chunks
//! run one at a time, in prefills of `--ubatch` tokens. A device model returns only the last row of
//! a call, so its scored positions are one-token prefills.

use super::dump::{Caches, device_prompt, forward_one};
use super::kld::{self, Scorer, Shape};
use konyok_backend::BackendCaps;
use konyok_core::{Error, Result};
use konyok_graph::{
    CausalLm, DeviceDecode, LayerSchedule, LoadOptions, Model, PreparedModel, ScheduleRegistry,
};
use konyok_ops::NumericsProfile;
use konyok_tokenizer::Tokenizer;
use std::path::PathBuf;

/// Arguments of `konyok perplexity`.
#[derive(Debug, Clone)]
pub struct PerplexityArgs {
    pub model: PathBuf,
    pub base: PathBuf,
    pub device: String,
    pub numerics: Option<String>,
    pub ubatch: usize,
    pub kv_dtype: String,
}

/// The BOS token when the vocabulary puts one in front of a text.
fn added_bos(tokenizer: &dyn Tokenizer) -> Result<Option<u32>> {
    let bos = tokenizer.special().bos;
    match tokenizer.encode("", true)?.as_slice() {
        [] => Ok(None),
        [token] if Some(*token) == bos => Ok(bos),
        _ => Err(Error::Unsupported(
            "a vocabulary that adds EOS (llama-perplexity refuses it too)".into(),
        )),
    }
}

/// Logits of the positions from `shape.first()` on, of one chunk that starts from an empty cache
/// and runs in prefills of `ubatch` tokens.
fn forward_rows(
    causal: &dyn CausalLm,
    schedule: &'static dyn LayerSchedule,
    caches: &Caches,
    input: &[u32],
    shape: &Shape,
    ubatch: usize,
) -> Result<Vec<f32>> {
    let first = shape.first();
    let mut cache = caches.make()?;
    let mut rows = Vec::new();
    let mut start = 0;
    while start < input.len() {
        let end = input.len().min(start + ubatch);
        let scored = end > first;
        let part = &input[start..end];
        let out = forward_one(causal, schedule, cache.as_mut(), part, scored, None)?;
        if scored {
            let skip = first.saturating_sub(start) * shape.vocabulary;
            rows.extend_from_slice(&out[skip..]);
        }
        start = end;
    }
    Ok(rows)
}

/// Score the model against the base file; returns the summary.
pub fn perplexity(args: &PerplexityArgs) -> Result<serde_json::Value> {
    if args.ubatch == 0 {
        return Err(Error::InvalidInput("--ubatch must be > 0".into()));
    }
    let kv_dtype = super::dump::parse_kv_dtype(&args.kv_dtype)?;
    let spec: konyok_backend::DeviceSpec = args.device.parse()?;
    let numerics: NumericsProfile = match &args.numerics {
        Some(name) => super::dump::parse_numerics(name)?,
        None => super::dump::default_numerics(&spec.backend, true),
    };
    let mut base = kld::open(&args.base)?;
    let shape = base.shape.clone();
    let prepared = PreparedModel::open(&args.model)?;
    let tokenizer = konyok_tokenizer::tokenizer_for(prepared.source().as_ref())?;
    let bos = added_bos(tokenizer.as_ref())?;
    let (device, caps): (_, BackendCaps) = konyok_backend::open_with_caps(&spec)?;
    let options = LoadOptions {
        n_ctx: shape.context,
        kv_dtype,
        numerics,
        kernel_force: Default::default(),
        extra: serde_json::Value::Null,
    };
    let mut weights = super::guard::admit(
        "perplexity/weights",
        &args.device,
        prepared.estimate_bytes(&options)?,
    )?;
    let model: Box<dyn Model> = prepared.load(device.clone(), caps, &options)?;
    weights.materialize();
    let causal: &dyn CausalLm = model
        .as_causal_lm()
        .ok_or_else(|| Error::Unsupported(format!("{}: not a causal LM", args.model.display())))?;
    let vocabulary = model.info().vocab_size.unwrap_or(0);
    if vocabulary != shape.vocabulary {
        return Err(Error::InvalidInput(format!(
            "the base file has a vocabulary of {}, the model {vocabulary}",
            shape.vocabulary
        )));
    }
    super::dump::check_kv_used(causal, numerics, kv_dtype)?;
    let schedule = ScheduleRegistry::require("sequential")?;
    let mut guard = match causal.device() {
        Some(mutex) => Some(
            mutex
                .lock()
                .map_err(|_| Error::Internal("device lock poisoned".into()))?,
        ),
        None => None,
    };
    let mut sequence: Option<&mut dyn DeviceDecode> = match &mut guard {
        Some(locked) => Some(&mut ***locked),
        None => None,
    };
    if let Some(found) = &sequence
        && found.n_ctx() < shape.context
    {
        return Err(Error::InvalidInput(format!(
            "the device holds {} positions < the file's context {}",
            found.n_ctx(),
            shape.context
        )));
    }
    let caches = match &sequence {
        Some(_) => None,
        None => {
            let layout = causal.cache_layout(schedule)?;
            let ticket = super::guard::admit(
                "perplexity/kv",
                &args.device,
                super::guard::cache_bytes(&layout, shape.context),
            )?;
            Some((ticket, Caches::new(layout, shape.context, &device)?))
        }
    };
    let first = shape.first();
    let mut scorer = Scorer::default();
    for chunk in 0..shape.chunks {
        let original = base.tokens[chunk * shape.context..(chunk + 1) * shape.context].to_vec();
        let mut input = original.clone();
        if let Some(bos) = bos {
            input[0] = bos;
        }
        let logits = if let Some(found) = sequence.as_deref_mut() {
            let (_, tail, _) = device_prompt(found, &input, 0, shape.context - first, args.ubatch)?;
            tail
        } else {
            let Some((_, made)) = &caches else {
                return Err(Error::Internal("perplexity: no sequence".into()));
            };
            forward_rows(causal, schedule, made, &input, &shape, args.ubatch)?
        };
        if logits.len() < shape.rows() * shape.vocabulary {
            return Err(Error::Internal(format!(
                "perplexity: {} logits for chunk {chunk}",
                logits.len()
            )));
        }
        for (row, values) in logits
            .chunks_exact(shape.vocabulary)
            .take(shape.rows())
            .enumerate()
        {
            let stored = base.next_row()?;
            scorer.push(values, &stored, original[first + row + 1])?;
        }
        scorer.end_chunk();
        tracing::info!(chunk = chunk + 1, chunks = shape.chunks, "scored");
    }
    let summary = scorer.summary()?;
    Ok(serde_json::json!({
        "base": args.base,
        "context": shape.context,
        "ubatch": args.ubatch,
        "sequences_per_decode": 1,
        "device": args.device,
        "numerics": format!("{numerics:?}"),
        "kv_dtype": format!("{kv_dtype:?}"),
        "path": if sequence.is_some() { "device" } else { "forward" },
        "summary": summary,
    }))
}
