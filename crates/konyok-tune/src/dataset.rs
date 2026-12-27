// SPDX-License-Identifier: Apache-2.0

//! Dataset builder: capture shards to training batches (chat template, assistant-only loss mask,
//! dedupe, held-out split by conversation hash).

use std::collections::BTreeSet;
use std::path::PathBuf;

use konyok_core::{Error, Result};
use konyok_tokenizer::chat::{ChatMessage, ChatOptions, render};
use konyok_tokenizer::{TokenId, Tokenizer};
use konyok_train::TrainBatch;
use serde::Deserialize;

/// One row of a capture JSONL shard (docs/rfc/sleep-tune.md §Data flow).
#[derive(Debug, Clone, Deserialize)]
pub struct ShardRow {
    pub tenant: String,
    pub conversation: String,
    pub turn: u64,
    pub role: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tokens: Option<Vec<TokenId>>,
    #[serde(default)]
    pub consent: Option<String>,
    #[serde(default)]
    pub redaction: Option<serde_json::Value>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub spec: Option<DraftSpec>,
    #[serde(default)]
    pub teacher: Option<serde_json::Value>,
}

/// The drafter view a row carries: the draft tokens the verify step accepted.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct DraftSpec {
    #[serde(default)]
    pub proposed: u64,
    #[serde(default)]
    pub accepted: u64,
    #[serde(default)]
    pub verified: Vec<TokenId>,
}

/// Build options; the defaults follow docs/rfc/sleep-tune.md (a 10% held-out split).
#[derive(Debug, Clone)]
pub struct DatasetSettings {
    /// Percent of conversations (by hash) held out for evaluation; default 10.
    pub holdout_pct: u64,
    /// Keep at most this many rows per split, in conversation order.
    pub max_rows: Option<usize>,
    /// Cap one row's tokens; context is truncated from the left, never the target.
    pub max_tokens_per_row: Option<usize>,
    /// Cap the summed tokens of a split; rows are kept until the cap is reached.
    pub max_total_tokens: Option<usize>,
}

impl Default for DatasetSettings {
    fn default() -> Self {
        Self {
            holdout_pct: 10,
            max_rows: None,
            max_tokens_per_row: None,
            max_total_tokens: None,
        }
    }
}

/// One kept row: token ids, the loss mask (1 on assistant spans only) and its provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetRow {
    pub tokens: Vec<TokenId>,
    pub mask: Vec<u8>,
    pub tenant: String,
    pub conversation: String,
    pub turn: u64,
    /// The drafter view, when the row carried a non-empty verified continuation.
    pub drafter: Option<DrafterPair>,
}

/// A drafter-view pair: the context before the assistant reply plus the verified continuation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterPair {
    pub context: Vec<TokenId>,
    pub verified: Vec<TokenId>,
}

/// The built dataset: two splits plus build counters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dataset {
    pub train: Vec<DatasetRow>,
    pub holdout: Vec<DatasetRow>,
    /// Rows whose JSON did not parse or that miss a required field.
    pub malformed: usize,
    /// Rows removed as duplicates of an earlier row's content.
    pub duplicate_rows: usize,
    /// Rows removed by the caps (target too long, no assistant target, fewer than two tokens).
    pub dropped_rows: usize,
}

impl Dataset {
    /// The train split as one batch: `{"tokens": [[ids...], ...], "mask": [[0|1...], ...]}`.
    pub fn train_batch(&self) -> TrainBatch {
        batch_of(&self.train)
    }

    /// The holdout split as one batch, same shape as [`Dataset::train_batch`].
    pub fn holdout_batch(&self) -> TrainBatch {
        batch_of(&self.holdout)
    }

    /// Every kept row's drafter view, train split first, in row order.
    pub fn drafter_pairs(&self) -> Vec<DrafterPair> {
        self.train
            .iter()
            .chain(self.holdout.iter())
            .filter_map(|row| row.drafter.clone())
            .collect()
    }
}

fn batch_of(rows: &[DatasetRow]) -> TrainBatch {
    let tokens: Vec<Vec<u64>> = rows
        .iter()
        .map(|row| row.tokens.iter().map(|&id| u64::from(id)).collect())
        .collect();
    let mask: Vec<Vec<u8>> = rows.iter().map(|row| row.mask.clone()).collect();
    TrainBatch::new(serde_json::json!({ "tokens": tokens, "mask": mask }))
}

/// FNV-1a over bytes, the single hash the builder uses; fixed, so a build is reproducible.
fn byte_hash(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Hash of a row's message content (role + text), the dedupe key.
fn content_hash(messages: &[ChatMessage]) -> u64 {
    let parts: Vec<(&str, &str)> = messages
        .iter()
        .map(|message| {
            (
                message.role.as_str(),
                message.content.as_deref().unwrap_or(""),
            )
        })
        .collect();
    let text = serde_json::to_string(&parts).unwrap_or_default();
    byte_hash(text.as_bytes())
}

/// Render `count` messages with the model's chat template; without a template, one
/// `role\ncontent` block per message. A fixed clock keeps rendering deterministic.
fn render_prefix(template: Option<&str>, messages: &[ChatMessage], count: usize) -> Result<String> {
    let slice = &messages[..count];
    if let Some(template) = template {
        let options = ChatOptions {
            now: Some(0),
            ..Default::default()
        };
        render(template, slice, &options)
    } else {
        let blocks: Vec<String> = slice
            .iter()
            .map(|message| {
                format!(
                    "{}\n{}",
                    message.role,
                    message.content.as_deref().unwrap_or("")
                )
            })
            .collect();
        Ok(blocks.join("\n"))
    }
}

/// Tokenize the rendered conversation and mark the assistant spans: the rendered prefix of each
/// message bounds the tokens that message contributes, clamped to the full sequence.
fn encode_row(
    tokenizer: &dyn Tokenizer,
    template: Option<&str>,
    messages: &[ChatMessage],
) -> Result<(Vec<TokenId>, Vec<u8>)> {
    let full_text = render_prefix(template, messages, messages.len())?;
    let tokens = tokenizer.encode(&full_text, true)?;
    let mut mask = vec![0u8; tokens.len()];
    let mut boundary = 0usize;
    for (index, message) in messages.iter().enumerate() {
        let start_text = render_prefix(template, messages, index)?;
        let start_ids = tokenizer.encode(&start_text, true)?;
        let start = boundary.max(start_ids.len().min(tokens.len()));
        let end_text = render_prefix(template, messages, index + 1)?;
        let end_ids = tokenizer.encode(&end_text, true)?;
        let end = start.max(end_ids.len().min(tokens.len()));
        if message.role == "assistant" {
            for slot in &mut mask[start..end] {
                *slot = 1;
            }
        }
        boundary = end;
    }
    Ok((tokens, mask))
}

/// Apply the per-row cap by dropping leading context tokens; the assistant target is never
/// truncated, so a row whose target alone exceeds the cap is dropped.
fn truncate_row(tokens: &[TokenId], mask: &[u8], cap: usize) -> Option<(Vec<TokenId>, Vec<u8>)> {
    if tokens.len() <= cap {
        return Some((tokens.to_vec(), mask.to_vec()));
    }
    let mut start = 0usize;
    while tokens.len() - start > cap {
        if mask[start] == 1 {
            return None;
        }
        start += 1;
    }
    Some((tokens[start..].to_vec(), mask[start..].to_vec()))
}

/// Build the dataset from capture shards: parse, render, tokenize, dedupe, split and cap.
/// Malformed rows are counted and skipped; a build never panics on shard content.
pub fn build_dataset(
    tokenizer: &dyn Tokenizer,
    shards: &[PathBuf],
    settings: &DatasetSettings,
) -> Result<Dataset> {
    let template = tokenizer.chat_template();
    let mut dataset = Dataset::default();
    let mut candidates: Vec<(u64, ShardRow)> = Vec::new();
    for shard in shards {
        let text = std::fs::read_to_string(shard).map_err(|error| {
            Error::Internal(format!("reading shard {}: {error}", shard.display()))
        })?;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<ShardRow>(line) {
                Ok(row) => candidates.push((content_hash(&row.messages), row)),
                Err(_) => dataset.malformed += 1,
            }
        }
    }
    candidates.sort_by(|(left_hash, left), (right_hash, right)| {
        left.conversation
            .cmp(&right.conversation)
            .then(left.turn.cmp(&right.turn))
            .then(left_hash.cmp(right_hash))
    });
    let mut seen_hashes = BTreeSet::new();
    let mut unique: Vec<ShardRow> = Vec::new();
    for (hash, row) in candidates {
        if seen_hashes.insert(hash) {
            unique.push(row);
        } else {
            dataset.duplicate_rows += 1;
        }
    }
    for row in unique {
        let holdout = byte_hash(row.conversation.as_bytes()) % 100 < settings.holdout_pct;
        let (mut tokens, mut mask) = encode_row(tokenizer, template, &row.messages)?;
        if let Some(cap) = settings.max_tokens_per_row {
            match truncate_row(&tokens, &mask, cap) {
                Some(parts) => {
                    tokens = parts.0;
                    mask = parts.1;
                }
                None => {
                    dataset.dropped_rows += 1;
                    continue;
                }
            }
        }
        if tokens.len() < 2 || !mask.contains(&1) {
            dataset.dropped_rows += 1;
            continue;
        }
        let target_start = mask
            .iter()
            .position(|&slot| slot == 1)
            .unwrap_or(tokens.len());
        let drafter = row
            .spec
            .map(|spec| DrafterPair {
                context: tokens[..target_start].to_vec(),
                verified: spec.verified,
            })
            .filter(|pair| !pair.verified.is_empty() && !pair.context.is_empty());
        let built = DatasetRow {
            tokens,
            mask,
            tenant: row.tenant,
            conversation: row.conversation,
            turn: row.turn,
            drafter,
        };
        let split = if holdout {
            &mut dataset.holdout
        } else {
            &mut dataset.train
        };
        if let Some(max_rows) = settings.max_rows
            && split.len() >= max_rows
        {
            continue;
        }
        if let Some(max_total) = settings.max_total_tokens {
            let total: usize = split.iter().map(|row| row.tokens.len()).sum();
            if total + built.tokens.len() > max_total {
                continue;
            }
        }
        split.push(built);
    }
    Ok(dataset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_tokenizer::SpecialTokens;
    use std::path::PathBuf;

    const TEMPLATE: &str =
        "{% for message in messages %}{{ message.role }}\n{{ message.content }}\n{% endfor %}";

    const WORDS: [&str; 24] = [
        "user",
        "assistant",
        "system",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "hello",
        "world",
        "draft",
        "verify",
        "reply",
        "short",
        "long",
    ];

    #[derive(Debug)]
    struct WordTokenizer {
        template: Option<String>,
        special: SpecialTokens,
    }

    impl WordTokenizer {
        fn new(template: Option<&str>) -> Self {
            Self {
                template: template.map(str::to_owned),
                special: SpecialTokens::default(),
            }
        }

        fn word_id(&self, word: &str) -> TokenId {
            WORDS
                .iter()
                .position(|known| *known == word)
                .map(|index| index as TokenId)
                .unwrap_or_else(|| (byte_hash(word.as_bytes()) % WORDS.len() as u64) as TokenId)
        }
    }

    impl Tokenizer for WordTokenizer {
        fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<TokenId>> {
            Ok(text
                .split_whitespace()
                .map(|word| self.word_id(word))
                .collect())
        }

        fn decode(&self, ids: &[TokenId], _skip_special: bool) -> Result<String> {
            let words: Vec<String> = ids
                .iter()
                .map(|&id| WORDS[id as usize].to_owned())
                .collect();
            Ok(words.join(" "))
        }

        fn token_bytes(&self, id: TokenId) -> Result<Vec<u8>> {
            Ok(WORDS[id as usize].as_bytes().to_vec())
        }

        fn vocab_size(&self) -> usize {
            WORDS.len()
        }

        fn special(&self) -> &SpecialTokens {
            &self.special
        }

        fn chat_template(&self) -> Option<&str> {
            self.template.as_deref()
        }
    }

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(name)
    }

    fn tokenizer() -> WordTokenizer {
        WordTokenizer::new(Some(TEMPLATE))
    }

    fn row_of<'a>(dataset: &'a Dataset, conversation: &str) -> &'a DatasetRow {
        dataset
            .train
            .iter()
            .chain(dataset.holdout.iter())
            .find(|row| row.conversation == conversation)
            .expect("fixture conversation present")
    }

    fn build_twice(settings: &DatasetSettings) -> (Dataset, Dataset) {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_a.jsonl"), fixture("shard_b.jsonl")];
        let first = build_dataset(&tokenizer, &shards, settings).expect("build");
        let second = build_dataset(&tokenizer, &shards, settings).expect("build");
        (first, second)
    }

    #[test]
    fn mask_marks_assistant_spans_only() {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_a.jsonl")];
        let dataset =
            build_dataset(&tokenizer, &shards, &DatasetSettings::default()).expect("build");
        let row = row_of(&dataset, "sha256:conv-a1");
        assert_eq!(row.mask, vec![0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(row.tokens.len(), 7);
    }

    #[test]
    fn multi_turn_mask_has_two_assistant_spans() {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_a.jsonl")];
        let dataset =
            build_dataset(&tokenizer, &shards, &DatasetSettings::default()).expect("build");
        let row = row_of(&dataset, "sha256:conv-a2");
        assert_eq!(row.mask, vec![0, 0, 0, 1, 1, 1, 0, 0, 1, 1]);
        assert_eq!(row.tokens.len(), 10);
    }

    #[test]
    fn split_is_stable_and_disjoint() {
        let (first, second) = build_twice(&DatasetSettings::default());
        assert_eq!(first, second);
        let both: BTreeSet<String> = first
            .train
            .iter()
            .map(|row| row.conversation.clone())
            .collect::<BTreeSet<_>>()
            .intersection(
                &first
                    .holdout
                    .iter()
                    .map(|row| row.conversation.clone())
                    .collect(),
            )
            .cloned()
            .collect();
        assert!(both.is_empty());
        let tokenizer = tokenizer();
        let shards = [fixture("shard_a.jsonl"), fixture("shard_b.jsonl")];
        let all_train = DatasetSettings {
            holdout_pct: 0,
            ..DatasetSettings::default()
        };
        let dataset = build_dataset(&tokenizer, &shards, &all_train).expect("build");
        assert!(dataset.holdout.is_empty());
        assert!(!dataset.train.is_empty());
        let all_holdout = DatasetSettings {
            holdout_pct: 100,
            ..DatasetSettings::default()
        };
        let dataset = build_dataset(&tokenizer, &shards, &all_holdout).expect("build");
        assert!(dataset.train.is_empty());
        assert!(!dataset.holdout.is_empty());
    }

    #[test]
    fn duplicate_rows_are_removed() {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_a.jsonl")];
        let dataset =
            build_dataset(&tokenizer, &shards, &DatasetSettings::default()).expect("build");
        assert_eq!(dataset.duplicate_rows, 1);
        assert_eq!(dataset.train.len() + dataset.holdout.len(), 2);
    }

    #[test]
    fn caps_limit_rows_and_total_tokens() {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_a.jsonl"), fixture("shard_b.jsonl")];
        let settings = DatasetSettings {
            max_rows: Some(1),
            ..DatasetSettings::default()
        };
        let dataset = build_dataset(&tokenizer, &shards, &settings).expect("build");
        assert!(dataset.train.len() <= 1);
        assert!(dataset.holdout.len() <= 1);
        let settings = DatasetSettings {
            max_total_tokens: Some(8),
            ..DatasetSettings::default()
        };
        let dataset = build_dataset(&tokenizer, &shards, &settings).expect("build");
        for rows in [&dataset.train, &dataset.holdout] {
            let total: usize = rows.iter().map(|row| row.tokens.len()).sum();
            assert!(total <= 8);
        }
    }

    fn row_under_row_cap(cap: usize, conversation: &str) -> (DatasetRow, usize) {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_b.jsonl")];
        let settings = DatasetSettings {
            max_tokens_per_row: Some(cap),
            ..DatasetSettings::default()
        };
        let dataset = build_dataset(&tokenizer, &shards, &settings).expect("build");
        let row = row_of(&dataset, conversation).clone();
        (row, dataset.dropped_rows)
    }

    #[test]
    fn context_truncates_from_the_left_and_target_survives() {
        let (row, _) = row_under_row_cap(6, "sha256:conv-b2");
        assert_eq!(row.tokens.len(), 6);
        assert_eq!(row.mask, vec![0, 0, 0, 0, 1, 1]);
        let (row, dropped) = row_under_row_cap(2, "sha256:conv-b2");
        assert_eq!(row.tokens.len(), 2);
        assert_eq!(row.mask, vec![1, 1]);
        assert_eq!(dropped, 2);
    }

    #[test]
    fn malformed_rows_are_counted_not_fatal() {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_a.jsonl")];
        let dataset =
            build_dataset(&tokenizer, &shards, &DatasetSettings::default()).expect("build");
        assert_eq!(dataset.malformed, 2);
        assert_eq!(dataset.train.len() + dataset.holdout.len(), 2);
    }

    #[test]
    fn batch_payload_matches_rows() {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_a.jsonl"), fixture("shard_b.jsonl")];
        let dataset =
            build_dataset(&tokenizer, &shards, &DatasetSettings::default()).expect("build");
        let batch = dataset.train_batch();
        let tokens = batch
            .payload
            .get("tokens")
            .and_then(|value| value.as_array());
        let mask = batch.payload.get("mask").and_then(|value| value.as_array());
        assert!(tokens.is_some());
        assert!(mask.is_some());
        assert_eq!(tokens.map(Vec::len), Some(dataset.train.len()));
        for (index, row) in dataset.train.iter().enumerate() {
            let sequence = &tokens.expect("tokens")[index];
            assert_eq!(sequence.as_array().map(Vec::len), Some(row.tokens.len()));
            assert!(sequence.as_array().map(Vec::len) >= Some(2));
            assert_eq!(
                mask.expect("mask")[index]
                    .as_array()
                    .map(|sequence| sequence.len()),
                Some(row.tokens.len())
            );
        }
    }

    #[test]
    fn drafter_pairs_carry_verified_tokens() {
        let tokenizer = tokenizer();
        let shards = [fixture("shard_b.jsonl")];
        let dataset =
            build_dataset(&tokenizer, &shards, &DatasetSettings::default()).expect("build");
        let pairs = dataset.drafter_pairs();
        assert_eq!(pairs.len(), 1);
        let pair = &pairs[0];
        assert_eq!(pair.verified, vec![12, 45, 7, 91]);
        let row = row_of(&dataset, "sha256:conv-b1");
        assert_eq!(pair.context, row.tokens[..3].to_vec());
    }

    #[test]
    fn same_shards_build_bit_for_bit_identical_datasets() {
        let (first, second) = build_twice(&DatasetSettings::default());
        assert_eq!(first, second);
        assert_eq!(first.train_batch().payload, second.train_batch().payload);
    }
}
