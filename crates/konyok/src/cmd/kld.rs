// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Reader and scorer of the base files `llama-perplexity --kl-divergence-base` writes, with the
//! arithmetic of its `--kl-divergence` run.
//!
//! Layout, little-endian: `_logits_`, context `u32`, vocabulary `i32`, chunk count `i32`,
//! `context * chunks` token ids `i32`; then per chunk `context - 1 - context / 2` rows of
//! `2 * ((vocabulary + 1) / 2) + 4` `u16`. A row starts with two `f32` (scale, lowest log
//! probability); entry `token` decodes to `scale * value + lowest`. Row `row` of a chunk is the
//! distribution after position `context / 2 + row`.

use konyok_core::{Error, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const MAGIC: &[u8; 8] = b"_logits_";
const HEADER_BYTES: u64 = 20;
/// Base entries at or below this log probability do not enter the divergence sum.
const LOG_PROBABILITY_FLOOR: f32 = -16.0;
const PERCENTILES: [(&str, f64); 10] = [
    ("99.9", 0.999),
    ("99", 0.99),
    ("95", 0.95),
    ("90", 0.9),
    ("75", 0.75),
    ("25", 0.25),
    ("10", 0.1),
    ("5", 0.05),
    ("1", 0.01),
    ("0.1", 0.001),
];

/// The header and tokens of a base file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    pub context: usize,
    pub vocabulary: usize,
    pub chunks: usize,
}

impl Shape {
    /// First scored position of a chunk.
    pub fn first(&self) -> usize {
        self.context / 2
    }

    /// Scored rows of one chunk.
    pub fn rows(&self) -> usize {
        self.context - 1 - self.first()
    }

    fn row_bytes(&self) -> usize {
        (2 * self.vocabulary.div_ceil(2) + 4) * 2
    }

    fn file_bytes(&self) -> Option<u64> {
        let tokens = (self.context as u64)
            .checked_mul(self.chunks as u64)?
            .checked_mul(4)?;
        let data = (self.rows() as u64)
            .checked_mul(self.chunks as u64)?
            .checked_mul(self.row_bytes() as u64)?;
        HEADER_BYTES.checked_add(tokens)?.checked_add(data)
    }
}

/// An open base file, read one row at a time.
#[derive(Debug)]
pub struct Base<Source: Read> {
    pub shape: Shape,
    /// `context * chunks` token ids.
    pub tokens: Vec<u32>,
    source: Source,
}

/// One decoded base row.
#[derive(Debug, Clone, PartialEq)]
pub struct BaseRow {
    pub scale: f32,
    pub lowest: f32,
    pub values: Vec<u16>,
}

impl BaseRow {
    /// The log probability of `token`.
    pub fn log_probability(&self, token: usize) -> f32 {
        self.scale * f32::from(self.values[token]) + self.lowest
    }
}

fn read_exact(source: &mut impl Read, buffer: &mut [u8]) -> Result<()> {
    source
        .read_exact(buffer)
        .map_err(|error| Error::Format(format!("kld file: {error}")))
}

fn read_word(source: &mut impl Read) -> Result<[u8; 4]> {
    let mut word = [0u8; 4];
    read_exact(source, &mut word)?;
    Ok(word)
}

/// Open `path`, checking its length against its header before anything is allocated.
pub fn open(path: &Path) -> Result<Base<BufReader<File>>> {
    let context = || path.display().to_string();
    let file = File::open(path).map_err(|error| Error::io(context(), error))?;
    let length = file
        .metadata()
        .map_err(|error| Error::io(context(), error))?
        .len();
    Base::read(BufReader::new(file), length)
}

impl<Source: Read> Base<Source> {
    /// Read the header and tokens of a file of `length` bytes.
    pub fn read(mut source: Source, length: u64) -> Result<Self> {
        let mut magic = [0u8; 8];
        read_exact(&mut source, &mut magic)?;
        if &magic != MAGIC {
            return Err(Error::Format("kld file: no `_logits_` magic".into()));
        }
        let context = u32::from_le_bytes(read_word(&mut source)?) as usize;
        let vocabulary = i32::from_le_bytes(read_word(&mut source)?);
        let chunks = i32::from_le_bytes(read_word(&mut source)?);
        let shape = Shape {
            context,
            vocabulary: usize::try_from(vocabulary).unwrap_or(0),
            chunks: usize::try_from(chunks).unwrap_or(0),
        };
        if shape.context < 4 || shape.vocabulary == 0 || shape.chunks == 0 {
            return Err(Error::Format(format!(
                "kld file: context {context}, vocabulary {vocabulary}, chunks {chunks}"
            )));
        }
        if shape.file_bytes() != Some(length) {
            return Err(Error::Format(format!(
                "kld file: {length} bytes do not match {shape:?}"
            )));
        }
        let mut tokens = Vec::with_capacity(shape.context * shape.chunks);
        for _ in 0..shape.context * shape.chunks {
            let token = i32::from_le_bytes(read_word(&mut source)?);
            let token = u32::try_from(token)
                .ok()
                .filter(|&token| (token as usize) < shape.vocabulary)
                .ok_or_else(|| {
                    Error::Format(format!("kld file: token {token} outside the vocabulary"))
                })?;
            tokens.push(token);
        }
        Ok(Base {
            shape,
            tokens,
            source,
        })
    }

    /// The next row, in file order.
    pub fn next_row(&mut self) -> Result<BaseRow> {
        let scale = f32::from_le_bytes(read_word(&mut self.source)?);
        let lowest = f32::from_le_bytes(read_word(&mut self.source)?);
        let mut bytes = vec![0u8; self.shape.row_bytes() - 8];
        read_exact(&mut self.source, &mut bytes)?;
        let values = bytes
            .chunks_exact(2)
            .take(self.shape.vocabulary)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        Ok(BaseRow {
            scale,
            lowest,
            values,
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Position {
    negative_log: f64,
    base_negative_log: f64,
    divergence: f64,
    difference: f64,
    same_top: bool,
}

/// First maximum of `values`.
fn top(values: impl Iterator<Item = f32>) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (index, value) in values.enumerate() {
        if value > best.1 {
            best = (index, value);
        }
    }
    best.0
}

fn position(logits: &[f32], base: &BaseRow, target: usize) -> Position {
    let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits
        .iter()
        .map(|&logit| f64::from((logit - highest).exp()))
        .sum();
    let log_sum = sum.ln() as f32;
    let negative_log = highest + log_sum - logits[target];
    let base_negative_log = -base.log_probability(target);
    let normalizer = highest + log_sum;
    let mut divergence = 0.0f64;
    for (token, &logit) in logits.iter().enumerate() {
        let log_base = base.log_probability(token);
        if log_base > LOG_PROBABILITY_FLOOR {
            divergence += f64::from(log_base.exp() * (log_base - logit + normalizer));
        }
    }
    let base_top = top((0..logits.len()).map(|token| base.log_probability(token)));
    Position {
        negative_log: f64::from(negative_log),
        base_negative_log: f64::from(base_negative_log),
        divergence,
        difference: f64::from((-negative_log).exp() - (-base_negative_log).exp()),
        same_top: top(logits.iter().copied()) == base_top,
    }
}

/// Accumulates scored positions, chunk by chunk.
#[derive(Debug, Default)]
pub struct Scorer {
    positions: Vec<Position>,
    chunk_ends: Vec<usize>,
    non_finite_rows: usize,
}

impl Scorer {
    /// Score the logits of one position against its base row; `target` is the next token.
    pub fn push(&mut self, logits: &[f32], base: &BaseRow, target: u32) -> Result<()> {
        if logits.len() != base.values.len() || target as usize >= logits.len() {
            return Err(Error::InvalidInput(format!(
                "kld score: {} logits, {} base entries, target {target}",
                logits.len(),
                base.values.len()
            )));
        }
        if logits.iter().any(|logit| !logit.is_finite()) {
            self.non_finite_rows += 1;
        }
        self.positions.push(position(logits, base, target as usize));
        Ok(())
    }

    /// Close the current chunk.
    pub fn end_chunk(&mut self) {
        self.chunk_ends.push(self.positions.len());
    }

    fn chunks(&self) -> impl Iterator<Item = &[Position]> {
        let starts = std::iter::once(0).chain(self.chunk_ends.iter().copied());
        starts
            .zip(self.chunk_ends.iter().copied())
            .map(|(start, end)| &self.positions[start..end])
    }

    /// The summary `llama-perplexity` prints, plus chunk-clustered standard errors.
    pub fn summary(&self) -> Result<Summary> {
        let count = self.positions.len();
        if count == 0 {
            return Err(Error::InvalidInput("kld score: no positions".into()));
        }
        let negative = |position: &Position| position.negative_log;
        let base_negative = |position: &Position| position.base_negative_log;
        let ratio = |position: &Position| position.negative_log - position.base_negative_log;
        let divergence = |position: &Position| position.divergence;
        let difference = |position: &Position| position.difference;

        let (mean_log, error_log) = self.mean_error(negative);
        let (base_log, base_error) = self.mean_error(base_negative);
        let covariance = if count < 10 {
            0.0
        } else {
            let product: f64 = self
                .positions
                .iter()
                .map(|position| position.negative_log * position.base_negative_log)
                .sum();
            (product / count as f64 - mean_log * base_log) / (count - 1) as f64
        };
        let perplexity = mean_log.exp();
        let base_perplexity = base_log.exp();
        let ratio_log = mean_log - base_log;
        let ratio_log_error = (error_log * error_log + base_error * base_error - 2.0 * covariance)
            .max(0.0)
            .sqrt();
        let perplexity_error = perplexity * error_log;
        let base_perplexity_error = base_perplexity * base_error;
        let difference_error = (perplexity_error * perplexity_error
            + base_perplexity_error * base_perplexity_error
            - 2.0 * perplexity * base_perplexity * covariance)
            .max(0.0)
            .sqrt();
        let correlation = if error_log > 0.0 && base_error > 0.0 {
            covariance / (error_log * base_error)
        } else {
            0.0
        };
        let same_top = self
            .positions
            .iter()
            .filter(|position| position.same_top)
            .count() as f64
            / count as f64;
        let (square, square_error) =
            self.mean_error(|position| position.difference * position.difference);
        let root = square.sqrt();
        let root_error = if root > 0.0 {
            0.5 / root * square_error
        } else {
            0.0
        };

        Ok(Summary {
            positions: count,
            chunks: self.chunk_ends.len(),
            non_finite_rows: self.non_finite_rows,
            perplexity: Estimate::new(perplexity, perplexity_error),
            base_perplexity: Estimate::new(base_perplexity, base_perplexity_error),
            correlation,
            log_perplexity_ratio: Estimate::new(ratio_log, ratio_log_error),
            perplexity_ratio: Estimate::new(ratio_log.exp(), ratio_log.exp() * ratio_log_error),
            perplexity_difference: Estimate::new(perplexity - base_perplexity, difference_error),
            divergence: self.distribution(divergence),
            probability_difference: self.distribution(difference),
            probability_difference_rms: Estimate::new(root, root_error),
            same_top: Estimate::new(
                same_top,
                (same_top * (1.0 - same_top) / (count.max(2) - 1) as f64).sqrt(),
            ),
            clustered_log_perplexity_error: self.clustered_error(negative),
            clustered_log_ratio_error: self.clustered_error(ratio),
            chunk_divergence: self
                .chunks()
                .map(|chunk| chunk.iter().map(divergence).sum::<f64>() / chunk.len().max(1) as f64)
                .collect(),
        })
    }

    /// Mean and the independent-sample standard error, zero for ten positions or fewer.
    fn mean_error(&self, value: impl Fn(&Position) -> f64) -> (f64, f64) {
        let count = self.positions.len();
        let sum: f64 = self.positions.iter().map(&value).sum();
        let squares: f64 = self
            .positions
            .iter()
            .map(|position| value(position) * value(position))
            .sum();
        let mean = sum / count as f64;
        let variance = squares / count as f64 - mean * mean;
        let error = if variance > 0.0 && count > 10 {
            (variance / (count - 1) as f64).sqrt()
        } else {
            0.0
        };
        (mean, error)
    }

    /// Standard error of the mean with chunks as clusters; `None` for one chunk.
    fn clustered_error(&self, value: impl Fn(&Position) -> f64) -> Option<f64> {
        let clusters = self.chunk_ends.len();
        if clusters < 2 {
            return None;
        }
        let (mean, _) = self.mean_error(&value);
        let squares: f64 = self
            .chunks()
            .map(|chunk| {
                let residual: f64 = chunk.iter().map(|position| value(position) - mean).sum();
                residual * residual
            })
            .sum();
        let correction = clusters as f64 / (clusters - 1) as f64;
        Some((correction * squares).sqrt() / self.positions.len() as f64)
    }

    fn distribution(&self, value: impl Fn(&Position) -> f64) -> Distribution {
        let (mean, error) = self.mean_error(&value);
        let mut sorted: Vec<f64> = self.positions.iter().map(&value).collect();
        sorted.sort_by(f64::total_cmp);
        let at = |fraction: f64| percentile(&sorted, fraction);
        Distribution {
            mean: Estimate::new(mean, error),
            clustered_error: self.clustered_error(&value),
            maximum: at(1.0),
            median: at(0.5),
            minimum: at(0.0),
            percentiles: PERCENTILES
                .iter()
                .map(|&(label, fraction)| (label, at(fraction)))
                .collect(),
        }
    }
}

/// Linear interpolation between the order statistics of `sorted` (not empty).
fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let place = fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = place as usize;
    let weight = place - lower as f64;
    let upper = (lower + 1).min(sorted.len() - 1);
    (1.0 - weight) * sorted[lower] + weight * sorted[upper]
}

/// A value with its standard error.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Estimate {
    pub value: f64,
    pub error: f64,
}

impl Estimate {
    fn new(value: f64, error: f64) -> Self {
        Estimate { value, error }
    }
}

/// Mean, tails and percentiles of a per-position quantity.
#[derive(Debug, Clone, Serialize)]
pub struct Distribution {
    pub mean: Estimate,
    pub clustered_error: Option<f64>,
    pub maximum: f64,
    pub median: f64,
    pub minimum: f64,
    /// Percentile (`"99.9"`) to value, the set `llama-perplexity` prints.
    pub percentiles: BTreeMap<&'static str, f64>,
}

/// The result of scoring a model against a base file.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub positions: usize,
    pub chunks: usize,
    pub non_finite_rows: usize,
    pub perplexity: Estimate,
    pub base_perplexity: Estimate,
    pub correlation: f64,
    pub log_perplexity_ratio: Estimate,
    pub perplexity_ratio: Estimate,
    pub perplexity_difference: Estimate,
    pub divergence: Distribution,
    pub probability_difference: Distribution,
    pub probability_difference_rms: Estimate,
    pub same_top: Estimate,
    pub clustered_log_perplexity_error: Option<f64>,
    pub clustered_log_ratio_error: Option<f64>,
    pub chunk_divergence: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONTEXT: usize = 8;
    const VOCABULARY: usize = 5;
    const CHUNKS: usize = 2;

    fn logits(chunk: usize, row: usize) -> Vec<f32> {
        (0..VOCABULARY)
            .map(|token| ((chunk * 7 + row * 3 + token * 5) % 11) as f32 * 0.5)
            .collect()
    }

    fn log_probabilities(logits: &[f32]) -> Vec<f32> {
        let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&logit| (logit - highest).exp()).sum();
        logits
            .iter()
            .map(|&logit| logit - highest - sum.ln())
            .collect()
    }

    fn file() -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend((CONTEXT as u32).to_le_bytes());
        out.extend((VOCABULARY as i32).to_le_bytes());
        out.extend((CHUNKS as i32).to_le_bytes());
        for token in 0..CONTEXT * CHUNKS {
            out.extend(((token % VOCABULARY) as i32).to_le_bytes());
        }
        for chunk in 0..CHUNKS {
            for row in 0..CONTEXT - 1 - CONTEXT / 2 {
                let exact = log_probabilities(&logits(chunk, row));
                let highest = exact.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lowest = exact
                    .iter()
                    .copied()
                    .fold(f32::INFINITY, f32::min)
                    .max(highest - 16.0);
                let scale = (highest - lowest) / 65535.0;
                out.extend(scale.to_le_bytes());
                out.extend(lowest.to_le_bytes());
                for value in &exact {
                    let code = ((value - lowest) / scale).round_ties_even() as u16;
                    out.extend(code.to_le_bytes());
                }
                out.extend(0u16.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn a_synthetic_file_round_trips_within_half_a_step() {
        let bytes = file();
        let mut base = Base::read(bytes.as_slice(), bytes.len() as u64).unwrap();
        assert_eq!(
            base.shape,
            Shape {
                context: CONTEXT,
                vocabulary: VOCABULARY,
                chunks: CHUNKS
            }
        );
        assert_eq!(base.tokens.len(), CONTEXT * CHUNKS);
        let mut scorer = Scorer::default();
        for chunk in 0..CHUNKS {
            for row in 0..base.shape.rows() {
                let decoded = base.next_row().unwrap();
                for (token, exact) in log_probabilities(&logits(chunk, row)).iter().enumerate() {
                    let error = (decoded.log_probability(token) - exact).abs();
                    assert!(error <= decoded.scale / 2.0 + 1e-5, "{error}");
                }
                scorer.push(&logits(chunk, row), &decoded, 1).unwrap();
            }
            scorer.end_chunk();
        }
        let summary = scorer.summary().unwrap();
        assert_eq!(summary.positions, CHUNKS * (CONTEXT - 1 - CONTEXT / 2));
        assert_eq!(summary.chunks, CHUNKS);
        assert!(summary.divergence.maximum.abs() < 1e-3);
        assert!(summary.log_perplexity_ratio.value.abs() < 1e-3);
        assert_eq!(summary.same_top.value, 1.0);
    }

    #[test]
    fn another_distribution_has_a_positive_divergence() {
        let bytes = file();
        let mut base = Base::read(bytes.as_slice(), bytes.len() as u64).unwrap();
        let row = base.next_row().unwrap();
        let mut scorer = Scorer::default();
        scorer.push(&[0.0; VOCABULARY], &row, 0).unwrap();
        scorer.end_chunk();
        let summary = scorer.summary().unwrap();
        assert!(summary.divergence.mean.value > 0.01);
        assert_eq!(summary.clustered_log_ratio_error, None);
    }

    #[test]
    fn a_wrong_length_or_magic_is_refused() {
        let bytes = file();
        let short = &bytes[..bytes.len() - 2];
        assert!(Base::read(short, short.len() as u64).is_err());
        let mut wrong = bytes.clone();
        wrong[0] = b'x';
        assert!(Base::read(wrong.as_slice(), wrong.len() as u64).is_err());
    }

    #[test]
    fn percentiles_interpolate() {
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 0.5), 2.5);
        assert_eq!(percentile(&[1.0], 0.99), 1.0);
    }
}
