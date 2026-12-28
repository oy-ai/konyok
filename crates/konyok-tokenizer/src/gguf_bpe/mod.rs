// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! `gguf_bpe`: the byte-level BPE tokenizer stored in a GGUF (`tokenizer.ggml.model = "gpt2"`),
//! a line-for-line port of llama.cpp-hh's `llm_tokenizer_bpe_session` (`src/llama-vocab.cpp`).
//!
//! Why a port and not `tokenizers::Tokenizer` (the plan in ARCHITECTURE.md §6.4): the oracle for
//! bonsai is llama.cpp-hh, and three of its steps are not expressible with the `tokenizers` crate's
//! components bit-exactly:
//! * **special-token partitioning** (`tokenizer_st_partition`): every CONTROL / USER_DEFINED /
//!   UNKNOWN token is split out of the text, longest first, before pre-tokenization;
//! * **pre-tokenization** by llama.cpp's hand-written splitter for the `pre` type (for `qwen35`
//!   `unicode_regex_split_custom_qwen35`, see [`split`]) over llama.cpp's own Unicode tables
//!   ([`unicode_data`], generated from the fork);
//! * **merging** by a rank queue over symbol *strings* (a merged string that is not in the vocab
//!   falls back to its single-byte tokens) and decoding by token attribute (CONTROL pieces only when
//!   special tokens are rendered, UNUSED tokens decode to nothing).
//!
//! Supported pre-tokenizer types: `qwen35` (bonsai) and the llama3 family (`pixtral` = Dory) and `gemma4` (SPM-style BPE on raw UTF-8). Any other `tokenizer.ggml.pre` is an error
//! naming it — a guessed regex would silently produce different ids.

mod special;
pub(crate) mod split;
#[rustfmt::skip]
mod unicode_data;

use crate::{SpecialTokens, TokenId, Tokenizer, TokenizerFactory, TokenizerRegistry};
use konyok_core::{Error, Plugin, Result, register};
use konyok_loader::source::{MetaValue, Metadata, WeightSource};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

/// llama.cpp token types (`tokenizer.ggml.token_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Undefined,
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
    fn from_i64(v: i64) -> Option<TokenType> {
        Some(match v {
            0 => TokenType::Undefined,
            1 => TokenType::Normal,
            2 => TokenType::Unknown,
            3 => TokenType::Control,
            4 => TokenType::UserDefined,
            5 => TokenType::Unused,
            6 => TokenType::Byte,
            _ => return None,
        })
    }

    /// Split out of raw text before pre-tokenization (`cache_special_tokens`).
    fn is_partitioned(self) -> bool {
        matches!(
            self,
            TokenType::Control | TokenType::UserDefined | TokenType::Unknown
        )
    }
}

/// Texts llama.cpp treats as end-of-generation (`special_eog_ids`: the EOG list plus the Qwen FIM
/// pad/repo/sep tokens), `src/llama-vocab.cpp`.
pub const EOG_TEXTS: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|fim_pad|>",
    "<fim-pad>",
    "<fim_pad>",
    "<PAD>",
    "[PAD]",
    "<|fim_repo|>",
    "<|repo_name|>",
    "<fim-repo>",
    "<REPO>",
    "<reponame>",
    "<|file_sep|>",
];

/// Texts llama.cpp forces to CONTROL when found in the vocab (EOT/EOM/FIM/EOG detection by text).
pub const CONTROL_LOOKING: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "<｜end▁of▁sentence｜>",
    "<end_of_utterance>",
    "<|eom_id|>",
    "<|fim_prefix|>",
    "<fim-prefix>",
    "<fim_prefix>",
    "<｜fim▁begin｜>",
    "<PRE>",
    "▁<PRE>",
    "<|code_prefix|>",
    "<|prefix|>",
    "<|fim_suffix|>",
    "<fim-suffix>",
    "<fim_suffix>",
    "<｜fim▁hole｜>",
    "<SUF>",
    "▁<SUF>",
    "<|code_suffix|>",
    "<|suffix|>",
    "<|fim_middle|>",
    "<fim-middle>",
    "<fim_middle>",
    "<｜fim▁end｜>",
    "<MID>",
    "▁<MID>",
    "<|code_middle|>",
    "<|middle|>",
    "<|fim_pad|>",
    "<fim-pad>",
    "<fim_pad>",
    "<PAD>",
    "[PAD]",
    "<|fim_repo|>",
    "<|repo_name|>",
    "<fim-repo>",
    "<REPO>",
    "<reponame>",
    "<|file_sep|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "</s>",
    "[EOS]",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "[e~[",
];

/// The accepted `tokenizer.ggml.model` and `tokenizer.ggml.pre` names with their splitters,
/// from `data/gguf_names.txt`: one `kind name splitter` row per non-comment line.
const GGUF_NAMES: &str = include_str!("../../data/gguf_names.txt");

/// The rows of the data file as (kind, GGUF name, splitter); comment and blank lines skipped.
fn name_rows() -> impl Iterator<Item = (&'static str, &'static str, &'static str)> {
    GGUF_NAMES.lines().filter_map(|line| {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            return None;
        }
        let mut words = line.split_whitespace();
        Some((words.next()?, words.next()?, words.next()?))
    })
}

/// The splitter the data file gives a kind and a GGUF name, or `None` when the name is not listed.
fn splitter_for(kind: &str, name: &str) -> Option<&'static str> {
    name_rows()
        .find(|(row_kind, row_name, _)| *row_kind == kind && *row_name == name)
        .map(|(_, _, splitter)| splitter)
}

/// The names the data file lists for a kind, each quoted, joined with `, ` for error messages.
fn supported_names(kind: &str) -> String {
    name_rows()
        .filter(|(row_kind, _, _)| *row_kind == kind)
        .map(|(_, name, _)| format!("{name:?}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Supported `tokenizer.ggml.pre` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pre {
    Qwen35,
    /// llama.cpp `qwen4` (Qwen4): the qwen35 splitter with `ignore_merges` (and `clean_spaces = false`,
    /// which this tokenizer never applies).
    Qwen4,
    /// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2` (`qwen2`: Qwen2 / Qwen2.5 / Qwen3; `deepseek-r1-qwen`, `megrez`).
    Qwen2,
    /// llama.cpp `LLAMA_VOCAB_PRE_TYPE_LLAMA3` (`llama3`, `llama-v3`, `llama-bpe`, `falcon3`,
    /// `falcon-h1`, `pixtral`, `midm-2.0`, `lfm2`, `jina-v5-nano`): the llama3 splitter and
    /// `ignore_merges` (a pre-token that is itself a vocab entry is emitted whole).
    Llama3,
    /// llama.cpp `LLAMA_VOCAB_PRE_TYPE_GEMMA4` (`gemma4`): SPM-style BPE. Spaces are escaped to
    /// `▁` (`escape_whitespaces`), words are newline / non-newline runs (`[^\n]+|[\n]+`), merges
    /// run on raw UTF-8 (`byte_encode = false`), a missing piece falls back to `<0xXX>` byte
    /// tokens, a newline-only word that is a vocab entry is emitted whole (llama.cpp PR 21343) and
    /// BOS is always added (PR 21500).
    Gemma4,
    /// llama.cpp `LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM` (`deepseek-v3`, and `joyai-llm` /
    /// `hunyuan-dense` / `hy_v4`, which share its regexes): three regexes applied in turn through
    /// llama.cpp's generic `std::regex` path ([`split::split_deepseek3`]).
    Deepseek3,
}

impl Pre {
    /// The variant the data file's splitter column names, or `None` when no variant carries it.
    fn from_label(label: &str) -> Option<Pre> {
        match label {
            "Qwen35" => Some(Pre::Qwen35),
            "Qwen4" => Some(Pre::Qwen4),
            "Qwen2" => Some(Pre::Qwen2),
            "Llama3" => Some(Pre::Llama3),
            "Gemma4" => Some(Pre::Gemma4),
            "Deepseek3" => Some(Pre::Deepseek3),
            _ => None,
        }
    }

    /// llama.cpp `ignore_merges` for this pre type.
    fn ignore_merges(self) -> bool {
        matches!(self, Pre::Llama3 | Pre::Qwen4)
    }

    /// GPT-2 byte-level encoding of words (`byte_encode`).
    fn byte_encode(self) -> bool {
        !matches!(self, Pre::Gemma4)
    }
}

/// SPM's escaped space, U+2581.
const ESCAPED_SPACE: char = '\u{2581}';

/// Gemma4's word split `[^\n]+|[\n]+`: lengths (in chars) of alternating newline / other runs.
fn split_newline_runs(cpts: &[char]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < cpts.len() {
        let nl = cpts[i] == '\n';
        let start = i;
        while i < cpts.len() && (cpts[i] == '\n') == nl {
            i += 1;
        }
        out.push(i - start);
    }
    out
}

/// `<0xXX>` byte-token text -> the byte.
fn hex_byte_token(text: &str) -> Option<u8> {
    let h = text.strip_prefix("<0x")?.strip_suffix('>')?;
    if h.len() != 2 {
        return None;
    }
    u8::from_str_radix(h, 16).ok()
}

/// One entry of the id merge table: the rank of the merge and the id of its merged text, if the
/// merged text is a token.
#[derive(Clone, Copy)]
struct MergeEntry {
    rank: u32,
    merged: Option<TokenId>,
}

/// The two merge tables over `merges`, in merge order: the string table `"left right"` -> rank for
/// every merge, and the id table `(left id << 32) | right id` -> rank and merged id for the merges
/// whose two sides are both tokens. A duplicate pair keeps the rank of its first merge, as the
/// string table does. Errors when a merge has no `" "` separator.
fn rank_tables(
    merges: &[String],
    token_to_id: &HashMap<String, TokenId>,
) -> Result<(HashMap<String, u32>, HashMap<u64, MergeEntry>)> {
    let mut ranks = HashMap::with_capacity(merges.len());
    let mut merge_ranks = HashMap::with_capacity(merges.len());
    for (rank, m) in merges.iter().enumerate() {
        let pos = m
            .char_indices()
            .skip(1)
            .find(|&(_, c)| c == ' ')
            .map(|(i, _)| i)
            .ok_or_else(|| Error::Format(format!("merge {rank} {m:?} has no separator")))?;
        let (left, right) = (&m[..pos], &m[pos + 1..]);
        ranks
            .entry(format!("{} {}", left, right))
            .or_insert(rank as u32);
        if let (Some(&left_id), Some(&right_id)) = (token_to_id.get(left), token_to_id.get(right)) {
            let pair = (u64::from(left_id) << 32) | u64::from(right_id);
            let joined = format!("{left}{right}");
            merge_ranks.entry(pair).or_insert(MergeEntry {
                rank: rank as u32,
                merged: token_to_id.get(joined.as_str()).copied(),
            });
        }
    }
    Ok((ranks, merge_ranks))
}

/// One queued candidate merge. Ordered by `(rank, left, right, size)` alone, so the merge order of
/// the queue is the one the string ranks gave; it carries the id of the merged text, so applying a
/// merge needs no further lookup. `merged` is `None` for a pair found through the string table.
#[derive(Clone, Copy)]
struct QueueEntry {
    rank: u32,
    left: usize,
    right: usize,
    size: usize,
    merged: Option<TokenId>,
}

impl PartialEq for QueueEntry {
    fn eq(&self, other: &Self) -> bool {
        (self.rank, self.left, self.right, self.size)
            == (other.rank, other.left, other.right, other.size)
    }
}

impl Eq for QueueEntry {}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.rank, self.left, self.right, self.size).cmp(&(
            other.rank,
            other.left,
            other.right,
            other.size,
        ))
    }
}

/// The GGUF byte-level BPE tokenizer.
pub struct GgufBpe {
    tokens: Vec<String>,
    types: Vec<TokenType>,
    token_to_id: HashMap<String, TokenId>,
    /// `"left right"` -> rank
    ranks: HashMap<String, u32>,
    /// partitioned tokens, longest text first (ties: lower id first)
    special_cache: Vec<TokenId>,
    /// byte index over the `special_cache` texts: one pass over the text finds which of them occur
    special_index: special::SpecialIndex,
    /// `(left id << 32) | right id` -> rank and merged id, for merges whose both sides are tokens
    merge_ranks: HashMap<u64, MergeEntry>,
    special: SpecialTokens,
    add_bos: bool,
    add_eos: bool,
    pre: Pre,
    chat_template: Option<String>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl std::fmt::Debug for GgufBpe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufBpe")
            .field("vocab", &self.tokens.len())
            .field("merges", &self.ranks.len())
            .field("pre", &self.pre)
            .field("special", &self.special)
            .finish()
    }
}

fn str_array(meta: &Metadata, key: &str) -> Result<Vec<String>> {
    meta.require(key)?
        .as_array()
        .ok_or_else(|| Error::Format(format!("{key} is not an array")))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| Error::Format(format!("{key} holds a non-string")))
        })
        .collect()
}

/// A special-token id; one outside the vocabulary counts as absent (llama.cpp ignores it with a
/// warning).
fn opt_id(meta: &Metadata, key: &str, n_vocab: usize) -> Result<Option<TokenId>> {
    match meta.get(key) {
        None => Ok(None),
        Some(v) => {
            let id = v
                .as_u64()
                .ok_or_else(|| Error::Format(format!("{key} is not an unsigned integer")))?;
            if id as usize >= n_vocab {
                return Ok(None);
            }
            Ok(Some(id as TokenId))
        }
    }
}

/// The variant the data file selects for a model: a `-` splitter reads `tokenizer.ggml.pre`
/// and resolves its label through the file, any other splitter forces that variant.
fn chosen_for(meta: &Metadata, model: &str, splitter: &str) -> Result<Pre> {
    if splitter != "-" {
        return Pre::from_label(splitter).ok_or_else(|| {
            Error::Internal(format!(
                "gguf_bpe: {model:?} names the unknown splitter {splitter:?}"
            ))
        });
    }
    let label = meta
        .get("tokenizer.ggml.pre")
        .and_then(MetaValue::as_str)
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "gguf_bpe: tokenizer.ggml.pre is missing (supported: {})",
                supported_names("pre")
            ))
        })?;
    let variant = splitter_for("pre", label).ok_or_else(|| {
        Error::Unsupported(format!(
            "gguf_bpe: tokenizer.ggml.pre {label:?} (supported: {})",
            supported_names("pre")
        ))
    })?;
    Pre::from_label(variant).ok_or_else(|| {
        Error::Internal(format!(
            "gguf_bpe: {label:?} names the unknown splitter {variant:?}"
        ))
    })
}

impl GgufBpe {
    /// Build from GGUF metadata (`tokenizer.ggml.*`), as llama.cpp's `load` does: model `gemma4` is BPE
    /// with the pre-tokenizer forced to `gemma4` and `add_bos` on; the later of two equal tokens takes
    /// the id; a merge splits at its first space after the first character; tokens whose text looks
    /// like a control token become CONTROL whatever type the file gives them.
    pub fn from_metadata(meta: &Metadata) -> Result<GgufBpe> {
        let model = meta.str("tokenizer.ggml.model")?;
        let splitter = splitter_for("model", model).ok_or_else(|| {
            Error::Unsupported(format!(
                "gguf_bpe: tokenizer.ggml.model {model:?} (supported: {})",
                supported_names("model")
            ))
        })?;
        let chosen = chosen_for(meta, model, splitter)?;
        let tokens = str_array(meta, "tokenizer.ggml.tokens")?;
        let n = tokens.len();
        if n == 0 || n > u32::MAX as usize {
            return Err(Error::Format(format!("gguf_bpe: vocab of {n} tokens")));
        }
        let types: Vec<TokenType> = match meta.get("tokenizer.ggml.token_type") {
            None => vec![TokenType::Normal; n],
            Some(v) => {
                let a = v.as_array().ok_or_else(|| {
                    Error::Format("tokenizer.ggml.token_type is not an array".into())
                })?;
                if a.len() != n {
                    return Err(Error::Format(format!(
                        "tokenizer.ggml.token_type has {} entries for {n} tokens",
                        a.len()
                    )));
                }
                a.iter()
                    .map(|x| {
                        match x {
                            MetaValue::Int(i) => TokenType::from_i64(*i),
                            MetaValue::UInt(u) => {
                                i64::try_from(*u).ok().and_then(TokenType::from_i64)
                            }
                            _ => None,
                        }
                        .ok_or_else(|| Error::Format(format!("token type {x:?}")))
                    })
                    .collect::<Result<_>>()?
            }
        };
        let mut token_to_id = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as TokenId);
        }
        let merges = str_array(meta, "tokenizer.ggml.merges")?;
        let (ranks, merge_ranks) = rank_tables(&merges, &token_to_id)?;
        let mut types = types;
        for (i, t) in tokens.iter().enumerate() {
            if CONTROL_LOOKING.contains(&t.as_str()) && types[i] != TokenType::Control {
                types[i] = TokenType::Control;
            }
        }
        let mut special_cache: Vec<TokenId> = (0..n)
            .filter(|&i| types[i].is_partitioned())
            .map(|i| i as TokenId)
            .collect();
        special_cache.sort_by_key(|&id| (Reverse(tokens[id as usize].len()), id));
        let special_index = special::SpecialIndex::new(&tokens, &special_cache);

        let bos = opt_id(meta, "tokenizer.ggml.bos_token_id", n)?;
        let eos = opt_id(meta, "tokenizer.ggml.eos_token_id", n)?;
        let mut eot: Vec<TokenId> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| EOG_TEXTS.contains(&t.as_str()))
            .map(|(i, _)| i as TokenId)
            .collect();
        for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(e) = opt_id(meta, key, n)? {
                eot.push(e);
            }
        }
        eot.extend(eos);
        eot.sort_unstable();
        eot.dedup();
        let special = SpecialTokens {
            bos,
            eos,
            eot,
            pad: opt_id(meta, "tokenizer.ggml.padding_token_id", n)?,
            mask: opt_id(meta, "tokenizer.ggml.mask_token_id", n)?,
            cls: opt_id(meta, "tokenizer.ggml.cls_token_id", n)?,
            sep: opt_id(meta, "tokenizer.ggml.seperator_token_id", n)?,
        };
        let flag = |k: &str, d: bool| meta.get(k).and_then(MetaValue::as_bool).unwrap_or(d);
        let byte_to_char = split::byte_to_char_table();
        let char_to_byte = byte_to_char
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        Ok(GgufBpe {
            tokens,
            types,
            token_to_id,
            ranks,
            merge_ranks,
            special_cache,
            special_index,
            special,
            add_bos: chosen == Pre::Gemma4 || flag("tokenizer.ggml.add_bos_token", false),
            add_eos: flag("tokenizer.ggml.add_eos_token", false),
            pre: chosen,
            chat_template: meta
                .get("tokenizer.chat_template")
                .and_then(MetaValue::as_str)
                .map(str::to_string),
            byte_to_char,
            char_to_byte,
        })
    }

    /// The token type of `id`.
    pub fn token_type(&self, id: TokenId) -> Option<TokenType> {
        self.types.get(id as usize).copied()
    }

    /// The id of an exact token text.
    pub fn token_id(&self, text: &str) -> Option<TokenId> {
        self.token_to_id.get(text).copied()
    }

    /// `tokenizer_st_partition`: raw text fragments and special ids. Without `parse_special` the
    /// control and unknown tokens are not split out; user-defined tokens always are. The byte index
    /// skips the tokens whose text does not occur in `text`: every fragment is a substring of the
    /// text, so a token absent from it cannot occur in any fragment.
    fn partition<'t>(&self, text: &'t str, parse_special: bool) -> Vec<Fragment<'t>> {
        let mut frags = vec![Fragment::Text(text)];
        if text.is_empty() {
            return Vec::new();
        }
        let hits = self.special_index.scan(text);
        for &id in &self.special_cache {
            if hits.binary_search(&id).is_err() {
                continue;
            }
            let tok = self.tokens[id as usize].as_str();
            let hidden = !parse_special
                && matches!(
                    self.token_type(id),
                    Some(TokenType::Control | TokenType::Unknown)
                );
            if hidden || tok.is_empty() {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len());
            for f in frags {
                match f {
                    Fragment::Text(mut s) => {
                        while let Some(at) = s.find(tok) {
                            if at > 0 {
                                next.push(Fragment::Text(&s[..at]));
                            }
                            next.push(Fragment::Token(id));
                            s = &s[at + tok.len()..];
                        }
                        if !s.is_empty() {
                            next.push(Fragment::Text(s));
                        }
                    }
                    t => next.push(t),
                }
            }
            frags = next;
        }
        frags
    }

    fn rank(&self, left: &str, right: &str, buf: &mut String) -> Option<u32> {
        buf.clear();
        buf.push_str(left);
        buf.push(' ');
        buf.push_str(right);
        self.ranks.get(buf.as_str()).copied()
    }

    /// `llm_tokenizer_bpe_session::tokenize` for one raw fragment.
    fn bpe_fragment(&self, text: &str, out: &mut Vec<TokenId>) {
        if self.pre == Pre::Gemma4 {
            return self.bpe_fragment_gemma4(text, out);
        }
        let cpts: Vec<char> = text.chars().collect();
        let cpt_u32: Vec<u32> = cpts.iter().map(|&c| u32::from(c)).collect();
        let lens = match self.pre {
            Pre::Qwen35 | Pre::Qwen4 => split::split_qwen35(&cpt_u32),
            Pre::Qwen2 => split::split_qwen2(&cpt_u32),
            Pre::Llama3 => split::split_llama3(&cpt_u32),
            Pre::Deepseek3 => split::split_deepseek3(&cpt_u32),
            Pre::Gemma4 => split_newline_runs(&cpts),
        };
        let mut at = 0usize;
        let mut key = String::new();
        for len in lens {
            let word_chars = &cpts[at..at + len];
            at += len;
            let mut word = String::with_capacity(len * 2);
            let mut buf = [0u8; 4];
            for c in word_chars {
                for &b in c.encode_utf8(&mut buf).as_bytes() {
                    word.push(self.byte_to_char[usize::from(b)]);
                }
            }
            if self.pre.ignore_merges()
                && let Some(&id) = self.token_to_id.get(word.as_str())
            {
                out.push(id);
                continue;
            }
            self.bpe_word(&word, &mut key, out);
        }
    }

    /// Gemma4: escape spaces, split into newline / non-newline runs, merge raw UTF-8.
    fn bpe_fragment_gemma4(&self, text: &str, out: &mut Vec<TokenId>) {
        let cpts: Vec<char> = text
            .chars()
            .map(|c| if c == ' ' { ESCAPED_SPACE } else { c })
            .collect();
        let mut at = 0usize;
        let mut key = String::new();
        for len in split_newline_runs(&cpts) {
            let word: String = cpts[at..at + len].iter().collect();
            at += len;
            if word.chars().all(|c| c == '\n')
                && let Some(&id) = self.token_to_id.get(word.as_str())
            {
                out.push(id);
                continue;
            }
            self.bpe_word(&word, &mut key, out);
        }
    }

    /// Merges the best-ranked pair of `word` until none is left. The queue is a min-heap on (rank,
    /// left symbol); an entry whose merged length no longer matches is outdated and skipped. Each
    /// symbol keeps the id of its text: a pair of two ids is looked up in the id merge table, a pair
    /// with an id-less side falls back to the string rank table. A symbol that is not a token
    /// becomes one token per byte: `<0xXX>` tokens in a raw UTF-8 vocabulary (gemma4), else each
    /// byte of the byte-level text, as llama.cpp does.
    fn bpe_word(&self, word: &str, key: &mut String, out: &mut Vec<TokenId>) {
        #[derive(Clone, Copy)]
        struct Sym {
            start: usize,
            len: usize,
            prev: Option<usize>,
            next: Option<usize>,
            id: Option<TokenId>,
        }
        let mut syms: Vec<Sym> = Vec::with_capacity(word.len());
        let starts: Vec<usize> = word.char_indices().map(|(i, _)| i).collect();
        for (k, &s) in starts.iter().enumerate() {
            let e = starts.get(k + 1).copied().unwrap_or(word.len());
            syms.push(Sym {
                start: s,
                len: e - s,
                prev: k.checked_sub(1),
                next: (k + 1 < starts.len()).then_some(k + 1),
                id: self.token_to_id.get(&word[s..e]).copied(),
            });
        }
        let text = |s: &Sym| &word[s.start..s.start + s.len];
        let mut queue: BinaryHeap<Reverse<QueueEntry>> = BinaryHeap::new();
        let push = |l: usize, r: usize, syms: &[Sym], q: &mut BinaryHeap<_>, key: &mut String| {
            let (ls, rs) = (&syms[l], &syms[r]);
            let size = ls.len + rs.len;
            let entry = match (ls.id, rs.id) {
                (Some(left_id), Some(right_id)) => {
                    let pair = (u64::from(left_id) << 32) | u64::from(right_id);
                    self.merge_ranks
                        .get(&pair)
                        .copied()
                        .map(|merge| QueueEntry {
                            rank: merge.rank,
                            left: l,
                            right: r,
                            size,
                            merged: merge.merged,
                        })
                }
                _ => self.rank(text(ls), text(rs), key).map(|rank| QueueEntry {
                    rank,
                    left: l,
                    right: r,
                    size,
                    merged: None,
                }),
            };
            if let Some(entry) = entry {
                q.push(Reverse(entry));
            }
        };
        for i in 1..syms.len() {
            push(i - 1, i, &syms, &mut queue, key);
        }
        while let Some(Reverse(entry)) = queue.pop() {
            let QueueEntry {
                left: l,
                right: r,
                size,
                merged,
                ..
            } = entry;
            let (ls, rs) = (syms[l], syms[r]);
            if ls.len == 0 || rs.len == 0 || ls.next != Some(r) || ls.len + rs.len != size {
                continue;
            }
            let merged_text = &word[ls.start..ls.start + ls.len + rs.len];
            syms[l].len += rs.len;
            syms[l].id = match (ls.id, rs.id) {
                (Some(_), Some(_)) => merged,
                _ => self.token_to_id.get(merged_text).copied(),
            };
            syms[r].len = 0;
            syms[l].next = rs.next;
            if let Some(n) = rs.next {
                syms[n].prev = Some(l);
            }
            if let Some(p) = syms[l].prev {
                push(p, l, &syms, &mut queue, key);
            }
            if let Some(n) = syms[l].next {
                push(l, n, &syms, &mut queue, key);
            }
        }
        for s in syms.iter().filter(|s| s.len > 0) {
            let piece = text(s);
            match self.token_to_id.get(piece) {
                Some(&id) => out.push(id),
                None if !self.pre.byte_encode() => {
                    for &b in piece.as_bytes() {
                        if let Some(&id) = self.token_to_id.get(format!("<0x{b:02X}>").as_str()) {
                            out.push(id);
                        }
                    }
                }
                None => {
                    for &b in piece.as_bytes() {
                        let one = [b];
                        if let Some(&id) = std::str::from_utf8(&one)
                            .ok()
                            .and_then(|t| self.token_to_id.get(t))
                        {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// `llama_decode_text`: byte-level piece -> bytes; a char outside the byte map becomes llama.cpp's
    /// `[UNK_BYTE_0x..]` marker.
    fn decode_text(&self, text: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(text.len());
        for c in text.chars() {
            match self.char_to_byte.get(&c) {
                Some(&b) => out.push(b),
                None => {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(b"[UNK_BYTE_0x");
                    for b in c.encode_utf8(&mut buf).as_bytes() {
                        out.extend_from_slice(format!("{b:02x}").as_bytes());
                    }
                    out.extend_from_slice(text.as_bytes());
                    out.push(b']');
                }
            }
        }
        out
    }

    /// `token_to_piece(token, special)` for BPE vocabularies.
    pub fn piece(&self, id: TokenId, special: bool) -> Result<Vec<u8>> {
        let i = id as usize;
        let (text, ty) = match (self.tokens.get(i), self.types.get(i)) {
            (Some(t), Some(ty)) => (t, *ty),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "token id {id} outside the vocab of {}",
                    self.tokens.len()
                )));
            }
        };
        Ok(match ty {
            TokenType::Control | TokenType::Unknown if !special => Vec::new(),
            TokenType::Control | TokenType::Unknown | TokenType::UserDefined => {
                text.as_bytes().to_vec()
            }
            TokenType::Normal if !self.pre.byte_encode() => {
                text.replace(ESCAPED_SPACE, " ").into_bytes()
            }
            TokenType::Byte if !self.pre.byte_encode() => match hex_byte_token(text) {
                Some(b) => vec![b],
                None => text.as_bytes().to_vec(),
            },
            TokenType::Normal => self.decode_text(text),
            TokenType::Byte => self.decode_text(text),
            TokenType::Unused | TokenType::Undefined => Vec::new(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Fragment<'t> {
    Text(&'t str),
    Token(TokenId),
}

impl GgufBpe {
    fn encode_parsed(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<TokenId> {
        let mut out = Vec::new();
        if add_special
            && self.add_bos
            && let Some(b) = self.special.bos
        {
            out.push(b);
        }
        for f in self.partition(text, parse_special) {
            match f {
                Fragment::Text(t) => self.bpe_fragment(t, &mut out),
                Fragment::Token(id) => out.push(id),
            }
        }
        if add_special
            && self.add_eos
            && let Some(e) = self.special.eos
        {
            out.push(e);
        }
        out
    }
}

impl Tokenizer for GgufBpe {
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>> {
        Ok(self.encode_parsed(text, add_special, true))
    }

    fn encode_plain(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>> {
        Ok(self.encode_parsed(text, add_special, false))
    }

    fn decode(&self, ids: &[TokenId], skip_special: bool) -> Result<String> {
        let mut ids = ids;
        if skip_special && self.add_bos && ids.first().copied() == self.special.bos {
            ids = &ids[1..];
        }
        if skip_special && self.add_eos && ids.last().copied() == self.special.eos {
            ids = &ids[..ids.len() - 1];
        }
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend(self.piece(id, !skip_special)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn token_bytes(&self, id: TokenId) -> Result<Vec<u8>> {
        self.piece(id, true)
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    fn special(&self) -> &SpecialTokens {
        &self.special
    }

    fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    fn token_to_id(&self, text: &str) -> Option<TokenId> {
        self.token_id(text)
    }

    fn is_special(&self, id: TokenId) -> bool {
        matches!(
            self.token_type(id),
            Some(TokenType::Control | TokenType::Unknown)
        )
    }
}

/// The `gguf_bpe` factory.
#[derive(Debug)]
pub struct GgufBpeFactory;

impl Plugin for GgufBpeFactory {
    fn id(&self) -> &'static str {
        "gguf_bpe"
    }
    fn description(&self) -> &'static str {
        "GGUF BPE (tokenizer.ggml.model = gpt2 | gemma4), llama.cpp-exact (pre: qwen35, llama3 family, gemma4)"
    }
}

impl TokenizerFactory for GgufBpeFactory {
    fn can_build(&self, source: &dyn WeightSource) -> bool {
        source
            .metadata()
            .get("tokenizer.ggml.model")
            .and_then(MetaValue::as_str)
            .is_some_and(|model| splitter_for("model", model).is_some())
    }

    fn build(&self, source: &dyn WeightSource) -> Result<Box<dyn Tokenizer>> {
        Ok(Box::new(GgufBpe::from_metadata(source.metadata())?))
    }
}

register!(TokenizerRegistry, GgufBpeFactory);
