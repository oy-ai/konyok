// SPDX-License-Identifier: Apache-2.0

#![doc = include_str!("../README.md")]
#![allow(missing_docs)]
#![allow(rustdoc::private_intra_doc_links)]

pub mod chat;
pub mod gguf_bpe;
pub mod hf_json;
pub mod stream;

use konyok_core::{Error, Plugin, Result, declare_registry};
use konyok_loader::WeightSource;
use serde::{Deserialize, Serialize};

/// Token id.
pub type TokenId = u32;

/// Special tokens a runtime needs to know about.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialTokens {
    pub bos: Option<TokenId>,
    pub eos: Option<TokenId>,
    /// End-of-generation tokens (`<|im_end|>`, `<|endoftext|>`, ... and `eos`); generation stops on
    /// any of them. For GGUF vocabularies this is llama.cpp's `special_eog_ids`.
    pub eot: Vec<TokenId>,
    pub pad: Option<TokenId>,
    pub mask: Option<TokenId>,
    pub cls: Option<TokenId>,
    pub sep: Option<TokenId>,
}

/// A tokenizer. Object-safe, thread-safe.
///
/// `encode` recognises special-token text (`"<|im_start|>"` becomes one id), as llama.cpp's
/// `parse_special = true` and HF's added-token matching do; [`Tokenizer::encode_plain`] reads the
/// same text as ordinary characters.
pub trait Tokenizer: Send + Sync + std::fmt::Debug {
    /// Encode text. `add_special` adds BOS/CLS... as the model's post-processor says.
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>>;

    /// [`Tokenizer::encode`] with llama.cpp's `parse_special = false`: the text of a control or
    /// unknown token is tokenized like any other text, user-defined tokens still match, and
    /// `add_special` acts as in `encode`. A tokenizer without this mode returns `Unsupported`.
    fn encode_plain(&self, _text: &str, _add_special: bool) -> Result<Vec<TokenId>> {
        Err(Error::Unsupported(format!(
            "{self:?}: tokenizing without special-token parsing"
        )))
    }

    /// Decode ids to text. `skip_special` drops control/special tokens. Invalid UTF-8 (a sequence
    /// cut mid-character) is replaced with U+FFFD.
    fn decode(&self, ids: &[TokenId], skip_special: bool) -> Result<String>;

    /// Raw bytes of one token's piece, special tokens rendered (for streaming and grammar engines).
    fn token_bytes(&self, id: TokenId) -> Result<Vec<u8>>;

    fn vocab_size(&self) -> usize;

    fn special(&self) -> &SpecialTokens;

    /// Chat template source, if the model ships one.
    fn chat_template(&self) -> Option<&str>;

    /// The id of an exact token text (vocab entry or added token), if any.
    fn token_to_id(&self, _text: &str) -> Option<TokenId> {
        None
    }

    /// Whether `id` is a special/control token (hidden by `decode(.., skip_special = true)`).
    fn is_special(&self, _id: TokenId) -> bool {
        false
    }
}

/// Builds a [`Tokenizer`] from a weight source.
pub trait TokenizerFactory: Plugin {
    /// Whether this factory recognises the source (e.g. `tokenizer.ggml.model == "gpt2"`).
    fn can_build(&self, source: &dyn WeightSource) -> bool;

    fn build(&self, source: &dyn WeightSource) -> Result<Box<dyn Tokenizer>>;
}

declare_registry!(
    /// Every compiled-in tokenizer factory.
    pub TokenizerRegistry => dyn TokenizerFactory
);

/// Build the tokenizer for `source` with the first factory (by id) that recognises it.
pub fn tokenizer_for(source: &dyn WeightSource) -> Result<Box<dyn Tokenizer>> {
    tokenizer_with_factory(source).map(|(_, t)| t)
}

/// Like [`tokenizer_for`], also returning the factory id that built it.
pub fn tokenizer_with_factory(
    source: &dyn WeightSource,
) -> Result<(&'static str, Box<dyn Tokenizer>)> {
    for f in TokenizerRegistry::all() {
        if f.can_build(source) {
            return Ok((f.id(), f.build(source)?));
        }
    }
    Err(Error::Unsupported(format!(
        "no tokenizer factory for a {} source (factories: {:?})",
        source.format(),
        TokenizerRegistry::ids()
    )))
}
