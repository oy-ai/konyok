// SPDX-License-Identifier: Apache-2.0

//! `hf_json`: an HF `tokenizer.json` through the `tokenizers` crate — the library behind Python's
//! fast tokenizers, so ids match the Python reference by construction (verified on a ≥ 1000-string
//! corpus against `tokenizers` 0.23.3 in the Laya image).
//!
//! Location: `tokenizer.json` in the snapshot root, else `tokenizer/tokenizer.json` (Laya's
//! layout); for a single weight file, next to it. Special tokens come from `tokenizer_config.json`
//! next to the `tokenizer.json` (`bos_token`, `eos_token`, `pad_token`, `mask_token`, `cls_token`,
//! `sep_token`, as strings or `{"content": ..}` objects), resolved to ids through the vocab; the chat
//! template from its `chat_template` string or a `chat_template.jinja` file.
//!
//! [`Tokenizer::token_bytes`] follows the tokenizer's decoder: byte-level vocabularies (GPT-2 style,
//! ModernBERT) map pieces back through the byte table; Metaspace/byte-fallback vocabularies (Gemma
//! style, mmBERT) turn `▁` into a space and `<0xNN>` into the byte; added tokens are their content.

use crate::gguf_bpe::split::byte_to_char_table;
use crate::{SpecialTokens, TokenId, Tokenizer, TokenizerFactory, TokenizerRegistry};
use konyok_core::{Error, Plugin, Result, register};
use konyok_loader::source::WeightSource;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// How a piece maps back to bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PieceBytes {
    ByteLevel,
    /// `▁` -> space, `<0xNN>` -> byte
    Metaspace,
    Plain,
}

/// An HF `tokenizer.json` tokenizer.
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    plain: OnceLock<tokenizers::Tokenizer>,
    special: SpecialTokens,
    special_ids: HashSet<TokenId>,
    added: HashMap<TokenId, String>,
    chat_template: Option<String>,
    mode: PieceBytes,
    char_to_byte: HashMap<char, u8>,
    path: PathBuf,
}

impl std::fmt::Debug for HfTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfTokenizer")
            .field("path", &self.path)
            .field("vocab", &self.inner.get_vocab_size(true))
            .field("mode", &self.mode)
            .field("special", &self.special)
            .finish()
    }
}

/// Where the tokenizer.json of a source lives, if anywhere.
pub fn locate(source_path: &Path) -> Option<PathBuf> {
    let dir = if source_path.is_dir() {
        source_path.to_path_buf()
    } else {
        source_path.parent()?.to_path_buf()
    };
    [
        dir.join("tokenizer.json"),
        dir.join("tokenizer").join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

fn read_json(p: &Path) -> Result<Option<serde_json::Value>> {
    if !p.is_file() {
        return Ok(None);
    }
    let b = std::fs::read(p).map_err(|e| Error::io(p.display().to_string(), e))?;
    serde_json::from_slice(&b)
        .map(Some)
        .map_err(|e| Error::Format(format!("{}: {e}", p.display())))
}

/// `"x"` or `{"content": "x"}`.
fn token_text(v: Option<&serde_json::Value>) -> Option<String> {
    match v? {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(o) => o.get("content")?.as_str().map(str::to_string),
        _ => None,
    }
}

fn decoder_mode(tokenizer_json: &serde_json::Value) -> PieceBytes {
    let text = tokenizer_json
        .get("decoder")
        .map(|d| d.to_string())
        .unwrap_or_default();
    if text.contains("\"ByteLevel\"") {
        PieceBytes::ByteLevel
    } else if text.contains("\"Metaspace\"")
        || text.contains("\"ByteFallback\"")
        || text.contains('▁')
    {
        PieceBytes::Metaspace
    } else {
        PieceBytes::Plain
    }
}

impl HfTokenizer {
    /// Load `tokenizer.json` (and the `tokenizer_config.json` beside it).
    pub fn from_file(path: &Path) -> Result<HfTokenizer> {
        let json = read_json(path)?
            .ok_or_else(|| Error::NotFound(format!("tokenizer {}", path.display())))?;
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| Error::Format(format!("tokenizer {}: {e}", path.display())))?;
        let dir = path.parent().unwrap_or(Path::new("."));
        let config = read_json(&dir.join("tokenizer_config.json"))?;
        let cfg = |k: &str| config.as_ref().and_then(|c| token_text(c.get(k)));
        let id_of = |k: &str| cfg(k).and_then(|t| inner.token_to_id(&t));
        let eos = id_of("eos_token");
        let special = SpecialTokens {
            bos: id_of("bos_token"),
            eos,
            eot: eos.into_iter().collect(),
            pad: id_of("pad_token"),
            mask: id_of("mask_token"),
            cls: id_of("cls_token"),
            sep: id_of("sep_token"),
        };
        let decoder = inner.get_added_tokens_decoder();
        let special_ids = decoder
            .iter()
            .filter(|(_, t)| t.special)
            .map(|(id, _)| *id)
            .collect();
        let added = decoder.into_iter().map(|(id, t)| (id, t.content)).collect();
        let chat_template = match config
            .as_ref()
            .and_then(|c| c.get("chat_template"))
            .and_then(|t| t.as_str())
        {
            Some(t) => Some(t.to_string()),
            None => {
                let p = dir.join("chat_template.jinja");
                if p.is_file() {
                    Some(
                        std::fs::read_to_string(&p)
                            .map_err(|e| Error::io(p.display().to_string(), e))?,
                    )
                } else {
                    None
                }
            }
        };
        let char_to_byte = byte_to_char_table()
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        Ok(HfTokenizer {
            inner,
            plain: OnceLock::new(),
            special,
            special_ids,
            added,
            chat_template,
            mode: decoder_mode(&json),
            char_to_byte,
            path: path.to_path_buf(),
        })
    }

    /// The wrapped `tokenizers` tokenizer.
    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }
}

fn tk_err(e: tokenizers::Error) -> Error {
    Error::InvalidInput(format!("tokenizer: {e}"))
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>> {
        Ok(self
            .inner
            .encode(text, add_special)
            .map_err(tk_err)?
            .get_ids()
            .to_vec())
    }

    fn encode_plain(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>> {
        let plain = self.plain.get_or_init(|| {
            let mut copy = self.inner.clone();
            copy.set_encode_special_tokens(true);
            copy
        });
        Ok(plain
            .encode(text, add_special)
            .map_err(tk_err)?
            .get_ids()
            .to_vec())
    }

    fn decode(&self, ids: &[TokenId], skip_special: bool) -> Result<String> {
        let n = self.vocab_size();
        if let Some(bad) = ids.iter().find(|&&i| i as usize >= n) {
            return Err(Error::InvalidInput(format!(
                "token id {bad} outside the vocab of {n}"
            )));
        }
        self.inner.decode(ids, skip_special).map_err(tk_err)
    }

    fn token_bytes(&self, id: TokenId) -> Result<Vec<u8>> {
        if let Some(c) = self.added.get(&id) {
            return Ok(c.as_bytes().to_vec());
        }
        let piece = self.inner.id_to_token(id).ok_or_else(|| {
            Error::InvalidInput(format!(
                "token id {id} outside the vocab of {}",
                self.vocab_size()
            ))
        })?;
        Ok(match self.mode {
            PieceBytes::ByteLevel => piece
                .chars()
                .flat_map(|c| {
                    self.char_to_byte
                        .get(&c)
                        .copied()
                        .map_or_else(|| c.to_string().into_bytes(), |b| vec![b])
                })
                .collect(),
            PieceBytes::Metaspace => {
                let hex = piece
                    .strip_prefix("<0x")
                    .and_then(|h| h.strip_suffix('>'))
                    .filter(|h| h.len() == 2)
                    .and_then(|h| u8::from_str_radix(h, 16).ok());
                match hex {
                    Some(b) => vec![b],
                    None => piece.replace('▁', " ").into_bytes(),
                }
            }
            PieceBytes::Plain => piece.into_bytes(),
        })
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn special(&self) -> &SpecialTokens {
        &self.special
    }

    fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    fn token_to_id(&self, text: &str) -> Option<TokenId> {
        self.inner.token_to_id(text)
    }

    fn is_special(&self, id: TokenId) -> bool {
        self.special_ids.contains(&id)
    }
}

/// The `hf_json` factory.
#[derive(Debug)]
pub struct HfJsonFactory;

impl Plugin for HfJsonFactory {
    fn id(&self) -> &'static str {
        "hf_json"
    }
    fn description(&self) -> &'static str {
        "HF tokenizer.json via the tokenizers crate (root or tokenizer/ subdirectory)"
    }
}

impl TokenizerFactory for HfJsonFactory {
    fn can_build(&self, source: &dyn WeightSource) -> bool {
        locate(source.path()).is_some()
    }

    fn build(&self, source: &dyn WeightSource) -> Result<Box<dyn Tokenizer>> {
        let p = locate(source.path()).ok_or_else(|| {
            Error::NotFound(format!("no tokenizer.json for {}", source.path().display()))
        })?;
        Ok(Box::new(HfTokenizer::from_file(&p)?))
    }
}

register!(TokenizerRegistry, HfJsonFactory);
