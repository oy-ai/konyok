// SPDX-License-Identifier: Apache-2.0

//! Test support (not used by the engine): a small byte-level tokenizer with ChatML special tokens
//! and a few multi-byte pieces, so grammar and server tests run without model files. Token
//! boundaries deliberately straddle grammar boundaries (`"{\""`, `"\":"`, `"</parameter>"`).

use konyok_core::{Error, Result};
use konyok_tokenizer::{SpecialTokens, TokenId, Tokenizer};

/// Added tokens after the 256 byte tokens: `(text, special)`.
pub const ADDED: &[(&str, bool)] = &[
    ("<|im_start|>", true),
    ("<|im_end|>", true),
    ("<|endoftext|>", true),
    ("<think>", false),
    ("</think>", false),
    ("<tool_call>", false),
    ("</tool_call>", false),
    ("<tool_response>", false),
    ("</tool_response>", false),
    ("<function=", false),
    ("</function>", false),
    ("<parameter=", false),
    ("</parameter>", false),
    ("{\"", false),
    ("\":", false),
    ("\": ", false),
    ("\", \"", false),
    ("\"}", false),
    ("true", false),
    ("false", false),
    ("null", false),
    ("assistant", false),
    ("user", false),
    ("\n\n", false),
    ("Hello", false),
    (" world", false),
];

/// Id of an added token.
pub fn added_id(text: &str) -> Option<TokenId> {
    ADDED
        .iter()
        .position(|(t, _)| *t == text)
        .map(|i| 256 + i as TokenId)
}

/// The test tokenizer: ids 0-255 are bytes, then [`ADDED`]. Encoding is greedy longest match.
#[derive(Debug, Clone)]
pub struct ByteTokenizer {
    special: SpecialTokens,
    template: Option<String>,
    /// The texts of [`ByteTokenizer::with_special`].
    marked: Vec<String>,
}

impl Default for ByteTokenizer {
    fn default() -> Self {
        Self::new(None)
    }
}

impl ByteTokenizer {
    pub fn new(template: Option<String>) -> Self {
        let im_end = added_id("<|im_end|>");
        let eot_text = added_id("<|endoftext|>");
        ByteTokenizer {
            special: SpecialTokens {
                bos: None,
                eos: im_end,
                eot: im_end.into_iter().chain(eot_text).collect(),
                pad: eot_text,
                mask: None,
                cls: None,
                sep: None,
            },
            template,
            marked: Vec::new(),
        }
    }

    /// Makes `texts` special tokens: those of [`ADDED`] keep their ids, the others follow after it.
    #[must_use]
    pub fn with_special(mut self, texts: &[&str]) -> Self {
        self.marked = texts.iter().map(|text| text.to_string()).collect();
        self
    }

    /// The tokens after the 256 bytes: text and id.
    fn added(&self) -> impl Iterator<Item = (&str, TokenId)> {
        let own = self.marked.iter().map(String::as_str);
        ADDED
            .iter()
            .map(|(text, _)| *text)
            .chain(own.filter(|text| added_id(text).is_none()))
            .zip(256..)
    }

    fn piece(&self, id: TokenId) -> Option<&[u8]> {
        let (text, _) = self.added().find(|(_, added)| *added == id)?;
        Some(text.as_bytes())
    }
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str, _add_special: bool) -> Result<Vec<TokenId>> {
        let b = text.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            let mut best: Option<(usize, TokenId)> = None;
            for (t, id) in self.added() {
                let t = t.as_bytes();
                if b[i..].starts_with(t) && best.is_none_or(|(l, _)| t.len() > l) {
                    best = Some((t.len(), id));
                }
            }
            match best {
                Some((l, id)) => {
                    out.push(id);
                    i += l;
                }
                None => {
                    out.push(TokenId::from(b[i]));
                    i += 1;
                }
            }
        }
        Ok(out)
    }

    fn decode(&self, ids: &[TokenId], skip_special: bool) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special && self.is_special(id) {
                continue;
            }
            bytes.extend_from_slice(&self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn token_bytes(&self, id: TokenId) -> Result<Vec<u8>> {
        if id < 256 {
            return Ok(vec![id as u8]);
        }
        self.piece(id)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| Error::InvalidInput(format!("token {id} out of range")))
    }

    fn vocab_size(&self) -> usize {
        256 + self.added().count()
    }

    fn special(&self) -> &SpecialTokens {
        &self.special
    }

    fn chat_template(&self) -> Option<&str> {
        self.template.as_deref()
    }

    fn token_to_id(&self, text: &str) -> Option<TokenId> {
        let added = self.added().find(|(added, _)| *added == text);
        added.map(|(_, id)| id).or_else(|| {
            let b = text.as_bytes();
            (b.len() == 1).then(|| TokenId::from(b[0]))
        })
    }

    fn is_special(&self, id: TokenId) -> bool {
        self.added().any(|(text, added)| {
            added == id
                && (ADDED.contains(&(text, true))
                    || self.marked.iter().any(|marked| marked == text))
        })
    }
}

/// A deterministic "closing" preference over tokens: grammar-driven decoding with these logits
/// ends quickly (EOS, quotes and closing brackets first, `,` before more digits, `1` before `0`,
/// which exclusive minimums often refuse, longer pieces before equal shorter ones). `salt` perturbs
/// the order a little.
pub fn closing_logits(tok: &dyn Tokenizer, salt: u64) -> Vec<f32> {
    let n = tok.vocab_size();
    let mut out = vec![0.0f32; n];
    for (id, v) in out.iter_mut().enumerate() {
        let id = id as TokenId;
        let bytes = tok.token_bytes(id).unwrap_or_default();
        let first = bytes.first().copied().unwrap_or(0);
        let base = if tok.special().eot.contains(&id) {
            100.0
        } else {
            match first {
                b'"' => 90.0,
                b'}' => 80.0,
                b']' => 79.0,
                b',' => 70.0,
                b'1' => 61.0,
                b'0'..=b'9' => 60.0 - f32::from(first - b'0') * 0.1,
                b'a'..=b'z' => 50.0 - f32::from(first - b'a') * 0.1,
                b'A'..=b'Z' => 49.0 - f32::from(first - b'A') * 0.1,
                b'-' => 40.0,
                b' ' => 5.0,
                b'\n' | b'\t' | b'\r' => 1.0,
                b'\\' => 0.5,
                _ => 10.0,
            }
        };
        let h = (u64::from(id) ^ salt)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(17);
        *v = base + bytes.len().min(8) as f32 * 0.01 + (h % 1000) as f32 * 1e-5;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let t = ByteTokenizer::default();
        let s = "<|im_start|>user\n{\"a\": true}жк<|im_end|>";
        let ids = t.encode(s, false).unwrap();
        assert_eq!(ids[0], added_id("<|im_start|>").unwrap());
        assert_eq!(t.decode(&ids, false).unwrap(), s);
        assert_eq!(t.decode(&ids, true).unwrap(), "user\n{\"a\": true}жк");
    }
}
