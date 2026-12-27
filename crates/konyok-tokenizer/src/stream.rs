// SPDX-License-Identifier: Apache-2.0

//! Incremental detokenisation for streaming responses.
//!
//! Tokens are byte pieces; a multi-byte character is often split across two or more tokens (byte
//! fallback, byte-level BPE). [`Detokenizer`] buffers the bytes and releases only complete UTF-8:
//! an *incomplete* trailing sequence is held until the next token completes it; a byte sequence
//! that can never become valid is replaced by U+FFFD (once per invalid sequence, as
//! `String::from_utf8_lossy` would), so the stream never stalls and never emits broken UTF-8.
//! Concatenating every `push` output and `finish` equals `String::from_utf8_lossy` of all bytes.

use crate::TokenId;

/// Accumulates token bytes and releases only complete UTF-8 text.
#[derive(Debug, Default, Clone)]
pub struct Detokenizer {
    pending: Vec<u8>,
}

impl Detokenizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one token's raw bytes; returns the text that became complete (possibly empty).
    /// Bytes that can never be valid UTF-8 become U+FFFD; an incomplete tail waits for the next token.
    pub fn push(&mut self, _id: TokenId, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(&String::from_utf8_lossy(&self.pending[..valid]));
                    match e.error_len() {
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..valid + bad);
                        }
                        None => {
                            self.pending.drain(..valid);
                            return out;
                        }
                    }
                }
            }
        }
    }

    /// Bytes held back waiting for the rest of a character.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Flush whatever remains at end of stream (an incomplete tail becomes U+FFFD).
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_multibyte_safely() {
        let bytes = "ж".as_bytes();
        let mut d = Detokenizer::new();
        assert_eq!(d.push(1, &bytes[..1]), "");
        assert_eq!(d.pending(), 1);
        assert_eq!(d.push(2, &bytes[1..]), "ж");
        assert_eq!(d.push(3, b"ok"), "ok");
        assert_eq!(d.finish(), "");
    }

    #[test]
    fn invalid_bytes_do_not_stall_or_eat_valid_tails() {
        let mut d = Detokenizer::new();
        let e = "🙂".as_bytes();
        let mut chunk = vec![b'a', 0xff];
        chunk.extend_from_slice(&e[..2]);
        assert_eq!(d.push(1, &chunk), "a\u{fffd}");
        assert_eq!(d.push(2, &e[2..]), "🙂");
        assert_eq!(d.push(3, &e[..3]), "");
        assert_eq!(d.finish(), "\u{fffd}");
    }

    #[test]
    fn byte_split_stream_equals_lossy_decode_everywhere() {
        let text = "Hi ж — 🙂👨‍👩‍👧 नमस्ते 中文 ok";
        let mut bytes = text.as_bytes().to_vec();
        bytes.insert(5, 0xC0);
        for size in 1..=5 {
            for phase in 0..size {
                let mut d = Detokenizer::new();
                let mut out = String::new();
                let mut at = 0;
                let mut first = true;
                while at < bytes.len() {
                    let n = if first { phase.max(1) } else { size };
                    first = false;
                    let end = (at + n).min(bytes.len());
                    out += &d.push(0, &bytes[at..end]);
                    at = end;
                }
                out += &d.finish();
                assert_eq!(
                    out,
                    String::from_utf8_lossy(&bytes),
                    "size {size} phase {phase}"
                );
            }
        }
    }
}
