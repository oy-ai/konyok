// SPDX-License-Identifier: Apache-2.0

//! Identity of sequence positions for prompt reuse: a text token, or row `j` of an image.
//! Contract of M3 W5-04 (`ds:serve.rs` `Key`, `prompt_keys`); stubs until it lands.

use crate::disk::{DiskKey, KEY_BYTES};
use konyok_core::{Error, Result};
use konyok_media::Media;
use konyok_tokenizer::TokenId;

/// One position: a text token, or row `j` of the image with content key `h` (`Img(h, j)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    Tok(TokenId),
    Img(u64, u32),
}

impl DiskKey for Key {
    fn encode(&self) -> [u8; KEY_BYTES] {
        let mut b = [0u8; KEY_BYTES];
        match *self {
            Key::Tok(t) => {
                b[0] = 1;
                b[4..8].copy_from_slice(&t.to_le_bytes());
            }
            Key::Img(h, j) => {
                b[0] = 2;
                b[4..8].copy_from_slice(&j.to_le_bytes());
                b[8..16].copy_from_slice(&h.to_le_bytes());
            }
        }
        b
    }
    fn decode(b: &[u8; KEY_BYTES]) -> Option<Key> {
        let a = <[u8; 4]>::try_from(&b[4..8]).ok()?;
        match b[0] {
            1 => Some(Key::Tok(TokenId::from_le_bytes(a))),
            2 => Some(Key::Img(
                u64::from_le_bytes(b[8..16].try_into().ok()?),
                u32::from_le_bytes(a),
            )),
            _ => None,
        }
    }
}

/// The keys of `prompt` with its media spans (`(at, media)`: rows `at..at + n_tokens`, in order,
/// not overlapping).
pub fn prompt_keys(prompt: &[TokenId], media: &[(usize, &Media)]) -> Result<Vec<Key>> {
    let mut k: Vec<Key> = prompt.iter().map(|&t| Key::Tok(t)).collect();
    let mut end = 0;
    for &(at, m) in media {
        if at < end || at + m.n_tokens > prompt.len() {
            return Err(Error::InvalidInput(
                "media spans overlap or run past the prompt".into(),
            ));
        }
        for j in 0..m.n_tokens {
            k[at + j] = Key::Img(m.key, j as u32);
        }
        end = at + m.n_tokens;
    }
    Ok(k)
}
