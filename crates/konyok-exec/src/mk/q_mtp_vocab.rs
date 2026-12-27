// SPDX-License-Identifier: Apache-2.0

//! Task F-q-22 (H;  §3.6; stub from S-q-8): the MTP draft head's
//! sub-vocabulary, the token choice of `mtp_subvocab` of `plugins/konyok-model-qwen4exp/src/metal/
//! mod.rs` (`163–226` at `4c1df10`, `@m 244–338`): GPT-2 byte-level BPE decoded, kept are every
//! non-normal token (`token_type != 1`), byte tokens that are not UTF-8, Cyrillic tokens, and Latin
//! (below U+3000) tokens below `lim` (`KONYOK_Q4X_MTP_VOCAB_LIM`, read by the seam). The rows and the
//! map are the seam's (`mk/q_mtp.rs` `sub`).
//!
//! Replace the `not_yet` body by the moved loop (from `let mut dec = HashMap::new();` to the
//! end of the `for (i, t)` loop; `t.as_str()` = `toks[i]`, the type = `types[i]` as an integer).

use std::collections::HashMap;

use konyok_core::Result;

/// The kept token ids in increasing order: `toks` the vocabulary (`None`: not a string), `types`
/// its `token_type` list.
pub(crate) fn ids(
    toks: &[Option<&str>],
    types: Option<&[Option<f64>]>,
    lim: usize,
) -> Result<Vec<u32>> {
    let mut dec = HashMap::new();
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut extra = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    for (b, c) in bs.iter().zip(&cs) {
        if let Some(ch) = char::from_u32(*c) {
            dec.insert(ch, *b as u8);
        }
    }
    let mut ids = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        let normal = types
            .and_then(|ty| ty.get(i))
            .and_then(|v| *v)
            .is_none_or(|v| (v as i64) == 1);
        if !normal {
            ids.push(i as u32);
            continue;
        }
        let Some(s) = *t else { continue };
        let bytes: Option<Vec<u8>> = s.chars().map(|c| dec.get(&c).copied()).collect();
        let Some(bytes) = bytes else { continue };
        let keep = match std::str::from_utf8(&bytes) {
            Err(_) => true,
            Ok(u) => {
                let ascii = u.is_ascii();
                let cyr = u
                    .chars()
                    .all(|c| c.is_ascii() || ('\u{400}'..'\u{530}').contains(&c));
                let latin = u.chars().all(|c| (c as u32) < 0x3000);
                (!ascii && cyr) || (i < lim && latin)
            }
        };
        if keep {
            ids.push(i as u32);
        }
    }
    Ok(ids)
}
