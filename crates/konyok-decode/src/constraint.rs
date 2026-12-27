// SPDX-License-Identifier: Apache-2.0

//! Constrained decoding: the [`Constraint`] plugin trait, per-request [`ConstraintState`]s and the
//! [`TokenMask`] they produce. The built-in plugins (`json_schema`, `regex`, `lark`) are llguidance
//! grammars ([`crate::grammar`]); [`Lazy`] activates a constraint only after a trigger text appears
//! (tool calls in `tool_choice = auto`, JSON after a thinking block).

use crate::grammar::GrammarEnv;
use konyok_core::{Error, Plugin, Result, declare_registry};
use konyok_tokenizer::TokenId;

/// Allowed-token mask over the vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenMask {
    /// Bit i set = token i allowed.
    pub bits: Vec<u64>,
    pub vocab: usize,
}

impl TokenMask {
    pub fn allow_all(vocab: usize) -> Self {
        let mut m = TokenMask {
            bits: vec![u64::MAX; vocab.div_ceil(64)],
            vocab,
        };
        m.clear_tail();
        m
    }

    pub fn deny_all(vocab: usize) -> Self {
        TokenMask {
            bits: vec![0; vocab.div_ceil(64)],
            vocab,
        }
    }

    fn clear_tail(&mut self) {
        let r = self.vocab % 64;
        if r != 0
            && let Some(last) = self.bits.last_mut()
        {
            *last &= (1u64 << r) - 1;
        }
    }

    pub fn allow(&mut self, id: TokenId) {
        let i = id as usize;
        if i < self.vocab {
            self.bits[i / 64] |= 1 << (i % 64);
        }
    }

    pub fn deny(&mut self, id: TokenId) {
        let i = id as usize;
        if i < self.vocab {
            self.bits[i / 64] &= !(1 << (i % 64));
        }
    }

    pub fn is_allowed(&self, id: TokenId) -> bool {
        let i = id as usize;
        i < self.vocab
            && self
                .bits
                .get(i / 64)
                .is_some_and(|w| w >> (i % 64) & 1 == 1)
    }

    /// Allowed tokens.
    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// The only allowed token, if exactly one is (a *forced* token).
    pub fn single(&self) -> Option<TokenId> {
        if self.count() != 1 {
            return None;
        }
        self.iter().next()
    }

    /// Allowed ids in increasing order.
    pub fn iter(&self) -> impl Iterator<Item = TokenId> + '_ {
        self.bits.iter().enumerate().flat_map(|(w, &bits)| {
            (0..64)
                .filter(move |b| bits >> b & 1 == 1)
                .map(move |b| (w * 64 + b) as TokenId)
        })
    }

    /// Set disallowed logits to -inf (`logits` may be longer than the vocabulary: padding rows of
    /// the output matrix are disallowed).
    pub fn apply(&self, logits: &mut [f32]) -> Result<()> {
        if logits.len() < self.vocab {
            return Err(Error::InvalidInput(format!(
                "mask for {} tokens, logits for {}",
                self.vocab,
                logits.len()
            )));
        }
        for (i, l) in logits.iter_mut().enumerate() {
            if !u32::try_from(i).is_ok_and(|id| self.is_allowed(id)) {
                *l = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }
}

/// Per-request constraint state.
pub trait ConstraintState: Send {
    /// Mask for the next token; `None` = unconstrained at this position (a lazy constraint that
    /// has not triggered yet).
    fn mask(&mut self) -> Result<Option<TokenMask>>;

    /// Consume the sampled token (`Err` if it violates the constraint).
    fn advance(&mut self, id: TokenId) -> Result<()>;

    /// The constraint is satisfied and accepts no more tokens (the request should stop).
    fn is_done(&self) -> bool;

    /// The constraint is active (a lazy one has triggered).
    fn is_active(&self) -> bool {
        true
    }

    /// Tokens the grammar forces next (llguidance fast-forward), without consuming them. The
    /// sampler forces single-allowed tokens one by one; a multi-token decode step can feed these
    /// in one forward (M3).
    fn forced(&mut self) -> Vec<TokenId> {
        Vec::new()
    }
}

/// A constraint kind (`json_schema`, `regex`, `lark`).
pub trait Constraint: Plugin {
    /// Start a constraint from its spec (a JSON schema, a regex string, a lark grammar) over the
    /// model's grammar environment.
    fn start(&self, spec: &serde_json::Value, env: &GrammarEnv)
    -> Result<Box<dyn ConstraintState>>;

    /// The spec as a lark grammar body usable inside a larger grammar (`%json {..}`, a regex
    /// lexeme, the grammar itself); `None` when it cannot be embedded.
    fn as_lark(&self, spec: &serde_json::Value) -> Result<Option<String>>;
}

declare_registry!(
    /// Every compiled-in constraint kind.
    pub ConstraintRegistry => dyn Constraint
);

/// A constraint that switches on during generation.
///
/// * With a `trigger` (`"<tool_call>"`): generation is free until the trigger text appears
///   (searched only after `after`, when set: a thinking block's end); then the constraint takes
///   over from the trigger's first byte (the trigger, as the tokens of a tag
///   ([`GrammarEnv::tag`]), and whatever followed it in the same token are replayed through the grammar; if that replay does not parse, the constraint stays off and
///   the output is left to the lenient parser).
/// * Without a trigger: the constraint is on right after `after` (or from the start), and until
///   its first byte whitespace-only tokens are also allowed (they are not fed to the grammar): the
///   blank lines between `</think>` and a JSON answer.
pub struct Lazy {
    env: GrammarEnv,
    /// Builds the inner constraint at activation.
    start: ConstraintStart,
    trigger: Option<String>,
    after: Option<Vec<u8>>,
    text: Vec<u8>,
    /// Where scanning for the trigger starts (`after` seen).
    scan_from: Option<usize>,
    inner: Option<Box<dyn ConstraintState>>,
    /// Trigger-less mode before the grammar's first byte.
    leading: bool,
    /// A replay failed: stay off.
    gave_up: bool,
}

impl std::fmt::Debug for Lazy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lazy")
            .field("trigger", &self.trigger)
            .field("active", &self.inner.is_some())
            .finish()
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Builds a constraint when a [`Lazy`] activates.
pub type ConstraintStart = Box<dyn FnMut(&GrammarEnv) -> Result<Box<dyn ConstraintState>> + Send>;

impl Lazy {
    /// `trigger` = text that switches the constraint on (`"<tool_call>"`), `None` = on at once
    /// (after `after`); `after` = text that must come first (`"</think>"`), `None` = from the
    /// start.
    pub fn new(
        env: GrammarEnv,
        trigger: Option<&str>,
        after: Option<&str>,
        start: ConstraintStart,
    ) -> Result<Lazy> {
        let mut l = Lazy {
            env,
            start,
            trigger: trigger.map(str::to_string),
            after: after.map(|a| a.as_bytes().to_vec()),
            text: Vec::new(),
            scan_from: if after.is_none() { Some(0) } else { None },
            inner: None,
            leading: false,
            gave_up: false,
        };
        l.try_activate()?;
        Ok(l)
    }

    fn try_activate(&mut self) -> Result<()> {
        if self.inner.is_some() || self.gave_up {
            return Ok(());
        }
        if self.scan_from.is_none()
            && let Some(a) = &self.after
            && let Some(p) = find(&self.text, a)
        {
            self.scan_from = Some(p + a.len());
        }
        let Some(from) = self.scan_from else {
            return Ok(());
        };
        let at = match &self.trigger {
            Some(t) => match find(&self.text[from..], t.as_bytes()) {
                Some(rel) => from + rel,
                None => return Ok(()),
            },
            None => from,
        };
        let mut inner = (self.start)(&self.env)?;
        let mut region = &self.text[at..];
        let mut replay = Vec::new();
        if let Some(trigger) = &self.trigger {
            replay = self.env.tag_tokens(trigger);
            region = &region[trigger.len()..];
        } else {
            let ws = region
                .iter()
                .take_while(|b| b.is_ascii_whitespace())
                .count();
            region = &region[ws..];
            self.leading = region.is_empty();
        }
        replay.extend(self.env.tokenize_bytes(region));
        for t in replay {
            if inner.advance(t).is_err() {
                self.gave_up = true;
                return Ok(());
            }
        }
        self.inner = Some(inner);
        Ok(())
    }
}

impl ConstraintState for Lazy {
    fn mask(&mut self) -> Result<Option<TokenMask>> {
        let leading = self.leading;
        let ws = self.env.whitespace_tokens().clone();
        match self.inner.as_mut() {
            Some(c) => {
                let m = c.mask()?;
                Ok(match (m, leading) {
                    (Some(mut m), true) => {
                        for (a, b) in m.bits.iter_mut().zip(&ws.bits) {
                            *a |= *b;
                        }
                        Some(m)
                    }
                    (m, _) => m,
                })
            }
            None => Ok(None),
        }
    }

    fn advance(&mut self, id: TokenId) -> Result<()> {
        if let Some(c) = self.inner.as_mut() {
            if self.leading {
                if self.env.whitespace_tokens().is_allowed(id) {
                    return Ok(());
                }
                self.leading = false;
            }
            return c.advance(id);
        }
        self.text.extend_from_slice(&self.env.token_bytes(id));
        self.try_activate()
    }

    fn is_done(&self) -> bool {
        self.inner.as_ref().is_some_and(|c| c.is_done())
    }

    fn is_active(&self) -> bool {
        self.inner.is_some()
    }

    fn forced(&mut self) -> Vec<TokenId> {
        if self.leading {
            return Vec::new();
        }
        self.inner.as_mut().map(|c| c.forced()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_applies() {
        let mut m = TokenMask::allow_all(70);
        m.deny(66);
        let mut logits = vec![0.0f32; 72];
        m.apply(&mut logits).unwrap();
        assert_eq!(logits[66], f32::NEG_INFINITY);
        assert_eq!(logits[65], 0.0);
        assert_eq!(logits[71], f32::NEG_INFINITY);
        assert!(!m.is_allowed(70));
        assert_eq!(m.count(), 69);
        assert!(m.apply(&mut [0.0; 3]).is_err());
    }

    #[test]
    fn single_and_iter() {
        let mut m = TokenMask::deny_all(130);
        assert_eq!(m.single(), None);
        m.allow(129);
        assert_eq!(m.single(), Some(129));
        m.allow(3);
        assert_eq!(m.single(), None);
        assert_eq!(m.iter().collect::<Vec<_>>(), [3, 129]);
    }
}
