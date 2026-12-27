// SPDX-License-Identifier: Apache-2.0

//! llguidance-backed constraints: the per-model [`GrammarEnv`] (a token trie built from the
//! tokenizer's byte pieces, shared by every request of the model) and the built-in
//! [`Constraint`] plugins `json_schema`, `regex` and `lark`.
//!
//! * Token pieces come from [`Tokenizer::token_bytes`]; special/control tokens are entered with
//!   llguidance's special-token marker (`0xFF` + text), so grammar *text* never matches them and
//!   lark grammars can name them (`<|im_end|>`). End-of-generation tokens are the trie's EOS set:
//!   once the grammar accepts, the mask allows exactly them.
//! * A grammar that expects a tag of the model's own markup (a tool call's closing tag) names the
//!   special token itself where the tokenizer has one: [`GrammarEnv::tag`].
//! * Forced tokens: when the grammar leaves one token, the sampler takes it without a draw
//!   ([`TokenMask::single`]); `forced()` exposes llguidance's fast-forward tokens.
//! * JSON: llguidance's JSON-schema compiler with bounded whitespace between tokens
//!   (`[ \t\n\r]{1,20}`, like llama.cpp's `space` rule) — an unbounded whitespace run is a
//!   classic failure loop of small models.
//! * Schemas compile `lenient`: keywords llguidance does not implement (`uniqueItems`, some
//!   `format`s) are ignored instead of failing the request, as llama.cpp's converter does; the
//!   output then honours every implemented keyword.
//! * Every compile and step is panic-contained by the caller (`guard::catch`): llguidance asserts
//!   on some malformed inputs.

use crate::constraint::{Constraint, ConstraintRegistry, ConstraintState, TokenMask};
use konyok_core::{Error, Plugin, Result, register};
use konyok_tokenizer::{TokenId, Tokenizer};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenizerEnv};
use llguidance::{Matcher, ParserFactory};
use std::sync::Arc;

/// A piece of [`Markup`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    Text(String),
    Special(TokenId),
}

/// A piece of a grammar that stands for fixed output: text, and the special tokens in it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Markup {
    pieces: Vec<Piece>,
}

impl Markup {
    /// `text` after what is there. It stays text, whatever tokens it spells.
    #[must_use]
    pub fn text(mut self, text: &str) -> Markup {
        match self.pieces.last_mut() {
            _ if text.is_empty() => {}
            Some(Piece::Text(before)) => before.push_str(text),
            _ => self.pieces.push(Piece::Text(text.to_string())),
        }
        self
    }

    /// `other` after what is there.
    #[must_use]
    pub fn then(self, other: &Markup) -> Markup {
        other.pieces.iter().fold(self, |markup, piece| match piece {
            Piece::Text(text) => markup.text(text),
            Piece::Special(id) => markup.special(*id),
        })
    }

    fn special(mut self, id: TokenId) -> Markup {
        self.pieces.push(Piece::Special(id));
        self
    }

    /// The Lark symbols that match it.
    pub fn lark(&self) -> Result<String> {
        if self.pieces.is_empty() {
            return lark_text("");
        }
        let symbols: Vec<String> = self
            .pieces
            .iter()
            .map(|piece| match piece {
                Piece::Text(text) => lark_text(text),
                Piece::Special(id) => Ok(format!("<[{id}]>")),
            })
            .collect::<Result<_>>()?;
        Ok(symbols.join(" "))
    }

    /// The text before its first special token, and the rest; `None` when it has no special token.
    pub fn split_at_special(&self) -> Option<(&str, Markup)> {
        let (before, rest) = match self.pieces.as_slice() {
            [Piece::Text(text), rest @ ..] => (text.as_str(), rest),
            rest => ("", rest),
        };
        (!rest.is_empty()).then(|| {
            let pieces = rest.to_vec();
            (before, Markup { pieces })
        })
    }
}

/// `text` as a Lark string literal.
pub(crate) fn lark_text(text: &str) -> Result<String> {
    serde_json::to_string(text).map_err(|e| Error::Internal(e.to_string()))
}

/// Whitespace llguidance's JSON grammar may put between tokens.
pub const JSON_WHITESPACE: &str = r"[\x20\x0A\x0D\x09]{1,20}";

struct TrieEnv {
    trie: TokTrie,
}

impl TokenizerEnv for TrieEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<u32> {
        self.trie.greedy_tokenize(s)
    }

    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

struct Inner {
    factory: ParserFactory,
    env: TokEnv,
    vocab: usize,
    /// Tokens made only of ASCII whitespace.
    ws: TokenMask,
}

/// The grammar environment of one tokenizer (cheap to clone; build once per loaded model).
#[derive(Clone)]
pub struct GrammarEnv {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for GrammarEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarEnv")
            .field("vocab", &self.inner.vocab)
            .finish()
    }
}

impl GrammarEnv {
    /// Build the trie from `tok`'s byte pieces (≈ 0.1-0.5 s for a 250k vocabulary).
    pub fn new(tok: &dyn Tokenizer) -> Result<GrammarEnv> {
        let vocab = tok.vocab_size();
        if vocab == 0 || vocab > u32::MAX as usize {
            return Err(Error::InvalidInput(format!(
                "tokenizer vocabulary of {vocab} tokens"
            )));
        }
        let mut words = Vec::with_capacity(vocab);
        let mut ws = TokenMask::deny_all(vocab);
        for id in 0..vocab as TokenId {
            let mut bytes = tok.token_bytes(id).unwrap_or_default();
            if !bytes.is_empty() && !tok.is_special(id) && bytes.iter().all(u8::is_ascii_whitespace)
            {
                ws.allow(id);
            }
            if bytes.is_empty() {
                bytes = format!("<[{id}]>").into_bytes();
                bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
            } else if tok.is_special(id) {
                bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
            }
            words.push(bytes);
        }
        let special = tok.special();
        let mut eos: Vec<TokenId> = special.eot.clone();
        if let Some(e) = special.eos
            && !eos.contains(&e)
        {
            eos.push(e);
        }
        eos.retain(|&e| (e as usize) < vocab);
        let first = *eos.first().ok_or_else(|| {
            Error::InvalidInput("tokenizer has no end-of-generation token".into())
        })?;
        let info = TokRxInfo::new(vocab as u32, first);
        let trie = konyok_core::guard::catch("token trie", || {
            Ok(TokTrie::from(&info, &words).with_eos_tokens(&eos))
        })?;
        let env: TokEnv = Arc::new(TrieEnv { trie });
        let mut factory = ParserFactory::new_simple(&env)
            .map_err(|e| Error::Internal(format!("llguidance factory: {e}")))?;
        factory.quiet();
        Ok(GrammarEnv {
            inner: Arc::new(Inner {
                factory,
                env,
                vocab,
                ws,
            }),
        })
    }

    /// Tokens the trie knows (the mask width).
    pub fn vocab(&self) -> usize {
        self.inner.vocab
    }

    /// Tokens made only of ASCII whitespace (allowed before a lazily started constraint).
    pub fn whitespace_tokens(&self) -> &TokenMask {
        &self.inner.ws
    }

    /// The end-of-generation tokens the grammar accepts at its end.
    pub fn eos_tokens(&self) -> Vec<TokenId> {
        self.inner.env.tok_trie().eos_tokens().to_vec()
    }

    /// A token's bytes as the trie stores them (special tokens carry the `0xFF` marker).
    pub fn token_bytes(&self, id: TokenId) -> Vec<u8> {
        let t = self.inner.env.tok_trie();
        if (id as usize) < t.vocab_size() {
            t.token(id).to_vec()
        } else {
            Vec::new()
        }
    }

    /// Some tokenisation of `bytes` (greedy over the trie; grammar state only depends on bytes).
    pub fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.inner.env.tokenize_bytes(bytes)
    }

    /// `text`, a tag of the model's own markup, as the prompt has it: a part that is a special
    /// token stands for that token (the longest one, from the left), the rest is text.
    pub fn tag(&self, text: &str) -> Markup {
        let mut markup = Markup::default();
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            let (id, len) = self.special_prefix(rest);
            markup = match id {
                Some(id) => markup.special(id),
                None => markup.text(&rest[..first.len_utf8()]),
            };
            rest = &rest[if id.is_some() { len } else { first.len_utf8() }..];
        }
        markup
    }

    /// The longest special token `text` starts with, and its bytes.
    fn special_prefix(&self, text: &str) -> (Option<TokenId>, usize) {
        let tokens = self.inner.env.tok_trie();
        let mut found = (None, 0);
        let mut node = tokens.child_at_byte(tokens.root(), TokTrie::SPECIAL_TOKEN_MARKER);
        for (at, byte) in text.bytes().enumerate() {
            node = node.and_then(|node| tokens.child_at_byte(node, byte));
            let Some(node) = node else { break };
            if let Some(id) = node.token_id()
                && text.is_char_boundary(at + 1)
            {
                found = (Some(id), at + 1);
            }
        }
        found
    }

    /// The tokens of a tag ([`GrammarEnv::tag`]).
    pub fn tag_tokens(&self, text: &str) -> Vec<TokenId> {
        self.tag(text)
            .pieces
            .iter()
            .flat_map(|piece| match piece {
                Piece::Text(text) => self.tokenize_bytes(text.as_bytes()),
                Piece::Special(id) => vec![*id],
            })
            .collect()
    }

    /// Compile a grammar into a fresh constraint state.
    pub fn compile(&self, grammar: TopLevelGrammar) -> Result<GrammarState> {
        let inner = self.inner.clone();
        let matcher = konyok_core::guard::catch("grammar compile", || {
            Ok(Matcher::new(inner.factory.create_parser(grammar)))
        })?;
        if let Some(e) = matcher.get_error() {
            return Err(Error::InvalidInput(format!("grammar: {e}")));
        }
        Ok(GrammarState {
            matcher,
            vocab: self.inner.vocab,
            eos: self.eos_tokens(),
            done: false,
            may_break_off: false,
        })
    }

    /// Compile a lark grammar.
    pub fn compile_lark(&self, lark: &str) -> Result<GrammarState> {
        self.compile(TopLevelGrammar::from_lark(lark.to_string()))
    }
}

/// One request's grammar (an llguidance `Matcher`).
pub struct GrammarState {
    matcher: Matcher,
    vocab: usize,
    eos: Vec<TokenId>,
    done: bool,
    may_break_off: bool,
}

impl std::fmt::Debug for GrammarState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarState")
            .field("done", &self.done)
            .finish()
    }
}

fn llg_err(what: &str, e: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("constraint {what}: {e}"))
}

impl GrammarState {
    /// The model may end the answer inside free text (a string value), where nothing else bounds what
    /// it writes; the text is then not a sentence of the grammar. In every other state the grammar
    /// itself leads to its end.
    pub fn with_break_off(mut self) -> GrammarState {
        self.may_break_off = true;
        self
    }

    /// `mask` is one of free text: it leaves most of the vocabulary open.
    fn takes_free_text(&self, mask: &TokenMask) -> bool {
        mask.count() * 2 > self.vocab
    }

    /// The grammar accepts the text so far as complete.
    pub fn is_accepting(&mut self) -> bool {
        self.matcher.is_accepting().unwrap_or(false)
    }
}

impl ConstraintState for GrammarState {
    fn mask(&mut self) -> Result<Option<TokenMask>> {
        let v = self
            .matcher
            .compute_mask_or_eos()
            .map_err(|e| llg_err("mask", e))?;
        let words = v.as_slice();
        let mut m = TokenMask::deny_all(self.vocab);
        for (i, w) in m.bits.iter_mut().enumerate() {
            let lo = u64::from(words.get(2 * i).copied().unwrap_or(0));
            let hi = u64::from(words.get(2 * i + 1).copied().unwrap_or(0));
            *w = lo | hi << 32;
        }
        let r = self.vocab % 64;
        if r != 0
            && let Some(last) = m.bits.last_mut()
        {
            *last &= (1u64 << r) - 1;
        }
        if self.may_break_off && self.takes_free_text(&m) {
            for &id in &self.eos {
                m.allow(id);
            }
        }
        Ok(Some(m))
    }

    fn advance(&mut self, id: TokenId) -> Result<()> {
        if self.eos.contains(&id) {
            if self.may_break_off || self.matcher.is_stopped() || self.is_accepting() {
                self.done = true;
                return Ok(());
            }
            return Err(llg_err(
                "advance",
                "end of generation before the grammar is complete",
            ));
        }
        self.matcher
            .consume_token(id)
            .map_err(|e| llg_err("advance", e))?;
        if self.matcher.is_stopped() {
            self.done = true;
        }
        Ok(())
    }

    fn is_done(&self) -> bool {
        self.done
    }

    fn forced(&mut self) -> Vec<TokenId> {
        self.matcher.compute_ff_tokens()
    }
}

/// A JSON schema with this engine's grammar options (bounded whitespace) merged in.
pub fn json_schema_with_options(schema: &serde_json::Value) -> Result<serde_json::Value> {
    let mut schema = match schema {
        serde_json::Value::Object(_) => schema.clone(),
        serde_json::Value::Bool(true) => serde_json::json!({}),
        other => {
            return Err(Error::InvalidInput(format!(
                "json_schema must be an object, got {other}"
            )));
        }
    };
    if let Some(o) = schema.as_object_mut()
        && !o.contains_key("x-guidance")
    {
        o.insert(
            "x-guidance".into(),
            serde_json::json!({
                "whitespace_flexible": true,
                "whitespace_pattern": JSON_WHITESPACE,
                "lenient": true,
            }),
        );
    }
    Ok(schema)
}

/// `json_schema`: OpenAI `response_format: {type: json_schema, json_schema: {schema}}`, and
/// `json_object` (spec `{"type": "object"}`).
#[derive(Debug)]
pub struct JsonSchemaConstraint;

impl Plugin for JsonSchemaConstraint {
    fn id(&self) -> &'static str {
        "json_schema"
    }
    fn description(&self) -> &'static str {
        "output is JSON valid under a JSON schema (llguidance)"
    }
}

impl Constraint for JsonSchemaConstraint {
    fn start(
        &self,
        spec: &serde_json::Value,
        env: &GrammarEnv,
    ) -> Result<Box<dyn ConstraintState>> {
        let schema = json_schema_with_options(spec)?;
        Ok(Box::new(
            env.compile(TopLevelGrammar::from_json_schema(schema))?,
        ))
    }

    fn as_lark(&self, spec: &serde_json::Value) -> Result<Option<String>> {
        let schema = json_schema_with_options(spec)?;
        Ok(Some(format!(
            "%json {}",
            serde_json::to_string(&schema).map_err(|e| Error::Internal(e.to_string()))?
        )))
    }
}

/// `regex`: the whole output matches a regular expression (spec: a string).
#[derive(Debug)]
pub struct RegexConstraint;

impl Plugin for RegexConstraint {
    fn id(&self) -> &'static str {
        "regex"
    }
    fn description(&self) -> &'static str {
        "output matches a regular expression (llguidance / derivre syntax)"
    }
}

fn spec_str<'a>(what: &str, spec: &'a serde_json::Value) -> Result<&'a str> {
    spec.as_str()
        .ok_or_else(|| Error::InvalidInput(format!("{what} constraint wants a string spec")))
}

/// `rx` as a lark regex literal (`/.../`).
pub fn lark_regex(rx: &str) -> String {
    let mut s = String::with_capacity(rx.len() + 2);
    s.push('/');
    for c in rx.chars() {
        if c == '/' {
            s.push('\\');
        }
        s.push(c);
    }
    s.push('/');
    s
}

impl Constraint for RegexConstraint {
    fn start(
        &self,
        spec: &serde_json::Value,
        env: &GrammarEnv,
    ) -> Result<Box<dyn ConstraintState>> {
        let rx = spec_str("regex", spec)?;
        Ok(Box::new(env.compile(TopLevelGrammar::from_regex(rx))?))
    }

    fn as_lark(&self, spec: &serde_json::Value) -> Result<Option<String>> {
        Ok(Some(lark_regex(spec_str("regex", spec)?)))
    }
}

/// `lark`: a Lark grammar in llguidance's dialect (spec: the grammar text, rule `start`).
#[derive(Debug)]
pub struct LarkConstraint;

impl Plugin for LarkConstraint {
    fn id(&self) -> &'static str {
        "lark"
    }
    fn description(&self) -> &'static str {
        "output derives from a Lark grammar (llguidance dialect, %json embeds JSON schemas)"
    }
}

impl Constraint for LarkConstraint {
    fn start(
        &self,
        spec: &serde_json::Value,
        env: &GrammarEnv,
    ) -> Result<Box<dyn ConstraintState>> {
        Ok(Box::new(env.compile_lark(spec_str("lark", spec)?)?))
    }

    fn as_lark(&self, _spec: &serde_json::Value) -> Result<Option<String>> {
        Ok(None)
    }
}

register!(ConstraintRegistry, JsonSchemaConstraint);
register!(ConstraintRegistry, RegexConstraint);
register!(ConstraintRegistry, LarkConstraint);
