// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! A byte trie over the texts of the special (partitioned) tokens of a GGUF BPE vocabulary, built
//! once at load. One pass over a text tries the trie at every byte position and returns the ids of
//! the special tokens whose text occurs in it, overlaps included, so [`super::partition`] can skip
//! every token that does not occur instead of searching the whole text once per token.

use crate::TokenId;
use std::collections::HashMap;

/// One trie node: the byte children and the ids of the special tokens whose text ends here.
#[derive(Debug, Default)]
struct Node {
    children: HashMap<u8, usize>,
    ids: Vec<TokenId>,
}

/// A byte trie over the texts of the partitioned tokens.
#[derive(Debug)]
pub(super) struct SpecialIndex {
    /// The node each first byte leads to; `usize::MAX` when no special text starts with the byte.
    roots: [usize; 256],
    nodes: Vec<Node>,
}

impl SpecialIndex {
    /// The index over the texts of `special_cache` (`tokens[id]` is the text of `id`); empty texts
    /// are skipped: they never occur at a byte position.
    pub(super) fn new(tokens: &[String], special_cache: &[TokenId]) -> Self {
        let mut index = SpecialIndex {
            roots: [usize::MAX; 256],
            nodes: vec![Node::default()],
        };
        for &id in special_cache {
            let bytes = tokens[id as usize].as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let mut node = 0;
            for &byte in bytes {
                let next = match index.nodes[node].children.get(&byte).copied() {
                    Some(next) => next,
                    None => {
                        index.nodes.push(Node::default());
                        let next = index.nodes.len() - 1;
                        index.nodes[node].children.insert(byte, next);
                        next
                    }
                };
                node = next;
            }
            index.nodes[node].ids.push(id);
        }
        for byte in 0..=u8::MAX {
            let child = index.nodes[0].children.get(&byte).copied();
            index.roots[usize::from(byte)] = child.unwrap_or(usize::MAX);
        }
        index
    }

    /// The ids of the special tokens whose text occurs in `text` at any byte position, overlaps
    /// included; sorted, so callers can binary-search them.
    pub(super) fn scan(&self, text: &str) -> Vec<TokenId> {
        let bytes = text.as_bytes();
        let mut hits: Vec<TokenId> = Vec::new();
        for start in 0..bytes.len() {
            let root = self.roots[usize::from(bytes[start])];
            if root == usize::MAX {
                continue;
            }
            let mut node = root;
            hits.extend_from_slice(&self.nodes[node].ids);
            let mut offset = start + 1;
            while offset < bytes.len() {
                let Some(&next) = self.nodes[node].children.get(&bytes[offset]) else {
                    break;
                };
                node = next;
                offset += 1;
                hits.extend_from_slice(&self.nodes[node].ids);
            }
        }
        hits.sort_unstable();
        hits
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use crate::gguf_bpe::split;
    use crate::gguf_bpe::{Fragment, GgufBpe, Pre, TokenType};
    use crate::{TokenId, Tokenizer};
    use konyok_loader::source::{MetaValue, Metadata};
    use std::cmp::Reverse;
    use std::collections::{BTreeMap, BinaryHeap, HashMap};

    fn old_merge_word(tokenizer: &GgufBpe, word: &str, key: &mut String, out: &mut Vec<TokenId>) {
        #[derive(Clone, Copy)]
        struct Sym {
            start: usize,
            len: usize,
            previous: Option<usize>,
            next: Option<usize>,
        }
        let mut symbols: Vec<Sym> = Vec::with_capacity(word.len());
        let starts: Vec<usize> = word.char_indices().map(|(i, _)| i).collect();
        for (k, &s) in starts.iter().enumerate() {
            let e = starts.get(k + 1).copied().unwrap_or(word.len());
            symbols.push(Sym {
                start: s,
                len: e - s,
                previous: k.checked_sub(1),
                next: (k + 1 < starts.len()).then_some(k + 1),
            });
        }
        let text = |s: &Sym| &word[s.start..s.start + s.len];
        let mut queue: BinaryHeap<Reverse<(u32, usize, usize, usize)>> = BinaryHeap::new();
        let push =
            |l: usize, r: usize, symbols: &[Sym], q: &mut BinaryHeap<_>, key: &mut String| {
                let (left, right) = (&symbols[l], &symbols[r]);
                if let Some(rank) = tokenizer.rank(text(left), text(right), key) {
                    q.push(Reverse((rank, l, r, left.len + right.len)));
                }
            };
        for i in 1..symbols.len() {
            push(i - 1, i, &symbols, &mut queue, key);
        }
        while let Some(Reverse((_, l, r, size))) = queue.pop() {
            let (left, right) = (symbols[l], symbols[r]);
            if left.len == 0
                || right.len == 0
                || left.next != Some(r)
                || left.len + right.len != size
            {
                continue;
            }
            symbols[l].len += right.len;
            symbols[r].len = 0;
            symbols[l].next = right.next;
            if let Some(n) = right.next {
                symbols[n].previous = Some(l);
            }
            if let Some(p) = symbols[l].previous {
                push(p, l, &symbols, &mut queue, key);
            }
            if let Some(n) = symbols[l].next {
                push(l, n, &symbols, &mut queue, key);
            }
        }
        for s in symbols.iter().filter(|s| s.len > 0) {
            let piece = text(s);
            match tokenizer.token_to_id.get(piece) {
                Some(&id) => out.push(id),
                None => {
                    for &b in piece.as_bytes() {
                        let one = [b];
                        if let Some(&id) = std::str::from_utf8(&one)
                            .ok()
                            .and_then(|t| tokenizer.token_to_id.get(t))
                        {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    fn old_fragment(tokenizer: &GgufBpe, text: &str, out: &mut Vec<TokenId>) {
        let chars: Vec<char> = text.chars().collect();
        let code_points: Vec<u32> = chars.iter().map(|&c| u32::from(c)).collect();
        let lens = split::split_qwen2(&code_points);
        let mut at = 0usize;
        let mut key = String::new();
        for len in lens {
            let word_chars = &chars[at..at + len];
            at += len;
            let mut word = String::with_capacity(len * 2);
            let mut buf = [0u8; 4];
            for c in word_chars {
                for &b in c.encode_utf8(&mut buf).as_bytes() {
                    word.push(tokenizer.byte_to_char[usize::from(b)]);
                }
            }
            old_merge_word(tokenizer, &word, &mut key, out);
        }
    }

    fn old_encode(tokenizer: &GgufBpe, text: &str) -> Vec<TokenId> {
        let mut out = Vec::new();
        for f in old_partition(tokenizer, text, true) {
            match f {
                Fragment::Text(t) => old_fragment(tokenizer, t, &mut out),
                Fragment::Token(id) => out.push(id),
            }
        }
        out
    }

    fn strings(items: &[&str]) -> MetaValue {
        MetaValue::Array(
            items
                .iter()
                .map(|item| MetaValue::Str((*item).into()))
                .collect(),
        )
    }

    fn build(model: &str, kind: &str, tokens: &[&str], types: &[i64], merges: &[&str]) -> GgufBpe {
        let meta = Metadata(BTreeMap::from([
            (
                "tokenizer.ggml.model".to_string(),
                MetaValue::Str(model.into()),
            ),
            (
                "tokenizer.ggml.pre".to_string(),
                MetaValue::Str(kind.into()),
            ),
            ("tokenizer.ggml.tokens".to_string(), strings(tokens)),
            (
                "tokenizer.ggml.token_type".to_string(),
                MetaValue::Array(types.iter().map(|&value| MetaValue::Int(value)).collect()),
            ),
            ("tokenizer.ggml.merges".to_string(), strings(merges)),
        ]));
        GgufBpe::from_metadata(&meta).unwrap()
    }

    /// The old partition: one search per special token over the whole text, longest token first,
    /// ties to the lower id; the loop the byte index skips over.
    fn old_partition<'t>(
        tokenizer: &GgufBpe,
        text: &'t str,
        parse_special: bool,
    ) -> Vec<Fragment<'t>> {
        let mut frags = vec![Fragment::Text(text)];
        if text.is_empty() {
            return Vec::new();
        }
        for &id in &tokenizer.special_cache {
            let token = tokenizer.tokens[id as usize].as_str();
            let hidden = !parse_special
                && matches!(
                    tokenizer.token_type(id),
                    Some(TokenType::Control | TokenType::Unknown)
                );
            if hidden || token.is_empty() {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len());
            for f in frags {
                match f {
                    Fragment::Text(mut s) => {
                        while let Some(at) = s.find(token) {
                            if at > 0 {
                                next.push(Fragment::Text(&s[..at]));
                            }
                            next.push(Fragment::Token(id));
                            s = &s[at + token.len()..];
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

    /// The old merge: string symbols and the `"left right"` rank table, best rank first.
    fn old_merge(tokenizer: &GgufBpe, word: &str) -> Vec<TokenId> {
        let mut pieces: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        let mut out = Vec::new();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for (at, pair) in pieces.windows(2).enumerate() {
                let key = format!("{} {}", pair[0], pair[1]);
                if let Some(&rank) = tokenizer.ranks.get(key.as_str())
                    && best.is_none_or(|(best_rank, _)| rank < best_rank)
                {
                    best = Some((rank, at));
                }
            }
            let Some((_, at)) = best else {
                break;
            };
            pieces[at] = format!("{}{}", pieces[at], pieces[at + 1]);
            pieces.remove(at + 1);
        }
        for piece in &pieces {
            out.push(*tokenizer.token_to_id.get(piece.as_str()).unwrap());
        }
        out
    }

    fn next_random(state: &mut u64) -> u64 {
        let mut value = *state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        *state = value;
        value
    }

    fn below(state: &mut u64, limit: usize) -> usize {
        (next_random(state) % limit as u64) as usize
    }

    fn random_text(state: &mut u64, alphabet: &[char], specials: &[&str]) -> String {
        let mut text = String::new();
        let parts = 1 + below(state, 8);
        for _ in 0..parts {
            if below(state, 2) == 0 {
                text.push_str(specials[below(state, specials.len())]);
            }
            for _ in 0..below(state, 6) {
                text.push(alphabet[below(state, alphabet.len())]);
            }
        }
        text
    }

    #[test]
    fn special_scan_same_ids_random() {
        let tokens = [
            "a", "b", "c", "<", ">", "<|", "|>", "<|a|>", "<|a", "a|>", "<ab>",
        ];
        let types = [1, 1, 1, 3, 3, 3, 3, 3, 4, 4, 2];
        let tokenizer = build("gpt2", "qwen2", &tokens, &types, &[]);
        let specials: Vec<&str> = tokens
            .iter()
            .zip(types.iter().copied())
            .filter(|(_, kind)| *kind != 1)
            .map(|(&token, _)| token)
            .collect();
        let alphabet = ['a', 'b', 'c', '<', '|', '>', 'x', ' '];
        let mut state = 0x2545_F491_4F6C_C119;
        for _ in 0..1000 {
            let text = random_text(&mut state, &alphabet, &specials);
            for parse_special in [true, false] {
                assert_eq!(
                    tokenizer.partition(&text, parse_special),
                    old_partition(&tokenizer, &text, parse_special)
                );
            }
            let mut old_ids = Vec::new();
            for f in old_partition(&tokenizer, &text, true) {
                match f {
                    Fragment::Text(t) => tokenizer.bpe_fragment(t, &mut old_ids),
                    Fragment::Token(id) => old_ids.push(id),
                }
            }
            assert_eq!(tokenizer.encode(&text, false).unwrap(), old_ids);
        }
    }

    #[test]
    fn special_scan_overlapping_tokens() {
        let tokens = [
            "<|", "|>", "<|a", "a|>", "<|a|>", "<|a|", "a|>>", "x", "y", "<|x|>",
        ];
        let types = [3, 3, 4, 4, 3, 4, 3, 1, 1, 3];
        let tokenizer = build("gpt2", "qwen2", &tokens, &types, &[]);
        let texts = [
            "<|a|>",
            "<|a",
            "a|>",
            "<|a|><|a|>",
            "x<|a|>y",
            "<|a<|a|>",
            "<|<|a|>",
            "a|><|a|>",
            "<|x|>",
            "x<|x|>y<|",
            "|>a",
            "<|a|>>",
            "a<|",
            ">>",
            "<|a|",
        ];
        for text in texts {
            for parse_special in [true, false] {
                assert_eq!(
                    tokenizer.partition(text, parse_special),
                    old_partition(&tokenizer, text, parse_special)
                );
            }
        }
    }

    #[test]
    fn special_scan_merge_same_rank() {
        let tokens = ["a", "b", "c", "d", "ab", "bc", "cd", "abc", "bcd", "z"];
        let types = vec![1; tokens.len()];
        let merges = ["a b", "ab c", "b c", "q r", "a b"];
        let tokenizer = build("gpt2", "qwen2", &tokens, &types, &merges);
        let mut expected: HashMap<u64, (u32, Option<TokenId>)> = HashMap::new();
        for merge in merges {
            let pos = merge.find(' ').unwrap();
            let (left, right) = (&merge[..pos], &merge[pos + 1..]);
            let string_rank = *tokenizer
                .ranks
                .get(format!("{left} {right}").as_str())
                .unwrap();
            let joined = format!("{left}{right}");
            let merged_id = tokenizer.token_to_id.get(joined.as_str()).copied();
            if let (Some(&left_id), Some(&right_id)) = (
                tokenizer.token_to_id.get(left),
                tokenizer.token_to_id.get(right),
            ) {
                let pair = (u64::from(left_id) << 32) | u64::from(right_id);
                expected.entry(pair).or_insert((string_rank, merged_id));
            }
        }
        assert_eq!(tokenizer.merge_ranks.len(), expected.len());
        for (&pair, &(rank, merged_id)) in &expected {
            let entry = *tokenizer.merge_ranks.get(&pair).unwrap();
            assert_eq!((entry.rank, entry.merged), (rank, merged_id));
        }
    }

    #[test]
    fn special_scan_piece_without_id() {
        let tokens = ["a", "b", "c", "abc"];
        let types = vec![1; tokens.len()];
        let tokenizer = build("gpt2", "qwen2", &tokens, &types, &["b c", "a bc"]);
        let mut key = String::new();
        let mut out = Vec::new();
        tokenizer.bpe_word("abc", &mut key, &mut out);
        assert_eq!(out, old_merge(&tokenizer, "abc"));
        assert_eq!(out, vec![3]);

        let raw_tokens = ["ab", "abc", "x", "abx"];
        let raw_types = vec![1; raw_tokens.len()];
        let mut raw = build("gpt2", "qwen2", &raw_tokens, &raw_types, &["a b", "ab x"]);
        raw.pre = Pre::Gemma4;
        let mut out = Vec::new();
        raw.bpe_word("abx", &mut key, &mut out);
        assert_eq!(out, old_merge(&raw, "abx"));
        assert_eq!(out, vec![3]);
    }

    #[test]
    fn special_scan_bench_long_text() {
        let mut tokens: Vec<String> = "abcdefghijklmnopqrstuvwxyz0123456789_-."
            .chars()
            .map(|c| c.to_string())
            .collect();
        let mut types: Vec<i64> = vec![1; tokens.len()];
        let mut state = 0x1234_5678_9ABC_DEF1;
        let mut seen: HashMap<String, ()> = HashMap::new();
        for token in &tokens {
            seen.insert(token.clone(), ());
        }
        let mut pool: Vec<usize> = (0..tokens.len()).collect();
        let mut merges: Vec<String> = Vec::new();
        for _ in 0..50_000 {
            let left_id = pool[below(&mut state, pool.len())];
            let right_id = pool[below(&mut state, pool.len())];
            let (left, right) = (tokens[left_id].clone(), tokens[right_id].clone());
            merges.push(format!("{left} {right}"));
            let joined = format!("{left}{right}");
            if joined.len() <= 12 && seen.insert(joined.clone(), ()).is_none() {
                tokens.push(joined);
                types.push(1);
                pool.push(tokens.len() - 1);
            }
        }
        let mut special_texts: Vec<String> =
            (0..24).map(|index| format!("<|sp_{index}|>")).collect();
        special_texts.push("<|sp".into());
        for text in &special_texts {
            tokens.push(text.clone());
            types.push(3);
        }
        let big: Vec<usize> = (0..tokens.len())
            .filter(|&i| tokens[i].len() >= 4 && types[i] == 1)
            .collect();
        let mut long = String::with_capacity(131_072);
        while long.len() < 131_072 {
            if below(&mut state, 64) == 0 {
                long.push_str(&special_texts[below(&mut state, 3)]);
            } else {
                long.push_str(&tokens[big[below(&mut state, big.len())]]);
                long.push(' ');
            }
        }
        let token_texts: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let merge_texts: Vec<&str> = merges.iter().map(String::as_str).collect();
        let tokenizer = build("gpt2", "qwen2", &token_texts, &types, &merge_texts);
        assert_eq!(
            tokenizer.encode(&long, false).unwrap(),
            old_encode(&tokenizer, &long)
        );
        let rounds = 5;
        let mut frag_out = Vec::new();
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            tokenizer.bpe_fragment(&long, &mut frag_out);
        }
        std::hint::black_box(frag_out.len());
        frag_out.clear();
        let new_frag = start.elapsed() / rounds;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            old_fragment(&tokenizer, &long, &mut frag_out);
        }
        std::hint::black_box(frag_out.len());
        frag_out.clear();
        let old_frag = start.elapsed() / rounds;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(tokenizer.partition(&long, true));
        }
        let new_part = start.elapsed() / rounds;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(old_partition(&tokenizer, &long, true));
        }
        let old_part = start.elapsed() / rounds;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(tokenizer.encode(&long, false).unwrap());
        }
        let new_time = start.elapsed() / rounds;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(old_encode(&tokenizer, &long));
        }
        let old_time = start.elapsed() / rounds;
        println!(
            "long text {} bytes, vocab {}: frag old {old_frag:?} new {new_frag:?}; part old {old_part:?} new {new_part:?}; total old {old_time:?} new {new_time:?}",
            long.len(),
            token_texts.len()
        );
    }
}
