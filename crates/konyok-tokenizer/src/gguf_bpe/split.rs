// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! Pre-tokenizers ported from llama.cpp-hh `src/unicode.cpp`, codepoint for codepoint.
//!
//! llama.cpp does not run the tokenizer.json regexes through a regex engine for these models: it
//! uses hand-written splitters (`unicode_regex_split_custom_*`) over its own Unicode tables
//! ([`super::unicode_data`]). Their behaviour differs from a true regex engine in corner cases, and
//! the oracle is llama.cpp, so we port the splitter rather than the regex.

use super::unicode_data::{LOWERCASE, RANGES_FLAGS, WHITESPACE};

/// `unicode_cpt_flags` bits.
pub(crate) mod flag {
    pub const NUMBER: u16 = 0x0002;
    pub const LETTER: u16 = 0x0004;
    pub const ACCENT_MARK: u16 = 0x0010;
    pub const PUNCTUATION: u16 = 0x0020;
    pub const SYMBOL: u16 = 0x0040;
    pub const WHITESPACE: u16 = 0x0100;
}

/// `unicode_cpt_flags_from_cpt`: category flags plus the whitespace bit; 0 outside the table.
pub(crate) fn cpt_flags(cpt: u32) -> u16 {
    if cpt >= 0x110000 {
        return 0;
    }
    let i = RANGES_FLAGS.partition_point(|&(start, _)| start <= cpt);
    let mut f = i
        .checked_sub(1)
        .and_then(|j| RANGES_FLAGS.get(j))
        .map_or(0, |&(_, f)| f);
    if WHITESPACE.binary_search(&cpt).is_ok() {
        f |= flag::WHITESPACE;
    }
    f
}

/// `unicode_tolower`.
pub(crate) fn tolower(cpt: u32) -> u32 {
    match LOWERCASE.binary_search_by_key(&cpt, |&(c, _)| c) {
        Ok(i) => LOWERCASE.get(i).map_or(cpt, |&(_, l)| l),
        Err(_) => cpt,
    }
}

const OUT_OF_RANGE: u32 = 0xFFFF_FFFF;

/// `unicode_regex_split_custom_qwen35` over one fragment: returns the lengths (in codepoints) of
/// the words, covering `cpts` exactly.
///
/// Regex it implements: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
/// ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
pub(crate) fn split_qwen35(cpts: &[u32]) -> Vec<usize> {
    split_words(cpts, flag::LETTER | flag::ACCENT_MARK, 1)
}

/// `unicode_regex_split_custom_qwen2` (llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2`, `pre = qwen2`): the
/// qwen35 splitter without the combining marks (`\p{L}+` letter runs, `[^\s\p{L}\p{N}]+`).
///
/// Regex it implements: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
/// ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
pub(crate) fn split_qwen2(cpts: &[u32]) -> Vec<usize> {
    split_words(cpts, flag::LETTER, 1)
}

/// `unicode_regex_split_custom_llama3` over one fragment (llama.cpp `LLAMA_VOCAB_PRE_TYPE_LLAMA3`:
/// `llama3`, `llama-bpe`, `pixtral`, ... — ported from the Dory fork `brianchmielNV/llama.cpp@98a74c97`,
/// identical to upstream): word lengths in codepoints, covering `cpts` exactly.
///
/// Regex it implements: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
/// ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
pub(crate) fn split_llama3(cpts: &[u32]) -> Vec<usize> {
    split_words(cpts, flag::LETTER, 3)
}

/// The shared splitter: at each position the first alternative that matches takes the word, in the
/// order of the regexes above; a codepoint that none matches is a word of its own. `letters`: the
/// flags a letter run takes; `max_digits`: the longest number word.
fn split_words(codes: &[u32], letters: u16, max_digits: usize) -> Vec<usize> {
    let text = FlaggedText {
        codes,
        flags: codes.iter().map(|&code| cpt_flags(code)).collect(),
        letters,
    };
    let mut lengths = Vec::new();
    let mut pos = 0usize;
    while pos < codes.len() {
        let length = text
            .contraction(pos)
            .or_else(|| text.letter_run(pos))
            .or_else(|| text.number_run(pos, max_digits))
            .or_else(|| text.symbol_run(pos))
            .or_else(|| text.space_run(pos))
            .unwrap_or(1);
        lengths.push(length);
        pos += length;
    }
    lengths
}

fn is_newline(code: u32) -> bool {
    code == u32::from(b'\r') || code == u32::from(b'\n')
}

/// A text fragment with the category flags of its codepoints. Each alternative of the splitter
/// regexes is a method that returns the length of its match at `pos`.
struct FlaggedText<'a> {
    codes: &'a [u32],
    flags: Vec<u16>,
    letters: u16,
}

impl FlaggedText<'_> {
    /// The codepoint at `pos`, [`OUT_OF_RANGE`] past the end.
    fn code(&self, pos: usize) -> u32 {
        self.codes.get(pos).copied().unwrap_or(OUT_OF_RANGE)
    }

    /// The category flags at `pos`, 0 past the end.
    fn flags(&self, pos: usize) -> u16 {
        self.flags.get(pos).copied().unwrap_or(0)
    }

    /// How many codepoints from `pos` on have flags that `accept` takes.
    fn run(&self, pos: usize, accept: impl Fn(u16) -> bool) -> usize {
        let tail = self.flags.get(pos..).unwrap_or_default();
        tail.iter().take_while(|&&flags| accept(flags)).count()
    }

    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
    fn contraction(&self, pos: usize) -> Option<usize> {
        if self.code(pos) != u32::from(b'\'') {
            return None;
        }
        let next = tolower(self.code(pos + 1));
        if b"stmd".iter().any(|&letter| next == u32::from(letter)) {
            return Some(2);
        }
        let after = tolower(self.code(pos + 2));
        [b"re", b"ve", b"ll"]
            .iter()
            .any(|&&[first, second]| next == u32::from(first) && after == u32::from(second))
            .then_some(3)
    }

    /// `[^\r\n\p{L}\p{N}]?\p{L}+`, with `\p{L}` = `letters`
    fn letter_run(&self, pos: usize) -> Option<usize> {
        let flags = self.flags(pos);
        if is_newline(self.code(pos)) || flags & flag::NUMBER != 0 {
            return None;
        }
        ((flags | self.flags(pos + 1)) & self.letters != 0)
            .then(|| 1 + self.run(pos + 1, |flags| flags & self.letters != 0))
    }

    /// `\p{N}{1,max_digits}`
    fn number_run(&self, pos: usize, max_digits: usize) -> Option<usize> {
        let tail = self.flags.get(pos..).unwrap_or_default();
        let digits = tail
            .iter()
            .take(max_digits)
            .take_while(|&&flags| flags & flag::NUMBER != 0)
            .count();
        (digits > 0).then_some(digits)
    }

    /// ` ?[^\s\p{L}\p{N}]+[\r\n]*`, with `\p{L}` = `letters`. As in llama.cpp, a space before a
    /// codepoint without flags (or before the end) matches alone.
    fn symbol_run(&self, pos: usize) -> Option<usize> {
        let blocking = flag::WHITESPACE | self.letters | flag::NUMBER;
        let start = pos + usize::from(self.code(pos) == u32::from(b' '));
        if self.flags(start) & blocking != 0 || self.flags(pos) == 0 {
            return None;
        }
        let end = start + self.run(start, |flags| flags & blocking == 0 && flags != 0);
        let tail = self.codes.get(end..).unwrap_or_default();
        let newlines = tail.iter().take_while(|&&code| is_newline(code)).count();
        Some(end + newlines - pos)
    }

    /// `\s*[\r\n]+|\s+(?!\S)|\s+`
    fn space_run(&self, pos: usize) -> Option<usize> {
        let spaces = self.run(pos, |flags| flags & flag::WHITESPACE != 0);
        let run = self.codes.get(pos..pos + spaces).unwrap_or_default();
        if let Some(last) = run.iter().rposition(|&code| is_newline(code)) {
            return Some(last + 1);
        }
        match spaces {
            0 => None,
            2.. if self.code(pos + spaces) != OUT_OF_RANGE => Some(spaces - 1),
            _ => Some(spaces),
        }
    }
}

/// GPT-2 `bytes_to_unicode`: byte -> char used in byte-level BPE vocabularies.
pub(crate) fn byte_to_char_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u8 {
        let printable = (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
        let cp = if printable {
            u32::from(b)
        } else {
            n += 1;
            255 + n
        };
        table[usize::from(b)] = char::from_u32(cp).unwrap_or('\0');
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words `split` cuts `text` into.
    pub(super) fn words_of(split: fn(&[u32]) -> Vec<usize>, text: &str) -> Vec<String> {
        let codes: Vec<u32> = text.chars().map(u32::from).collect();
        let mut rest = text.chars();
        split(&codes)
            .into_iter()
            .map(|length| rest.by_ref().take(length).collect())
            .collect()
    }

    fn words(text: &str) -> Vec<String> {
        words_of(split_qwen35, text)
    }

    #[test]
    fn splits_like_the_regex_on_common_text() {
        assert_eq!(
            words("Hello world, it's 2024!\n\n  ok"),
            [
                "Hello", " world", ",", " it", "'s", " ", "2", "0", "2", "4", "!\n\n", " ", " ok"
            ]
        );
        assert_eq!(words("Привет, мир"), ["Привет", ",", " мир"]);
        assert_eq!(words("e\u{301}te\u{301}"), ["e\u{301}te\u{301}"]);
        assert_eq!(words("I'LL"), ["I", "'LL"]);
        assert_eq!(words("a  \n b"), ["a", "  \n", " b"]);
        assert_eq!(words(""), Vec::<String>::new());
    }

    fn words_llama3(text: &str) -> Vec<String> {
        words_of(split_llama3, text)
    }

    #[test]
    fn qwen2_splits_digits_singly() {
        let cpts: Vec<u32> = "ab 1234, e\u{301}".chars().map(u32::from).collect();
        assert_eq!(split_qwen2(&cpts), [2, 1, 1, 1, 1, 1, 1, 2, 1]);
    }

    #[test]
    fn llama3_splits_like_its_regex() {
        assert_eq!(
            words_llama3("Hello world, it's 2024!\n\n  ok 1234567"),
            [
                "Hello", " world", ",", " it", "'s", " ", "202", "4", "!\n\n", " ", " ok", " ",
                "123", "456", "7"
            ]
        );
        assert_eq!(words_llama3("Привет, мир"), ["Привет", ",", " мир"]);
        assert_eq!(words_llama3("e\u{301}t"), ["e", "\u{301}t"]);
        assert_eq!(words_llama3("I'LL"), ["I", "'LL"]);
        assert_eq!(words_llama3("a  \n b"), ["a", "  \n", " b"]);
        assert_eq!(words_llama3(""), Vec::<String>::new());
    }

    #[test]
    fn flags_and_lowercase() {
        assert_ne!(cpt_flags(u32::from('a')) & flag::LETTER, 0);
        assert_ne!(cpt_flags(u32::from('7')) & flag::NUMBER, 0);
        assert_ne!(cpt_flags(0x3000) & flag::WHITESPACE, 0);
        assert_ne!(cpt_flags(0x301) & flag::ACCENT_MARK, 0);
        assert_eq!(cpt_flags(0x110000), 0);
        assert_eq!(tolower(u32::from('Ж')), u32::from('ж'));
        assert_eq!(tolower(u32::from('1')), u32::from('1'));
    }

    #[test]
    fn byte_table_is_a_bijection() {
        let t = byte_to_char_table();
        let mut v: Vec<char> = t.to_vec();
        v.sort_unstable();
        v.dedup();
        assert_eq!(v.len(), 256);
        assert_eq!(t[usize::from(b' ')], 'Ġ');
        assert_eq!(t[usize::from(b'\n')], 'Ċ');
        assert_eq!(t[usize::from(b'A')], 'A');
    }

    #[test]
    fn qwen2_letter_runs_stop_at_combining_marks() {
        let cpts: Vec<u32> = "cafe\u{301} ok".chars().map(u32::from).collect();
        assert_eq!(split_qwen35(&cpts), vec![5, 3]);
        assert_eq!(split_qwen2(&cpts), vec![4, 1, 3]);
        let plain: Vec<u32> = "Hello, world 42!".chars().map(u32::from).collect();
        assert_eq!(split_qwen2(&plain), split_qwen35(&plain));
    }
}

/// llama.cpp's generic (`std::regex`) split over its "collapsed" text: codepoints >= 128 become
/// one byte per category (`unicode_regex_split`, `k_ucat_cpt`). Here those bytes are private-use
/// chars so the text stays a `str`; the regexes below name them the same way llama.cpp's
/// collapsed regexes name 0xD0..0xD5.
fn collapse(cpt: u32) -> char {
    const CAT: u16 = 0x00FF;
    if cpt < 128 {
        return char::from_u32(cpt).unwrap_or('\0');
    }
    let f = cpt_flags(cpt);
    if f & flag::WHITESPACE != 0 {
        return '\u{0B}';
    }
    let c = match f & CAT {
        flag::NUMBER => 0xE0D1,
        flag::LETTER => 0xE0D2,
        flag::PUNCTUATION => 0xE0D3,
        flag::ACCENT_MARK => 0xE0D4,
        flag::SYMBOL => 0xE0D5,
        _ => 0xE0D0,
    };
    char::from_u32(c).unwrap_or('\0')
}

/// `unicode_regex_split_stl` for one regex over `text` (one char per codepoint): every existing
/// word is searched on its own; matches and the gaps between them become words.
fn regex_pass(text: &[char], re: &fancy_regex::Regex, offsets: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(offsets.len());
    let mut start = 0usize;
    for &len in offsets {
        let seg: String = text[start..start + len].iter().collect();
        let bytes: Vec<usize> = seg.char_indices().map(|(b, _)| b).collect();
        let ci = |b: usize| bytes.partition_point(|&x| x < b);
        let mut at = 0usize;
        for m in re.find_iter(&seg) {
            let Ok(m) = m else { break };
            let (s, e) = (ci(m.start()), ci(m.end()));
            if e == s {
                continue;
            }
            if s > at {
                out.push(s - at);
            }
            out.push(e - s);
            at = e;
        }
        if at < len {
            out.push(len - at);
        }
        start += len;
    }
    out
}

/// The three regexes of llama.cpp `LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM` (`deepseek-v3`, `joyai-llm`,
/// DeepSeek-V4.1's tokenizer), applied in turn as llama.cpp does (no custom splitter exists for
/// them upstream, so the oracle is its `std::regex` path):
///
/// 1. `\p{N}{1,3}` (collapsed text);
/// 2. `[一-龥぀-ゟ゠-ヿ]+` (raw codepoints, `std::wregex`);
/// 3. ``[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`` (collapsed text).
///
/// In collapsed form, `\p{L}` is the letter byte plus `A-Za-z`, `\p{P}` / `\p{S}` the
/// punctuation / symbol bytes plus llama.cpp's ASCII sets (together: all 32 ASCII punctuation
/// characters), `\p{M}` the accent byte only, `\p{N}` the number byte plus `0-9`.
pub(crate) fn split_deepseek3(cpts: &[u32]) -> Vec<usize> {
    use std::sync::OnceLock;
    static RES: OnceLock<Option<(fancy_regex::Regex, fancy_regex::Regex)>> = OnceLock::new();
    if cpts.is_empty() {
        return Vec::new();
    }
    let res = RES.get_or_init(|| {
        let punct = r##"!"#\$%&'\(\)\*\+,\-\./:;<=>\?@\[\\\]\^_`\{\|\}~"##;
        let r1 = r"[\u{E0D1}0-9]{1,3}".to_string();
        let r3 = format!(
            r"[{punct}][A-Za-z]+|[^\r\n\u{{E0D2}}A-Za-z\u{{E0D3}}\u{{E0D5}}{punct}]?[\u{{E0D2}}A-Za-z\u{{E0D4}}]+| ?[\u{{E0D3}}\u{{E0D5}}{punct}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        );
        Some((fancy_regex::Regex::new(&r1).ok()?, fancy_regex::Regex::new(&r3).ok()?))
    });
    let Some((r1, r3)) = res.as_ref() else {
        return vec![cpts.len()];
    };
    let collapsed: Vec<char> = cpts.iter().map(|&c| collapse(c)).collect();
    let offsets = regex_pass(&collapsed, r1, &[cpts.len()]);
    let cjk = |c: u32| {
        (0x4E00..=0x9FA5).contains(&c)
            || (0x3040..=0x309F).contains(&c)
            || (0x30A0..=0x30FF).contains(&c)
    };
    let mut offsets2 = Vec::with_capacity(offsets.len());
    let mut start = 0usize;
    for &len in &offsets {
        let seg = &cpts[start..start + len];
        let mut i = 0usize;
        let mut gap = 0usize;
        while i < seg.len() {
            if cjk(seg[i]) {
                let mut j = i;
                while j < seg.len() && cjk(seg[j]) {
                    j += 1;
                }
                if i > gap {
                    offsets2.push(i - gap);
                }
                offsets2.push(j - i);
                gap = j;
                i = j;
            } else {
                i += 1;
            }
        }
        if gap < seg.len() {
            offsets2.push(seg.len() - gap);
        }
        start += len;
    }
    regex_pass(&collapsed, r3, &offsets2)
}

#[cfg(test)]
mod deepseek3_tests {
    use super::split_deepseek3;

    fn words(text: &str) -> Vec<String> {
        super::tests::words_of(split_deepseek3, text)
    }

    #[test]
    fn splits_like_the_deepseek_v3_regexes() {
        assert_eq!(words("Hello world!"), ["Hello", " world", "!"]);
        assert_eq!(words("1234567"), ["123", "456", "7"]);
        assert_eq!(words("x.foo  bar\n\n"), ["x", ".foo", " ", " bar", "\n\n"]);
        assert_eq!(words("日本語abc"), ["日本語", "abc"]);
        assert_eq!(words("Привет, мир"), ["Привет", ",", " мир"]);
        assert_eq!(words("a   b"), ["a", "  ", " b"]);
    }
}
