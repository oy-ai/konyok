// SPDX-License-Identifier: Apache-2.0

//! M1-04 (H). The expression lexer.

use crate::limits::Limits;
use crate::schema::Tok;
use konyok_core::{Error, Result};

/// M1-04. Split `src` into tokens.
///
/// * `src.len() > lim.max_expr_bytes` → error (before lexing). Empty or all-whitespace → error.
/// * Whitespace (space, tab) separates tokens and is dropped; any other control char is an error.
/// * `Int`: `[0-9]+` (no sign: `-` is a token) that fits i64, else error.
/// * `Float`: `[0-9]+\.[0-9]+([eE][-+]?[0-9]+)?` or `[0-9]+[eE][-+]?[0-9]+`, finite, else error.
///   (`1.` and `.5` are errors.)
/// * `true`, `false` → `Bool`; other `[A-Za-z_][A-Za-z0-9_]*` → `Ident`.
/// * `'...'` → `Str` (content as is, no escapes; an unterminated quote is an error).
/// * `Punct`, longest match first: `|| && == != <= >= < > + - * / % ! ( ) [ ] , .`; a lone `|`, `&`,
///   `=` or any other character is an error naming it.
/// * Errors are `Error::Format` and quote `src`.
pub fn lex(src: &str, lim: &Limits) -> Result<Vec<Tok>> {
    if src.len() > lim.max_expr_bytes {
        return Err(format_err(
            src,
            &format!(
                "expression is {} bytes, over the {}-byte limit",
                src.len(),
                lim.max_expr_bytes
            ),
        ));
    }
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        match c {
            b' ' | b'\t' => i += 1,
            b'0'..=b'9' => {
                let (tok, next) = number(src, i)?;
                out.push(tok);
                i = next;
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                let end = scan(b, i, is_word);
                let word = &src[i..end];
                out.push(match word {
                    "true" => Tok::Bool(true),
                    "false" => Tok::Bool(false),
                    _ => Tok::Ident(word.to_string()),
                });
                i = end;
            }
            b'\'' => {
                let rest = &src[i + 1..];
                let Some(k) = rest.find('\'') else {
                    return Err(format_err(src, "unterminated string literal"));
                };
                out.push(Tok::Str(rest[..k].to_string()));
                i += k + 2;
            }
            b'.' if b.get(i + 1).is_some_and(u8::is_ascii_digit) => {
                return Err(format_err(
                    src,
                    "malformed number (a float needs digits before the point)",
                ));
            }
            _ => {
                let rest = &src[i..];
                match PUNCT.iter().find(|p| rest.starts_with(**p)) {
                    Some(p) => {
                        out.push(Tok::Punct(p));
                        i += p.len();
                    }
                    None => {
                        let ch = rest.chars().next().unwrap_or('\0');
                        return Err(format_err(src, &format!("unexpected character {ch:?}")));
                    }
                }
            }
        }
    }
    if out.is_empty() {
        return Err(format_err(src, "empty expression"));
    }
    Ok(out)
}

/// Punctuation, two-character operators first so the first `starts_with` hit is the longest.
const PUNCT: &[&str] = &[
    "||", "&&", "==", "!=", "<=", ">=", "<", ">", "+", "-", "*", "/", "%", "!", "(", ")", "[", "]",
    ",", ".",
];

/// Lexes a number starting at `start` (a digit). Returns the token and the index after it.
fn number(src: &str, start: usize) -> Result<(Tok, usize)> {
    let b = src.as_bytes();
    let mut i = scan(b, start, u8::is_ascii_digit);
    let mut float = false;
    if b.get(i) == Some(&b'.') {
        let j = scan(b, i + 1, u8::is_ascii_digit);
        if j == i + 1 {
            return Err(format_err(
                src,
                "malformed number (a float needs digits after the point)",
            ));
        }
        i = j;
        float = true;
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        let mut j = i + 1;
        if matches!(b.get(j), Some(b'+' | b'-')) {
            j += 1;
        }
        let k = scan(b, j, u8::is_ascii_digit);
        if k == j {
            return Err(format_err(
                src,
                "malformed number (an exponent needs digits)",
            ));
        }
        i = k;
        float = true;
    }
    if b.get(i).is_some_and(is_word) {
        return Err(format_err(
            src,
            "malformed number (letters or underscore after digits)",
        ));
    }
    let text = &src[start..i];
    let tok = if float {
        let v: f64 = text
            .parse()
            .map_err(|_| format_err(src, "malformed float"))?;
        if !v.is_finite() {
            return Err(format_err(src, "float out of range"));
        }
        Tok::Float(v)
    } else {
        let v: i64 = text
            .parse()
            .map_err(|_| format_err(src, "integer does not fit i64"))?;
        Tok::Int(v)
    };
    Ok((tok, i))
}

/// Index of the first byte at or after `i` that fails `keep` (or the end).
fn scan(b: &[u8], mut i: usize, keep: impl Fn(&u8) -> bool) -> usize {
    while i < b.len() && keep(&b[i]) {
        i += 1;
    }
    i
}

fn is_word(c: &u8) -> bool {
    c.is_ascii_alphanumeric() || *c == b'_'
}

fn format_err(src: &str, what: &str) -> Error {
    Error::Format(format!("{what} in {src:?}"))
}
