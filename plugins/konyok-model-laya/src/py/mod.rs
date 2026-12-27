// SPDX-License-Identifier: Apache-2.0

//! The Python semantics the reference (`laya[serve]==0.3.10`, CPython 3.12) relies on, reproduced so
//! routing, prompts and error texts come out byte for byte the same.
//!
//! * Unicode predicates (`str.isalpha`, `isupper`, `isspace`, `isprintable`, `unicodedata.combining`,
//!   the regex classes `[^\W\d_]` and `[\w-]`) and `str.lower` come from tables generated **by Python
//!   itself** inside the reference image (`tools/gen_pyunicode.py` → [`unicode_data`], Unicode 15.0.0).
//!   Rust's own `char` predicates follow other definitions and a newer Unicode version, so they are
//!   never used where the reference calls Python's.
//! * [`json_dumps`] is `json.dumps(v, ensure_ascii=False)` (separators `", "` / `": "`, `repr` floats);
//!   [`repr`] / [`str_of`] are `repr()` / `str()` of a JSON-decoded value; [`float_repr`] is
//!   `repr(float)`; [`round_ndigits`] is `round(x, n)`; [`fmt_0f`] is `"%.0f" % x`.
//!
//! Values are `serde_json::Value`s parsed with `preserve_order`, so dict order is insertion order as
//! in Python. JSON integers are Python `int`s and numbers with a fraction or exponent are `float`s,
//! as `json.loads` decides.

#[rustfmt::skip]
pub mod unicode_data;

use serde_json::Value;
use std::fmt::Write as _;

const ALPHA: u8 = 1;
const UPPER: u8 = 1 << 1;
const SPACE: u8 = 1 << 2;
const PRINTABLE: u8 = 1 << 3;
const COMBINING: u8 = 1 << 4;
const WORDLETTER: u8 = 1 << 5;
const WORDHY: u8 = 1 << 6;

/// The flags of the last run that starts at or before `c` (the first run starts at 0).
fn flags(c: char) -> u8 {
    let cp = c as u32;
    let runs = &unicode_data::RUNS;
    let i = runs.partition_point(|&(start, _)| start <= cp);
    runs.get(i.wrapping_sub(1)).map_or(0, |&(_, f)| f)
}

/// `ch.isalpha()`.
pub fn is_alpha(c: char) -> bool {
    flags(c) & ALPHA != 0
}

/// `ch.isupper()` (one character).
pub fn is_upper(c: char) -> bool {
    flags(c) & UPPER != 0
}

/// `ch.isspace()`.
pub fn is_space(c: char) -> bool {
    flags(c) & SPACE != 0
}

/// `ch.isprintable()`.
pub fn is_printable(c: char) -> bool {
    flags(c) & PRINTABLE != 0
}

/// `unicodedata.combining(ch) != 0`.
pub fn is_combining(c: char) -> bool {
    flags(c) & COMBINING != 0
}

/// Python `re` class `[^\W\d_]` (a word character that is neither a decimal digit nor `_`).
pub fn is_word_letter(c: char) -> bool {
    flags(c) & WORDLETTER != 0
}

/// Python `re` class `[\w-]`.
pub fn is_word_or_hyphen(c: char) -> bool {
    flags(c) & WORDHY != 0
}

/// `str.lower()` of one character, appended to `out`.
pub fn push_lower(c: char, out: &mut String) {
    let cp = c as u32;
    match unicode_data::LOWER.binary_search_by_key(&cp, |&(k, _)| k) {
        Ok(i) => out.push_str(unicode_data::LOWER[i].1),
        Err(_) => out.push(c),
    }
}

/// `s.lower()`. CPython's final-sigma rule only changes which sigma is produced (`σ`/`ς`), which no
/// caller here distinguishes (word lists and diacritic sets hold neither); lengths are equal.
pub fn lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        push_lower(c, &mut out);
    }
    out
}

/// `s.strip()` (Python whitespace).
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `repr(float)`: the shortest round-trip digits (those of Rust's `{:e}`); exponent form when the decimal point position
/// is `<= -4` or `> 16`, with a sign and at least two exponent digits; `inf`, `nan`.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let e = format!("{x:e}");
    let (mant, exp) = e.split_once('e').unwrap_or((e.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let (neg, mant) = match mant.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mant),
    };
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let point = exp + 1;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if point <= -4 || point > 16 {
        let (first, rest) = digits.split_at(1);
        out.push_str(first);
        if !rest.is_empty() {
            out.push('.');
            out.push_str(rest);
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    } else if point <= 0 {
        out.push_str("0.");
        for _ in 0..(-point) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        let d = point as usize;
        if digits.len() <= d {
            out.push_str(&digits);
            for _ in digits.len()..d {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..d]);
            out.push('.');
            out.push_str(&digits[d..]);
        }
    }
    out
}

/// `round(x, ndigits)` (correctly rounded, ties to even on the exact binary value, as CPython).
pub fn round_ndigits(x: f64, ndigits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let s = format!("{x:.ndigits$}");
    s.parse().unwrap_or(x)
}

/// `"%.0f" % x`.
pub fn fmt_0f(x: f64) -> String {
    format!("{x:.0}")
}

/// `type(v).__name__` of a JSON-decoded value.
pub fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn number_str(n: &serde_json::Number) -> String {
    if n.is_f64() {
        float_repr(n.as_f64().unwrap_or(f64::NAN))
    } else {
        n.to_string()
    }
}

/// `repr(s)` of a Python `str`.
pub fn repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x7f && (c as u32) >= 0x20 => out.push(c),
            c if (c as u32) < 0x100 && !is_printable(c) => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c if is_printable(c) => out.push(c),
            c if (c as u32) <= 0xffff => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => {
                let _ = write!(out, "\\U{:08x}", c as u32);
            }
        }
    }
    out.push(quote);
    out
}

/// `repr(v)` of a JSON-decoded value.
pub fn repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => number_str(n),
        Value::String(s) => repr_str(s),
        Value::Array(a) => {
            let items: Vec<String> = a.iter().map(repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(m) => {
            let items: Vec<String> = m
                .iter()
                .map(|(k, v)| format!("{}: {}", repr_str(k), repr(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// `str(v)` of a JSON-decoded value.
pub fn str_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => repr(other),
    }
}

fn dumps_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn dumps_into(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            if n.is_f64() {
                let x = n.as_f64().unwrap_or(f64::NAN);
                if x.is_nan() {
                    out.push_str("NaN");
                } else if x.is_infinite() {
                    out.push_str(if x > 0.0 { "Infinity" } else { "-Infinity" });
                } else {
                    out.push_str(&float_repr(x));
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => dumps_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dumps_into(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dumps_str(k, out);
                out.push_str(": ");
                dumps_into(x, out);
            }
            out.push('}');
        }
    }
}

/// `json.dumps(v, ensure_ascii=False)` (default separators `", "` and `": "`, which is also what
/// `render_criterion`'s explicit `separators=(", ", ": ")` gives).
pub fn json_dumps(v: &Value) -> String {
    let mut out = String::new();
    dumps_into(v, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn float_repr_matches_cpython() {
        for (x, want) in [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (123.456, "123.456"),
            (-2.5e-7, "-2.5e-07"),
            (1.5e300, "1.5e+300"),
            (-0.0, "-0.0"),
            (12345678901234567.0, "1.2345678901234568e+16"),
        ] {
            assert_eq!(float_repr(x), want, "{x}");
        }
    }

    #[test]
    fn round_and_percent_match_cpython() {
        assert_eq!(round_ndigits(0.125, 2), 0.12);
        assert_eq!(round_ndigits(2.675, 2), 2.67);
        assert_eq!(round_ndigits(0.00015, 4), 0.0001);
        assert_eq!(fmt_0f(2.5), "2");
        assert_eq!(fmt_0f(0.5), "0");
        assert_eq!(fmt_0f(1.5), "2");
        assert_eq!(fmt_0f(45.45), "45");
    }

    /// Combining marks are not alphabetic in Python (they are in Rust's `is_alphabetic`).
    #[test]
    fn unicode_predicates_are_pythons() {
        assert!(is_alpha('a') && is_alpha('ж') && is_alpha('ǅ') && !is_alpha('1'));
        assert!(!is_alpha('\u{301}') && is_combining('\u{301}'));
        assert!(is_upper('Ж') && !is_upper('ж'));
        assert!(is_space('\u{3000}') && is_space('\u{1c}') && !is_space('\u{200b}'));
        assert!(is_word_letter('é') && !is_word_letter('_') && !is_word_letter('5'));
        assert!(is_word_letter('²'), "superscript two: \\w but not \\d");
        assert!(is_word_or_hyphen('-') && is_word_or_hyphen('_') && !is_word_or_hyphen('.'));
        assert_eq!(lower("İSTANBUL Ǆ"), "i\u{307}stanbul ǆ");
        assert_eq!(strip("\u{a0} x \n"), "x");
    }

    #[test]
    fn repr_str_and_dumps_match_cpython() {
        assert_eq!(repr_str("q"), "'q'");
        assert_eq!(repr_str("it's"), "\"it's\"");
        assert_eq!(repr_str("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(repr_str("x\ny\u{7}"), "'x\\ny\\x07'");
        assert_eq!(repr_str("Привет\u{200b}"), "'Привет\\u200b'");
        assert_eq!(repr(&json!(null)), "None");
        assert_eq!(repr(&json!({"a": [1, 2.0, true]})), "{'a': [1, 2.0, True]}");
        assert_eq!(
            json_dumps(&json!({"k": "Ж\"\n\u{1}", "n": [1, 1.5, null, false]})),
            "{\"k\": \"Ж\\\"\\n\\u0001\", \"n\": [1, 1.5, null, false]}"
        );
        assert_eq!(type_name(&json!(1.0)), "float");
        assert_eq!(type_name(&json!(1)), "int");
    }
}
