// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! Chat templates: minijinja with llama.cpp-hh's Jinja semantics, so a rendered prompt is byte for
//! byte the prompt llama.cpp-hh's `/apply-template` produces (golden-tested on bonsai's template:
//! plain, system, multi-turn, tools, tool results, `enable_thinking` true/false).
//!
//! What is reproduced from llama.cpp-hh (`common/chat.cpp`, `common/jinja/`):
//! * **message normalisation** (`common_chat_msg::to_json_oaicompat` + workarounds): every message
//!   gets `content` (`""` when absent), `reasoning_content` / `name` / `tool_call_id` only when
//!   non-empty, `tool_calls` as `{type, function: {name, arguments}, id}`; `developer` becomes
//!   `system`; a template that does not render system messages gets the system text merged into the
//!   next message; a template that iterates tool-call arguments as a mapping gets OpenAI's string
//!   `arguments` parsed into JSON (invalid JSON is an error). Template capabilities are probed by
//!   rendering llama.cpp's probe conversations once per [`ChatTemplate`].
//! * **tools** normalised to `{type: "function", function: {name, description (default ""),
//!   parameters (default {})}}`, passed only when non-empty.
//! * **globals**: `messages`, `bos_token`, `eos_token`, `enable_thinking` (always defined: the
//!   `enable_thinking` kwarg if boolean, else `true`), `tools`, `datetime` (`%b %d %Y`),
//!   `date_string` (`%d %b %Y`), every `chat_template_kwargs` entry, `add_generation_prompt` (only
//!   when true); `reasoning_effort` / `preserve_reasoning` kwargs also set the aliases llama.cpp sets
//!   (`reasoning_strength`; `preserve_thinking`, `clear_thinking`, ...).
//! * **filters/functions**: `tojson` (Python-style `", "` / `": "` separators, `ensure_ascii = false`,
//!   no HTML escaping, `indent` / `separators` / `ensure_ascii` kwargs, floats printed like C++
//!   `ostream` `%g`), `safe` / `string` (identity on strings, `tojson` otherwise), `trim` (ASCII
//!   whitespace, as C `isspace`), `raise_exception(msg)`, `strftime_now(fmt)`; string methods
//!   `strip`/`lstrip`/`rstrip`/`startswith`/`endswith`/`split`/`rsplit`/`replace`/`upper`/`lower`/
//!   `title`/`capitalize` and mapping methods `items`/`keys`/`values`/`get` with llama.cpp's
//!   semantics; `trim_blocks` + `lstrip_blocks`; `\r\n` -> `\n` in the source; one trailing newline
//!   of the source dropped.
//! * mappings keep insertion order (tool schemas are printed in the order the client sent them).
//!
//! Time is UTC (`ChatOptions::now` pins it for tests).

use konyok_core::{Error, Result};
use minijinja::value::{Enumerator, Kwargs, Object, ObjectRepr};
use minijinja::{AutoEscape, Environment, ErrorKind, State, Value};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// One chat message (OpenAI shape, the subset templates read).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool name on `tool` messages (OpenAI `name`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    /// A message with text content.
    pub fn new(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: Some(content.into()),
            ..ChatMessage::default()
        }
    }
}

/// Template inputs beyond the messages.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    /// Tool definitions (OpenAI `tools`).
    pub tools: Option<serde_json::Value>,
    /// Extra template kwargs (`enable_thinking`, `reasoning_effort`, ...): OpenAI
    /// `chat_template_kwargs`.
    pub kwargs: serde_json::Map<String, serde_json::Value>,
    /// Text of the BOS / EOS tokens (the `bos_token` / `eos_token` globals; empty when unset).
    #[serde(default)]
    pub bos_token: Option<String>,
    #[serde(default)]
    pub eos_token: Option<String>,
    /// Strip a leading `bos_token` / trailing `eos_token` from the result (llama.cpp does when the
    /// vocab adds them itself).
    #[serde(default)]
    pub add_bos: bool,
    #[serde(default)]
    pub add_eos: bool,
    /// Unix seconds for `strftime_now` / `datetime` (default: the clock).
    #[serde(default)]
    pub now: Option<i64>,
}

/// What a template does with its inputs (llama.cpp `jinja::caps`, probed by rendering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TemplateCaps {
    /// Renders a leading system message.
    pub system_role: bool,
    /// Reads tool-call arguments as a mapping (OpenAI strings are parsed before rendering).
    pub object_arguments: bool,
}

/// A chat template with its probed capabilities.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    source: String,
    caps: TemplateCaps,
}

/// Render `template` for `messages` (probes the template's capabilities on every call; keep a
/// [`ChatTemplate`] to probe once).
pub fn render(template: &str, messages: &[ChatMessage], opts: &ChatOptions) -> Result<String> {
    ChatTemplate::new(template)?.render(messages, opts)
}

/// A JSON object as a minijinja map that keeps insertion order.
#[derive(Debug)]
struct JsonMap(Vec<(String, Value)>);

impl Object for JsonMap {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let k = key.as_str()?;
        self.0.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        let keys: Vec<Value> = self
            .0
            .iter()
            .map(|(k, _)| Value::from(k.as_str()))
            .collect();
        Enumerator::Iter(Box::new(keys.into_iter()))
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.len())
    }
}

fn to_value(v: &serde_json::Value) -> Value {
    use serde_json::Value as J;
    match v {
        J::Null => Value::from(()),
        J::Bool(b) => Value::from(*b),
        J::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::from(i)
            } else if let Some(u) = n.as_u64() {
                Value::from(u)
            } else {
                Value::from(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        J::String(s) => Value::from(s.as_str()),
        J::Array(a) => Value::from(a.iter().map(to_value).collect::<Vec<_>>()),
        J::Object(o) => Value::from_object(JsonMap(
            o.iter().map(|(k, v)| (k.clone(), to_value(v))).collect(),
        )),
    }
}

/// An ordered mapping value from `(key, value)` pairs.
fn map_value(pairs: Vec<(String, Value)>) -> Value {
    Value::from_object(JsonMap(pairs))
}

/// C++ `ostream << double` (default `%g`, precision 6: the mantissa has 6 significant digits).
pub fn format_g(v: f64) -> String {
    if v.is_nan() {
        return if v.is_sign_negative() { "-nan" } else { "nan" }.into();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.into();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let sci = format!("{v:.5e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if (-4..6).contains(&exp) {
        let decimals = usize::try_from(5 - exp).unwrap_or(0);
        strip(&format!("{v:.decimals$}"))
    } else {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mant), exp.unsigned_abs())
    }
}

/// C++ `std::to_string(double)` with trailing zeros trimmed (llama.cpp float `as_string`).
fn format_float_str(v: f64) -> String {
    let s = format!("{v:.6}");
    let t = s.trim_end_matches('0');
    if t.ends_with('.') {
        format!("{t}0")
    } else {
        t.to_string()
    }
}

fn json_escape_into(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonStyle<'a> {
    indent: Option<usize>,
    item_sep: &'a str,
    key_sep: &'a str,
}

/// Deepest nesting `tojson` serialises (serde_json's limit).
const TOJSON_MAX_DEPTH: usize = 128;
/// Largest `tojson` indent (templates use 2 or 4).
const TOJSON_MAX_INDENT: usize = 16;

/// Appends `v` as JSON. Nested values come from the template, which the author of a GGUF file
/// controls, so the depth, the work (a shared subtree `[x, x]` doubled 40 times) and the output size
/// are bounded.
fn to_json_into(
    out: &mut String,
    v: &Value,
    level: usize,
    st: &JsonStyle<'_>,
) -> std::result::Result<(), minijinja::Error> {
    use minijinja::value::ValueKind as K;
    if level > TOJSON_MAX_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson: value nested too deeply",
        ));
    }
    if !minijinja::konyok_limits::consume(1) {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson: template exceeded its resource limits",
        ));
    }
    minijinja::konyok_limits::check_len(out.len())?;
    let pad = |out: &mut String, lvl: usize| {
        if let Some(n) = st.indent {
            out.extend(std::iter::repeat_n(' ', lvl * n));
        }
    };
    let nl = |out: &mut String| {
        if st.indent.is_some() {
            out.push('\n');
        }
    };
    match v.kind() {
        K::Undefined | K::None => out.push_str("null"),
        K::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        K::Number => {
            if v.is_integer() {
                out.push_str(&v.to_string());
            } else {
                let f = f64::try_from(v.clone()).unwrap_or(f64::NAN);
                out.push_str(&format_g(f));
            }
        }
        K::String => json_escape_into(out, v.as_str().unwrap_or_default()),
        K::Map => {
            let keys: Vec<Value> = v.try_iter()?.collect();
            out.push('{');
            if !keys.is_empty() {
                nl(out);
                for (i, k) in keys.iter().enumerate() {
                    pad(out, level + 1);
                    let ks = match k.as_str() {
                        Some(s) => s.to_string(),
                        None => k.to_string(),
                    };
                    json_escape_into(out, &ks);
                    out.push_str(st.key_sep);
                    to_json_into(out, &v.get_item(k)?, level + 1, st)?;
                    if i + 1 < keys.len() {
                        out.push_str(st.item_sep);
                    }
                    nl(out);
                }
                pad(out, level);
            }
            out.push('}');
        }
        K::Seq | K::Iterable => {
            let items: Vec<Value> = v.try_iter()?.collect();
            out.push('[');
            if !items.is_empty() {
                nl(out);
                for (i, it) in items.iter().enumerate() {
                    pad(out, level + 1);
                    to_json_into(out, it, level + 1, st)?;
                    if i + 1 < items.len() {
                        out.push_str(st.item_sep);
                    }
                    nl(out);
                }
                pad(out, level);
            }
            out.push(']');
        }
        other => {
            return Err(minijinja::Error::new(
                ErrorKind::BadSerialization,
                format!("tojson: cannot serialise a {other}"),
            ));
        }
    }
    Ok(())
}

/// `json_ensure_ascii_preserving_format`: non-ASCII characters as `\uXXXX` (surrogate pairs).
fn ascii_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            for u in c.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{u:04x}"));
            }
        }
    }
    out
}

/// `tojson`, with the arguments of llama.cpp's `get_kwarg_or_pos`: a keyword wins over the positional
/// slot; `separators` and `sort_keys` are keywords only.
fn tojson_filter(
    v: &Value,
    ensure_ascii: Option<Value>,
    indent: Option<Value>,
    kwargs: Kwargs,
) -> std::result::Result<Value, minijinja::Error> {
    let arg = |name: &str, pos: Option<Value>| -> std::result::Result<Value, minijinja::Error> {
        if kwargs.has(name) {
            kwargs.get::<Value>(name)
        } else {
            Ok(pos.unwrap_or(Value::UNDEFINED))
        }
    };
    let ascii = arg("ensure_ascii", ensure_ascii)?;
    let indent = arg("indent", indent)?;
    let seps = arg("separators", None)?;
    let sort = arg("sort_keys", None)?;
    if sort.is_true() {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "tojson sort_keys=true not implemented",
        ));
    }
    let indent = if indent.is_integer() {
        indent.as_i64().and_then(|i| usize::try_from(i).ok())
    } else {
        None
    };
    if indent.is_some_and(|n| n > TOJSON_MAX_INDENT) {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson: indent must be at most {TOJSON_MAX_INDENT}"),
        ));
    }
    let seps: Vec<String> = if seps.kind() == minijinja::value::ValueKind::Seq {
        seps.try_iter()?
            .map(|s| s.as_str().unwrap_or_default().to_string())
            .collect()
    } else {
        Vec::new()
    };
    let item_sep = seps
        .first()
        .cloned()
        .unwrap_or_else(|| if indent.is_none() { ", " } else { "," }.into());
    let key_sep = seps.get(1).cloned().unwrap_or_else(|| ": ".into());
    let mut out = String::new();
    to_json_into(
        &mut out,
        v,
        0,
        &JsonStyle {
            indent,
            item_sep: &item_sep,
            key_sep: &key_sep,
        },
    )?;
    minijinja::konyok_limits::check_len(out.len())?;
    if ascii.is_true() {
        out = ascii_escapes(&out);
        minijinja::konyok_limits::check_len(out.len())?;
    }
    Ok(Value::from(out))
}

/// `safe` / `string`: identity on strings (marked safe), `tojson` otherwise (llama.cpp).
fn string_filter(v: &Value, kwargs: Kwargs) -> std::result::Result<Value, minijinja::Error> {
    if let Some(s) = v.as_str() {
        return Ok(Value::from_safe_string(s.to_string()));
    }
    tojson_filter(v, None, None, kwargs)
}

/// C `isspace` for ASCII, the whitespace of llama.cpp's `jinja::string`.
fn is_c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\u{b}' | '\u{c}' | '\r')
}

fn strip(s: &str, left: bool, right: bool, chars: Option<&str>) -> String {
    let pred = |c: char| match chars {
        Some(set) => set.contains(c),
        None => is_c_space(c),
    };
    let mut t = s;
    if left {
        t = t.trim_start_matches(pred);
    }
    if right {
        t = t.trim_end_matches(pred);
    }
    t.to_string()
}

fn trim_filter(v: &Value, chars: Option<String>) -> std::result::Result<Value, minijinja::Error> {
    let s = v
        .as_str()
        .ok_or_else(|| minijinja::Error::new(ErrorKind::InvalidOperation, "trim: not a string"))?;
    Ok(Value::from(strip(s, true, true, chars.as_deref())))
}

fn title_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_alpha = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            if prev_alpha {
                out.extend(c.to_lowercase());
            } else {
                out.extend(c.to_uppercase());
            }
            prev_alpha = true;
        } else {
            out.push(c);
            prev_alpha = false;
        }
    }
    out
}

fn arg_str(
    args: &[Value],
    i: usize,
    method: &str,
) -> std::result::Result<String, minijinja::Error> {
    args.get(i)
        .and_then(|a| a.as_str())
        .map(str::to_string)
        .ok_or_else(|| {
            minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("{method}(): argument {} must be a string", i + 1),
            )
        })
}

fn split_impl(
    s: &str,
    args: &[Value],
    reverse: bool,
) -> std::result::Result<Value, minijinja::Error> {
    let delim = match args.first() {
        Some(d) => d.as_str().unwrap_or(" ").to_string(),
        None => " ".to_string(),
    };
    if delim.is_empty() {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "empty separator",
        ));
    }
    let maxsplit = args.get(1).and_then(Value::as_i64).unwrap_or(-1);
    let parts: Vec<Value> = if maxsplit < 0 {
        if reverse {
            let mut v: Vec<&str> = s.rsplit(delim.as_str()).collect();
            v.reverse();
            v.into_iter().map(Value::from).collect()
        } else {
            s.split(delim.as_str()).map(Value::from).collect()
        }
    } else {
        let n = usize::try_from(maxsplit).unwrap_or(0) + 1;
        if reverse {
            let mut v: Vec<&str> = s.rsplitn(n, delim.as_str()).collect();
            v.reverse();
            v.into_iter().map(Value::from).collect()
        } else {
            s.splitn(n, delim.as_str()).map(Value::from).collect()
        }
    };
    Ok(Value::from(parts))
}

/// Python `str.format` for positional replacement fields (`{}` auto-numbered, `{N}`), with `{{` / `}}`
/// escapes. Named fields, conversions and format specs are refused.
fn py_format(s: &str, args: &[Value]) -> std::result::Result<String, minijinja::Error> {
    let bad =
        |m: &str| minijinja::Error::new(ErrorKind::InvalidOperation, format!("str.format: {m}"));
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    let mut auto = 0usize;
    while let Some(c) = it.next() {
        match c {
            '{' if it.peek() == Some(&'{') => {
                it.next();
                out.push('{');
            }
            '}' if it.peek() == Some(&'}') => {
                it.next();
                out.push('}');
            }
            '{' => {
                let mut field = String::new();
                loop {
                    match it.next() {
                        Some('}') => break,
                        Some(ch) => field.push(ch),
                        None => return Err(bad("unterminated field")),
                    }
                }
                let idx = if field.is_empty() {
                    auto += 1;
                    auto - 1
                } else {
                    field.parse::<usize>().map_err(|_| {
                        bad(&format!(
                            "only positional fields are supported, got {{{field}}}"
                        ))
                    })?
                };
                let v = args
                    .get(idx)
                    .ok_or_else(|| bad(&format!("no argument {idx}")))?;
                match v.as_str() {
                    Some(x) => out.push_str(x),
                    None => out.push_str(&v.to_string()),
                }
                minijinja::konyok_limits::check_len(out.len())?;
            }
            '}' => return Err(bad("single '}'")),
            c => out.push(c),
        }
    }
    Ok(out)
}

fn string_method(
    s: &str,
    method: &str,
    args: &[Value],
) -> std::result::Result<Value, minijinja::Error> {
    let chars = |i: usize| args.get(i).and_then(|a| a.as_str()).map(str::to_string);
    Ok(match method {
        "strip" => Value::from(strip(s, true, true, chars(0).as_deref())),
        "lstrip" => Value::from(strip(s, true, false, chars(0).as_deref())),
        "rstrip" => Value::from(strip(s, false, true, chars(0).as_deref())),
        "startswith" => Value::from(s.starts_with(arg_str(args, 0, method)?.as_str())),
        "endswith" => Value::from(s.ends_with(arg_str(args, 0, method)?.as_str())),
        "upper" => Value::from(s.to_uppercase()),
        "lower" => Value::from(s.to_lowercase()),
        "title" => Value::from(title_case(s)),
        "capitalize" => {
            let mut c = s.chars();
            Value::from(match c.next() {
                Some(f) => f
                    .to_uppercase()
                    .chain(c.flat_map(char::to_lowercase))
                    .collect(),
                None => String::new(),
            })
        }
        "format" => Value::from(py_format(s, args)?),
        "split" => split_impl(s, args, false)?,
        "rsplit" => split_impl(s, args, true)?,
        "replace" => {
            let (old, new) = (arg_str(args, 0, method)?, arg_str(args, 1, method)?);
            if args.get(2).and_then(Value::as_i64).is_some_and(|c| c > 0) {
                return Err(minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    "String replace with count argument not implemented",
                ));
            }
            let hits = if old.is_empty() {
                s.chars().count().saturating_add(1)
            } else {
                s.matches(old.as_str()).count()
            };
            minijinja::konyok_limits::check_len(
                hits.saturating_mul(new.len()).saturating_add(s.len()),
            )?;
            if old.is_empty() {
                let mut out = new.clone();
                for ch in s.chars() {
                    out.push(ch);
                    out.push_str(&new);
                }
                Value::from(out)
            } else {
                Value::from(s.replace(old.as_str(), &new))
            }
        }
        _ => return Err(minijinja::Error::from(ErrorKind::UnknownMethod)),
    })
}

fn map_method(
    v: &Value,
    method: &str,
    args: &[Value],
) -> std::result::Result<Value, minijinja::Error> {
    let keys: Vec<Value> = v.try_iter()?.collect();
    Ok(match method {
        "items" => Value::from(
            keys.into_iter()
                .map(|k| {
                    let val = v.get_item(&k)?;
                    Ok(Value::from(vec![k, val]))
                })
                .collect::<std::result::Result<Vec<_>, minijinja::Error>>()?,
        ),
        "keys" => Value::from(keys),
        "values" => Value::from(
            keys.iter()
                .map(|k| v.get_item(k))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        ),
        "get" => {
            let k = args.first().cloned().unwrap_or(Value::UNDEFINED);
            let got = v.get_item(&k)?;
            if got.is_undefined() {
                args.get(1).cloned().unwrap_or(Value::from(()))
            } else {
                got
            }
        }
        _ => return Err(minijinja::Error::from(ErrorKind::UnknownMethod)),
    })
}

/// The UTC date (year, month, day) of a day counted from 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `strftime` (C locale, UTC) for `%Y %y %m %d %e %H %I %M %S %p %b %B %h %a %A %j %Z %%`.
pub fn strftime_utc(fmt: &str, unix: i64) -> String {
    const MON: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAY: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let days = unix.div_euclid(86_400);
    let secs = unix.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let (hh, mm, ss) = (secs / 3600, (secs / 60) % 60, secs % 60);
    let weekday = (days + 4).rem_euclid(7) as usize;
    let yday = days - {
        let y0 = y - 1;
        let leap = |yy: i64| yy.div_euclid(4) - yy.div_euclid(100) + yy.div_euclid(400);
        (y0 - 1969) * 365 + leap(y0) - leap(1969)
    };
    let mon = MON.get((m as usize).wrapping_sub(1)).copied().unwrap_or("");
    let day = DAY.get(weekday).copied().unwrap_or("");
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => out.push_str(&y.to_string()),
            Some('y') => out.push_str(&format!("{:02}", y.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{m:02}")),
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('e') => out.push_str(&format!("{d:2}")),
            Some('H') => out.push_str(&format!("{hh:02}")),
            Some('I') => out.push_str(&format!("{:02}", if hh % 12 == 0 { 12 } else { hh % 12 })),
            Some('M') => out.push_str(&format!("{mm:02}")),
            Some('S') => out.push_str(&format!("{ss:02}")),
            Some('p') => out.push_str(if hh < 12 { "AM" } else { "PM" }),
            Some('b') | Some('h') => out.push_str(mon.get(..3).unwrap_or("")),
            Some('B') => out.push_str(mon),
            Some('a') => out.push_str(day.get(..3).unwrap_or("")),
            Some('A') => out.push_str(day),
            Some('j') => out.push_str(&format!("{:03}", yday + 1)),
            Some('Z') => out.push_str("UTC"),
            Some('%') => out.push('%'),
            Some(o) => {
                out.push('%');
                out.push(o);
            }
            None => out.push('%'),
        }
    }
    out
}

fn now_unix(opts: &ChatOptions) -> i64 {
    opts.now.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    })
}

/// llama.cpp's source normalisation: `\r\n` and `\r` -> `\n`; and the HF `{% generation %}` /
/// `{% endgeneration %}` markers (assistant-mask tags, Qwen4's template), which llama.cpp's parser
/// skips, become `{% if true %}` / `{% endif %}` with their whitespace-control dashes kept.
fn normalize_source(src: &str) -> String {
    let s = src.replace("\r\n", "\n").replace('\r', "\n");
    if !s.contains("generation") {
        return s;
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let tag = &rest[i..];
        if tag[2..].starts_with('}') {
            out.push_str("{%");
            rest = &tag[2..];
            continue;
        }
        let Some(j) = tag.find("%}") else {
            out.push_str(tag);
            return out;
        };
        let inner = &tag[2..j];
        let (l, r) = (
            inner.starts_with('-') || inner.starts_with('+'),
            inner.ends_with('-') || inner.ends_with('+'),
        );
        let body = inner
            .trim_start_matches(['-', '+'])
            .trim_end_matches(['-', '+'])
            .trim();
        let rep = match body {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match rep {
            Some(b) => {
                out.push_str("{%");
                out.push_str(if l { &inner[..1] } else { "" });
                out.push(' ');
                out.push_str(b);
                out.push(' ');
                out.push_str(if r { &inner[inner.len() - 1..] } else { "" });
                out.push_str("%}");
            }
            None => out.push_str(&tag[..j + 2]),
        }
        rest = &tag[j + 2..];
    }
    out.push_str(rest);
    out
}

/// Instructions one render may execute. Real chat templates use well under 1e5 per message; a long
/// agentic conversation stays far below this. Two nested `range(100000)` loops do not.
pub const TEMPLATE_FUEL: u64 = 20_000_000;
/// Work units one render may spend (`minijinja::konyok_limits`): produced string bytes / 16, one per
/// container slot built, one per container entry formatted. Bounds what a template can allocate over
/// a render to ~1-2 GiB; DeepSeek's template, which rebuilds its message list once per message,
/// spends ~n^2/2 units on n messages.
pub const TEMPLATE_WORK: u64 = 64 << 20;
/// Largest rendered prompt (bytes).
pub const TEMPLATE_MAX_OUTPUT: usize = 64 << 20;
/// Stack of the thread a template is compiled and rendered on: deep but bounded recursion (macro
/// recursion limit, parser nesting, values nested up to 256 deep) must never overflow the caller's stack (a
/// tokio blocking thread has 2 MiB).
const TEMPLATE_STACK: usize = 256 << 20;

/// Run `f` on a fresh thread with a large stack and the template work budget armed. `f` converts its
/// template errors itself: they carry the template's values, which may be nested deeper than the
/// caller's stack can drop.
fn guarded<T: Send>(f: impl FnOnce() -> T + Send) -> Result<T> {
    std::thread::scope(|sc| {
        std::thread::Builder::new()
            .name("konyok-chat-template".into())
            .stack_size(TEMPLATE_STACK)
            .spawn_scoped(sc, || {
                minijinja::konyok_limits::set_budget(Some(TEMPLATE_WORK));
                let r = f();
                minijinja::konyok_limits::set_budget(None);
                r
            })
            .map_err(|e| Error::Internal(format!("chat template thread: {e}")))?
            .join()
            .map_err(|_| Error::Internal("chat template thread panicked".into()))
    })
}

/// `std::io::Write` that fails past [`TEMPLATE_MAX_OUTPUT`].
struct CappedOut(Vec<u8>);

impl std::io::Write for CappedOut {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.0.len().saturating_add(b.len()) > TEMPLATE_MAX_OUTPUT {
            return Err(std::io::Error::other(
                "rendered prompt exceeds the size limit",
            ));
        }
        self.0.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Render `source` with every limit applied; must run inside [`guarded`].
fn render_limited(
    env: &Environment<'_>,
    source: &str,
    ctx: Value,
) -> std::result::Result<String, minijinja::Error> {
    let t = env.template_from_str(source)?;
    let mut out = CappedOut(Vec::new());
    t.render_captured_to(ctx, &mut out)?;
    String::from_utf8(out.0)
        .map_err(|_| minijinja::Error::new(ErrorKind::BadSerialization, "output is not UTF-8"))
}

fn environment(now: i64) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_fuel(Some(TEMPLATE_FUEL));
    env.set_syntax(
        minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .keep_trailing_newline(false)
            .build()
            .map_err(|e| Error::Internal(format!("jinja syntax config: {e}")))?,
    );
    env.set_auto_escape_callback(|_| AutoEscape::None);
    env.add_filter("tojson", tojson_filter);
    env.add_filter("string", string_filter);
    env.add_filter("safe", string_filter);
    env.add_filter("trim", trim_filter);
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<Value, minijinja::Error> {
            Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("Jinja Exception: {msg}"),
            ))
        },
    );
    env.add_function("strftime_now", move |fmt: String| strftime_utc(&fmt, now));
    env.set_unknown_method_callback(
        |_state: &mut State<'_, '_>, value: &Value, method: &str, args: &[Value]| {
            if let Some(s) = value.as_str() {
                return string_method(s, method, args);
            }
            if value.kind() == minijinja::value::ValueKind::Map {
                return map_method(value, method, args);
            }
            Err(minijinja::Error::from(ErrorKind::UnknownMethod))
        },
    );
    env.set_formatter(|out, state, value| {
        if value.kind() == minijinja::value::ValueKind::Number && !value.is_integer() {
            let f = f64::try_from(value.clone()).unwrap_or(f64::NAN);
            return write!(out, "{}", format_float_str(f))
                .map_err(|_| minijinja::Error::from(ErrorKind::WriteFailure));
        }
        minijinja::escape_formatter(out, state, value)
    });
    Ok(env)
}

/// A syntax error is the template's fault; anything else (also an exception the template raises:
/// bad roles, a missing user turn) is caused by the request.
fn jinja_err(e: minijinja::Error) -> Error {
    let mut msg = e.to_string();
    let mut src = std::error::Error::source(&e);
    while let Some(s) = src {
        msg.push_str(&format!(": {s}"));
        src = s.source();
    }
    match e.kind() {
        ErrorKind::SyntaxError | ErrorKind::BadEscape => {
            Error::Format(format!("chat template: {msg}"))
        }
        _ => Error::InvalidInput(format!("chat template: {msg}")),
    }
}

/// The `function` object of an OpenAI `{type: "function", function: {name, ..}}` entry, and its
/// name; `what` names the entry in errors.
fn function_entry<'a>(
    entry: &'a serde_json::Value,
    what: &str,
) -> Result<(&'a serde_json::Value, &'a str)> {
    use serde_json::Value as J;
    let bad = |problem: &str| Error::InvalidInput(format!("{what} {problem}: {entry}"));
    if entry.get("type").and_then(J::as_str) != Some("function") {
        return Err(bad("type must be \"function\""));
    }
    let function = entry
        .get("function")
        .ok_or_else(|| bad("without function"))?;
    let name = function
        .get("name")
        .and_then(J::as_str)
        .ok_or_else(|| bad("without name"))?;
    Ok((function, name))
}

/// `{type: "function", function: {..fields}}`, keys in this order.
fn typed_function<const N: usize>(
    fields: [(&str, serde_json::Value); N],
) -> serde_json::Map<String, serde_json::Value> {
    let function = fields
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect();
    let mut entry = serde_json::Map::new();
    entry.insert("type".into(), "function".into());
    entry.insert("function".into(), serde_json::Value::Object(function));
    entry
}

/// `to_json_oaicompat` of one message.
fn message_json(m: &ChatMessage) -> Result<serde_json::Value> {
    use serde_json::{Map, Value as J};
    let mut o = Map::new();
    o.insert("role".into(), J::String(m.role.clone()));
    o.insert(
        "content".into(),
        J::String(m.content.clone().unwrap_or_default()),
    );
    for (key, text) in [
        ("reasoning_content", &m.reasoning_content),
        ("name", &m.name),
        ("tool_call_id", &m.tool_call_id),
    ] {
        if let Some(text) = text.as_ref().filter(|text| !text.is_empty()) {
            o.insert(key.into(), J::String(text.clone()));
        }
    }
    if let Some(tc) = &m.tool_calls {
        let calls = match tc {
            J::Null => Vec::new(),
            J::Array(a) => a.clone(),
            _ => return Err(Error::InvalidInput("tool_calls must be an array".into())),
        };
        let mut out = Vec::with_capacity(calls.len());
        for c in &calls {
            let (f, name) = function_entry(c, "tool call")?;
            let args = match f.get("arguments") {
                Some(J::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => {
                    return Err(Error::InvalidInput(format!(
                        "tool call without arguments: {c}"
                    )));
                }
            };
            let mut co = typed_function([("name", name.into()), ("arguments", args.into())]);
            if let Some(id) = c.get("id").and_then(J::as_str).filter(|s| !s.is_empty()) {
                co.insert("id".into(), J::String(id.into()));
            }
            out.push(J::Object(co));
        }
        if !out.is_empty() {
            o.insert("tool_calls".into(), J::Array(out));
        }
    }
    Ok(J::Object(o))
}

/// `common_chat_tools_parse_oaicompat` + `common_chat_tools_to_json_oaicompat`.
fn tools_json(tools: &serde_json::Value) -> Result<Option<serde_json::Value>> {
    use serde_json::{Map, Value as J};
    let arr = match tools {
        J::Null => return Ok(None),
        J::Array(a) => a,
        _ => return Err(Error::InvalidInput("tools must be an array".into())),
    };
    if arr.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let (f, name) = function_entry(t, "tool")?;
        let desc = f.get("description").and_then(J::as_str).unwrap_or("");
        let params = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| J::Object(Map::new()));
        out.push(J::Object(typed_function([
            ("name", name.into()),
            ("description", desc.into()),
            ("parameters", params),
        ])));
    }
    Ok(Some(J::Array(out)))
}

const MARK_SYSTEM: &str = "hhprobesystem7f3a";
const MARK_ARG: &str = "hhprobearg7f3a";

impl ChatTemplate {
    /// Compile-check `source` (a broken template is a load error, not a request error) and probe its
    /// capabilities.
    pub fn new(source: &str) -> Result<ChatTemplate> {
        let source = normalize_source(source);
        let env = environment(0)?;
        guarded(|| {
            env.template_from_str(&source)
                .map(|_| ())
                .map_err(|e| Error::Format(format!("chat template: {e}")))
        })??;
        let mut t = ChatTemplate {
            source,
            caps: TemplateCaps {
                system_role: true,
                object_arguments: false,
            },
        };
        t.caps = t.probe();
        Ok(t)
    }

    /// The probed capabilities.
    pub fn caps(&self) -> TemplateCaps {
        self.caps
    }

    /// The (normalized) template source.
    pub fn source(&self) -> &str {
        &self.source
    }

    fn probe(&self) -> TemplateCaps {
        let raw = |messages: serde_json::Value, tools: serde_json::Value| -> Option<String> {
            let ctx = map_value(vec![
                ("messages".into(), to_value(&messages)),
                ("tools".into(), to_value(&tools)),
                ("bos_token".into(), Value::from("")),
                ("eos_token".into(), Value::from("")),
                ("add_generation_prompt".into(), Value::from(true)),
            ]);
            let env = environment(0).ok()?;
            guarded(|| render_limited(&env, &self.source, ctx).ok())
                .ok()
                .flatten()
        };
        let system_role = raw(
            serde_json::json!([
                {"role": "system", "content": MARK_SYSTEM},
                {"role": "user", "content": "User message"},
            ]),
            serde_json::json!([]),
        )
        .is_none_or(|o| o.contains(MARK_SYSTEM));
        let object_arguments = raw(
            serde_json::json!([
                {"role": "user", "content": "User message"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call00001", "type": "function",
                     "function": {"name": "tool1", "arguments": {"arg": MARK_ARG}}}
                ]},
                {"role": "tool", "content": "Tool response", "tool_call_id": "call00001"},
                {"role": "assistant", "content": "The tool response was 'tool response'"},
                {"role": "user", "content": "User message"},
            ]),
            serde_json::json!([{
                "name": "tool", "type": "function",
                "function": {"name": "tool1", "description": "Tool description",
                    "parameters": {"type": "object",
                        "properties": {"arg": {"type": "string", "description": "Arg description"}},
                        "required": ["arg"]}}
            }]),
        )
        .is_some_and(|o| o.contains(MARK_ARG));
        TemplateCaps {
            system_role,
            object_arguments,
        }
    }

    /// The normalised `messages` value the template sees.
    pub fn normalize_messages(&self, messages: &[ChatMessage]) -> Result<serde_json::Value> {
        use serde_json::Value as J;
        let mut msgs: Vec<J> = messages.iter().map(message_json).collect::<Result<_>>()?;
        for m in &mut msgs {
            if m.get("role").and_then(J::as_str) == Some("developer")
                && let Some(o) = m.as_object_mut()
            {
                o.insert("role".into(), J::String("system".into()));
            }
        }
        if !self.caps.system_role
            && msgs.first().and_then(|m| m.get("role")).and_then(J::as_str) == Some("system")
        {
            let first = msgs.remove(0);
            if let Some(next) = msgs.first_mut().and_then(J::as_object_mut) {
                let a = first.get("content").and_then(J::as_str).unwrap_or_default();
                let b = next.get("content").and_then(J::as_str).unwrap_or_default();
                let merged = format!("{a}\n{b}");
                next.insert("content".into(), J::String(merged));
            }
        }
        if self.caps.object_arguments {
            for m in &mut msgs {
                let Some(calls) = m.get_mut("tool_calls").and_then(J::as_array_mut) else {
                    continue;
                };
                for c in calls {
                    let Some(args) = c.get_mut("function").and_then(|f| f.get_mut("arguments"))
                    else {
                        continue;
                    };
                    if let J::String(s) = args {
                        let parsed: J = serde_json::from_str(s).map_err(|e| {
                            Error::InvalidInput(format!(
                                "Failed to parse tool call arguments as JSON: {e}"
                            ))
                        })?;
                        *args = parsed;
                    }
                }
            }
        }
        Ok(J::Array(msgs))
    }

    /// Render the prompt.
    pub fn render(&self, messages: &[ChatMessage], opts: &ChatOptions) -> Result<String> {
        use serde_json::Value as J;
        let now = now_unix(opts);
        let msgs = self.normalize_messages(messages)?;
        let enable_thinking = match opts.kwargs.get("enable_thinking") {
            None => true,
            Some(J::Bool(b)) => *b,
            Some(J::String(_)) => {
                return Err(Error::InvalidInput(
                    "invalid type for \"enable_thinking\" (expected boolean, got string)".into(),
                ));
            }
            Some(_) => true,
        };
        let mut ctx: Vec<(String, Value)> = Vec::new();
        let mut set = |k: &str, v: Value| {
            if let Some(slot) = ctx.iter_mut().find(|(n, _)| n == k) {
                slot.1 = v;
            } else {
                ctx.push((k.to_string(), v));
            }
        };
        if let Some(J::Bool(p)) = opts.kwargs.get("preserve_reasoning") {
            set("preserve_thinking", Value::from(*p));
            set("clear_thinking", Value::from(!*p));
            set("truncate_history_thinking", Value::from(!*p));
            set("drop_thinking", Value::from(!*p));
        }
        if let Some(J::String(e)) = opts.kwargs.get("reasoning_effort")
            && !e.is_empty()
        {
            set("reasoning_effort", Value::from(e.as_str()));
            set("reasoning_strength", Value::from(e.as_str()));
        }
        set("messages", to_value(&msgs));
        set(
            "bos_token",
            Value::from(opts.bos_token.clone().unwrap_or_default()),
        );
        set(
            "eos_token",
            Value::from(opts.eos_token.clone().unwrap_or_default()),
        );
        set("enable_thinking", Value::from(enable_thinking));
        if let Some(t) = opts.tools.as_ref().map(tools_json).transpose()?.flatten() {
            set("tools", to_value(&t));
        }
        set("datetime", Value::from(strftime_utc("%b %d %Y", now)));
        set("date_string", Value::from(strftime_utc("%d %b %Y", now)));
        for (k, v) in &opts.kwargs {
            set(k, to_value(v));
        }
        if opts.add_generation_prompt {
            set("add_generation_prompt", Value::from(true));
        }
        let env = environment(now)?;
        let ctx = map_value(ctx);
        let mut out = guarded(|| render_limited(&env, &self.source, ctx).map_err(jinja_err))??;
        if opts.add_bos
            && let Some(b) = opts.bos_token.as_deref().filter(|b| !b.is_empty())
            && out.starts_with(b)
        {
            out.drain(..b.len());
        }
        if opts.add_eos
            && let Some(e) = opts.eos_token.as_deref().filter(|e| !e.is_empty())
            && out.ends_with(e)
        {
            out.truncate(out.len() - e.len());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn generation_tags_are_transparent() {
        let t = "{%- for m in messages -%}{%- generation -%}\n<{{ m.content }}>{%- endgeneration -%}\n{%- endfor -%}";
        let n = super::normalize_source(t);
        assert!(!n.contains("generation"), "{n}");
        let out = super::render(
            t,
            &[
                super::ChatMessage::new("user", "a"),
                super::ChatMessage::new("user", "b"),
            ],
            &super::ChatOptions::default(),
        )
        .unwrap();
        assert_eq!(out, "<a><b>");
    }

    use super::*;
    use serde_json::json;

    fn r(tpl: &str, ctx: serde_json::Value) -> String {
        let env = environment(1_700_000_000).unwrap();
        env.render_str(&normalize_source(tpl), to_value(&ctx))
            .unwrap()
    }

    #[test]
    fn python_str_format_positional() {
        assert_eq!(
            r(
                "{{ '<｜hy_start{}｜>'.format(t) }}",
                json!({"t": ":opensource"})
            ),
            "<｜hy_start:opensource｜>"
        );
        assert_eq!(
            r("{{ '{1}-{0}-{{x}}'.format('a', 2) }}", json!({})),
            "2-a-{x}"
        );
        let env = environment(1_700_000_000).unwrap();
        assert!(
            env.render_str("{{ '{name}'.format('a') }}", to_value(&json!({})))
                .is_err()
        );
    }

    #[test]
    fn tojson_matches_llama_cpp() {
        let v = json!({"b": 1, "a": [1.5, true, null, "x\"y\n\u{1}é"], "c": {}, "d": []});
        assert_eq!(
            r("{{ v | tojson }}", json!({"v": v})),
            r#"{"b": 1, "a": [1.5, true, null, "x\"y\n\u0001é"], "c": {}, "d": []}"#
        );
        assert_eq!(
            r(
                "{{ v | tojson(indent=2) }}",
                json!({"v": {"a": [1, 2], "b": {}}})
            ),
            "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {}\n}"
        );
        assert_eq!(
            r(
                "{{ v | tojson(separators=[',', ':']) }}",
                json!({"v": {"a": [1, 2]}})
            ),
            r#"{"a":[1,2]}"#
        );
        assert_eq!(
            r("{{ v | tojson(ensure_ascii=true) }}", json!({"v": "é🙂"})),
            "\"\\u00e9\\ud83d\\ude42\""
        );
        assert_eq!(r("{{ '<&>' | tojson }}", json!({})), r#""<&>""#);
        assert_eq!(
            r("{{ 'a' | string | safe }}{{ 3 | string }}", json!({})),
            "a3"
        );
    }

    #[test]
    fn floats_print_like_cpp() {
        for (v, s) in [
            (0.1, "0.1"),
            (1.0, "1"),
            (1e-7, "1e-07"),
            (123456789.0, "1.23457e+08"),
            (1234.5678, "1234.57"),
            (31.4159265, "31.4159"),
            (-2.5e-5, "-2.5e-05"),
            (100000.0, "100000"),
            (1e6, "1e+06"),
            (0.0001, "0.0001"),
        ] {
            assert_eq!(format_g(v), s, "{v}");
        }
        assert_eq!(format_float_str(1.5), "1.5");
        assert_eq!(format_float_str(2.0), "2.0");
        assert_eq!(r("{{ x }}", json!({"x": 0.25})), "0.25");
    }

    #[test]
    fn strings_and_maps() {
        assert_eq!(r("{{ ' \u{3000}a \n' | trim }}|", json!({})), "\u{3000}a|");
        assert_eq!(
            r(
                "{{ 'a,b,c'.split(',') | join('|') }} {{ 'a,b,c'.rsplit(',', 1) | join('|') }}",
                json!({})
            ),
            "a|b|c a,b|c"
        );
        assert_eq!(
            r(
                "{{ 'xxhixx'.strip('x') }} {{ '  hi'.lstrip() }} {{ 'Hello'.startswith('He') }}",
                json!({})
            ),
            "hi hi True"
        );
        assert_eq!(
            r(
                "{% for k, v in m.items() %}{{ k }}={{ v }};{% endfor %}{{ m.get('z', 9) }}",
                json!({"m": {"b": 1, "a": 2}})
            ),
            "b=1;a=2;9"
        );
        assert_eq!(
            r(
                "{% for k, v in m | items %}{{ k }}{% endfor %}",
                json!({"m": {"z": 1, "y": 2}})
            ),
            "zy"
        );
        assert_eq!(r("{{ 'ab'.replace('', '-') }}", json!({})), "-a-b-");
    }

    #[test]
    fn functions_and_errors() {
        let e = ChatTemplate::new("{{ raise_exception('boom') }}")
            .unwrap()
            .render(&[ChatMessage::new("user", "x")], &ChatOptions::default())
            .unwrap_err();
        assert!(e.to_string().contains("Jinja Exception: boom"), "{e}");
        assert_eq!(e.kind(), konyok_core::ErrorKind::InvalidInput);
        assert!(ChatTemplate::new("{% if %}").is_err());
        assert_eq!(
            r(
                "{{ strftime_now('%Y-%m-%d %H:%M:%S %a %b %j') }}",
                json!({})
            ),
            "2023-11-14 22:13:20 Tue Nov 318"
        );
        assert_eq!(strftime_utc("%d %B %Y", 0), "01 January 1970");
        assert_eq!(strftime_utc("%Y-%m-%d", 951_782_400), "2000-02-29");
    }

    const TPL: &str = "{%- for m in messages %}<{{ m.role }}>{{ m.content }}\
        {%- if m.tool_calls %}{% for t in m.tool_calls %}[{{ t.function.name }}:\
        {%- for k, v in t.function.arguments | items %}{{ k }}={{ v | tojson }}{% endfor %}]{% endfor %}{% endif %}\n\
        {%- endfor %}{% if tools %}T{{ tools | tojson }}{% endif %}\
        {%- if add_generation_prompt %}<a>{{ enable_thinking }}{% endif %}";

    #[test]
    fn normalises_messages_like_llama_cpp() {
        let t = ChatTemplate::new(TPL).unwrap();
        assert_eq!(
            t.caps(),
            TemplateCaps {
                system_role: true,
                object_arguments: true
            }
        );
        let msgs = vec![
            ChatMessage::new("developer", "dev"),
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: Some(json!([{"type": "function", "id": "c1",
                    "function": {"name": "f", "arguments": "{\"z\": 1, \"a\": [1, 2]}"}}])),
                ..ChatMessage::default()
            },
        ];
        let opts = ChatOptions {
            add_generation_prompt: true,
            tools: Some(json!([{"type": "function", "function": {"name": "f",
                "parameters": {"type": "object", "properties": {"z": {}, "a": {}}}}}])),
            ..ChatOptions::default()
        };
        let out = t.render(&msgs, &opts).unwrap();
        assert_eq!(
            out,
            "<system>dev<assistant>[f:z=1a=[1, 2]]T[{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {\"z\": {}, \"a\": {}}}}}]<a>True"
        );
        let mut opts = ChatOptions {
            add_generation_prompt: true,
            tools: Some(json!([])),
            ..ChatOptions::default()
        };
        opts.kwargs.insert("enable_thinking".into(), json!(false));
        assert_eq!(
            t.render(&[ChatMessage::new("user", "u")], &opts).unwrap(),
            "<user>u<a>False"
        );
        let bad = ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(
                json!([{"type": "function", "function": {"name": "f", "arguments": "{oops"}}]),
            ),
            ..ChatMessage::default()
        };
        assert!(t.render(&[bad], &opts).is_err());
    }

    #[test]
    fn system_merged_when_template_ignores_it() {
        let t = ChatTemplate::new("{% for m in messages %}{% if m.role != 'system' %}{{ m.content }}|{% endif %}{% endfor %}").unwrap();
        assert!(!t.caps().system_role);
        let out = t
            .render(
                &[
                    ChatMessage::new("system", "S"),
                    ChatMessage::new("user", "U"),
                ],
                &ChatOptions::default(),
            )
            .unwrap();
        assert_eq!(out, "S\nU|");
    }

    #[test]
    fn whitespace_control_and_bos_stripping() {
        let t = ChatTemplate::new("{{ bos_token }}\n{% if true %}\n  x\n{% endif %}\r\n").unwrap();
        let opts = ChatOptions {
            bos_token: Some("<s>".into()),
            add_bos: true,
            ..ChatOptions::default()
        };
        assert_eq!(t.render(&[], &opts).unwrap(), "\n  x\n");
    }
}
