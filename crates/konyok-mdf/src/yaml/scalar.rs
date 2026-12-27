// SPDX-License-Identifier: Apache-2.0

//! M1-02 (H). Plain-scalar typing of the MDF profile (a strict subset of YAML 1.2 core schema).

use crate::node::Node;

/// M1-02. Type one scalar.
///
/// * `quoted` → `Node::Str(raw)`, always.
/// * `~`, `null` → `Null`; `true` / `false` → `Bool` (exactly these spellings; `True`, `yes`,
///   `on` stay strings).
/// * Decimal int `[-+]?[0-9]+` that fits i64 → `Int`; `0x[0-9a-fA-F]+` (no sign) that fits i64
///   → `Int`. An int literal that overflows i64 → `Str(raw)` (it can never pass as a number).
/// * Float `[-+]?([0-9]+\.[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?` or `[-+]?[0-9]+[eE][-+]?[0-9]+`
///   whose value is finite → `Float`; non-finite (`1e999`) → `Str(raw)`; `.inf`, `.nan`,
///   `nan`, `inf` → `Str(raw)`.
/// * Everything else (including the empty string) → `Str(raw)`.
pub fn scalar(raw: &str, quoted: bool) -> Node {
    if quoted {
        return Node::Str(raw.to_owned());
    }
    match raw {
        "~" | "null" => return Node::Null,
        "true" => return Node::Bool(true),
        "false" => return Node::Bool(false),
        _ => {}
    }
    if is_decimal_int(raw) {
        return raw
            .parse::<i64>()
            .map_or_else(|_| Node::Str(raw.to_owned()), Node::Int);
    }
    if let Some(digits) = raw.strip_prefix("0x") {
        if is_hex_digits(digits) {
            return i64::from_str_radix(digits, 16)
                .map_or_else(|_| Node::Str(raw.to_owned()), Node::Int);
        }
        return Node::Str(raw.to_owned());
    }
    let float = is_float_literal(raw)
        .then(|| raw.parse::<f64>().ok())
        .flatten()
        .filter(|v| v.is_finite());
    if let Some(v) = float {
        return Node::Float(v);
    }
    Node::Str(raw.to_owned())
}

/// `[-+]?[0-9]+`
fn is_decimal_int(s: &str) -> bool {
    is_digits(unsign(s))
}

/// `[0-9a-fA-F]+`
fn is_hex_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Float grammar of the profile (see the module doc); the value is checked by the caller.
fn is_float_literal(s: &str) -> bool {
    let body = unsign(s);
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(i) => (&body[..i], Some(&body[i + 1..])),
        None => (body, None),
    };
    let mantissa_ok = match mantissa.find('.') {
        Some(dot) => {
            let (int_part, frac) = (&mantissa[..dot], &mantissa[dot + 1..]);
            (int_part.is_empty() || is_digits(int_part))
                && (frac.is_empty() || is_digits(frac))
                && !(int_part.is_empty() && frac.is_empty())
        }
        None => is_digits(mantissa) && exponent.is_some(),
    };
    let exponent_ok = exponent.is_none_or(|e| is_digits(unsign(e)));
    mantissa_ok && exponent_ok
}

/// Strip one leading `+` or `-`.
fn unsign(s: &str) -> &str {
    s.strip_prefix(['+', '-']).unwrap_or(s)
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}
