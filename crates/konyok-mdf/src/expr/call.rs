// SPDX-License-Identifier: Apache-2.0

//! M1-07 (H). The built-in functions `F` of 2.1.

use crate::resolved::{Env, Val};
use konyok_core::{Error, Result};
use std::cmp::Ordering;

/// M1-07. Apply function `f` to evaluated `args`.
///
/// * `min(x, ...)`, `max(x, ...)`: ≥ 1 numbers; all ints → `Int`, else `Float`.
/// * `div_ceil(a, b)`: ints, `a ≥ 0`, `b > 0` → `Int`.
/// * `len(x)`: `List` → element count; `Str` → byte length.
/// * `if(c, a, b)`: `c` `Bool` → `a` or `b` (both already evaluated).
/// * `has(t)`: `t` a `Str` template → `Bool(env.has_tensor(&env.expand(t)?))`.
/// * `has_key(k)`: `k` a `Str` template (`'{a}.attention.recurrent_layers'`) →
///   `Bool(env.has_key(&env.expand(k)?))`: the main source's metadata has the key.
/// * `contains(list, x)`: `Bool`, element equality with numeric promotion.
/// * `last_le(list, x)`: the largest element of the numeric `list` that is ≤ `x` (ints stay
///   `Int`); none → error.
/// * `pow(x, y)`: U01 (konyok-m2b DB1 rules).
/// * `slice(list, a, b)`: elements `a..b` of `list` (ints, `0 ≤ a ≤ b ≤ len`).
/// * `at(x, i)`: `x[i]` for a list, `x` itself for a number (an hparam that is one value or one
///   per layer, konyok-modeldef §6.6 M2b Q3); `i` an int.
/// * Unknown name, wrong arity or argument kinds → `Error::Format` naming the function.
pub fn call(f: &str, args: &[Val], env: &dyn Env) -> Result<Val> {
    match f {
        "min" => extremum(f, args, true),
        "max" => extremum(f, args, false),
        "div_ceil" => match args {
            [Val::Int(a), Val::Int(b)] if *a >= 0 && *b > 0 => {
                Ok(Val::Int(a / b + i64::from(a % b != 0)))
            }
            _ => Err(bad(f, "expects two ints with a >= 0 and b > 0")),
        },
        "len" => match args {
            [Val::List(v)] => Ok(Val::Int(i64::try_from(v.len()).unwrap_or(i64::MAX))),
            [Val::Str(s)] => Ok(Val::Int(i64::try_from(s.len()).unwrap_or(i64::MAX))),
            _ => Err(bad(f, "expects one list or string")),
        },
        "if" => match args {
            [Val::Bool(c), a, b] => Ok(if *c { a.clone() } else { b.clone() }),
            _ => Err(bad(f, "expects (bool, a, b)")),
        },
        "has" => match args {
            [Val::Str(t)] => Ok(Val::Bool(env.has_tensor(&env.expand(t)?))),
            _ => Err(bad(f, "expects one template string")),
        },
        "has_key" => match args {
            [Val::Str(t)] => Ok(Val::Bool(env.has_key(&env.expand(t)?))),
            _ => Err(bad(f, "expects one key template string")),
        },
        "contains" => match args {
            [Val::List(xs), x] => Ok(Val::Bool(xs.iter().any(|e| same(e, x)))),
            _ => Err(bad(f, "expects (list, value)")),
        },
        "last_le" => match args {
            [Val::List(xs), x] if x.as_f64().is_some() => {
                let mut best: Option<&Val> = None;
                for e in xs {
                    if e.as_f64().is_none() {
                        return Err(bad(f, "list elements must be numbers"));
                    }
                    if !matches!(num_cmp(e, x), Some(Ordering::Less | Ordering::Equal)) {
                        continue;
                    }
                    let better = match best {
                        Some(b) => num_cmp(e, b) == Some(Ordering::Greater),
                        None => true,
                    };
                    if better {
                        best = Some(e);
                    }
                }
                best.cloned().ok_or_else(|| bad(f, "no element is <= x"))
            }
            _ => Err(bad(f, "expects (numeric list, number)")),
        },
        "pow" => match args {
            [x, y] => match (x.as_f64(), y.as_f64()) {
                (Some(x), Some(y)) => pow_f64(x, y).map(Val::Float).ok_or_else(|| {
                    bad(f, "x < 0 needs an integer y, and the result must be finite")
                }),
                _ => Err(bad(f, "arguments must be numbers")),
            },
            _ => Err(bad(f, "expects two numbers")),
        },
        "slice" => match args {
            [Val::List(xs), Val::Int(a), Val::Int(b)] if 0 <= *a && a <= b => usize::try_from(*b)
                .ok()
                .and_then(|b| xs.get(*a as usize..b))
                .map(|s| Val::List(s.to_vec()))
                .ok_or_else(|| bad(f, "b exceeds the list length")),
            _ => Err(bad(f, "expects (list, a, b) with ints 0 <= a <= b")),
        },
        "at" => match args {
            [Val::List(xs), Val::Int(i)] => usize::try_from(*i)
                .ok()
                .and_then(|i| xs.get(i))
                .cloned()
                .ok_or_else(|| bad(f, "index out of range")),
            [x, Val::Int(_)] if x.as_f64().is_some() => Ok(x.clone()),
            _ => Err(bad(f, "expects (list or number, int)")),
        },
        _ => Err(bad(f, "unknown function")),
    }
}

/// U01. `y == ±0.5` is `sqrt` / `1/sqrt`, else `powf`; `None` for `x < 0` with a non-integer
/// `y`, or a result that is not finite.
fn pow_f64(x: f64, y: f64) -> Option<f64> {
    if x < 0.0 && y.fract() != 0.0 {
        return None;
    }
    let r = if y == 0.5 {
        x.sqrt()
    } else if y == -0.5 {
        1.0 / x.sqrt()
    } else {
        x.powf(y)
    };
    r.is_finite().then_some(r)
}

/// A `Format` error naming the function.
fn bad(f: &str, why: &str) -> Error {
    Error::Format(format!("{f}(): {why}"))
}

/// `min` / `max` over one or more numbers: all ints → `Int`, otherwise `Float`.
fn extremum(f: &str, args: &[Val], is_min: bool) -> Result<Val> {
    if args.is_empty() {
        return Err(bad(f, "needs at least one number"));
    }
    if let Some(ints) = args.iter().map(Val::as_i64).collect::<Option<Vec<i64>>>() {
        let r = if is_min {
            ints.iter().min()
        } else {
            ints.iter().max()
        };
        return r
            .copied()
            .map(Val::Int)
            .ok_or_else(|| bad(f, "needs at least one number"));
    }
    let fs = args
        .iter()
        .map(Val::as_f64)
        .collect::<Option<Vec<f64>>>()
        .ok_or_else(|| bad(f, "arguments must be numbers"))?;
    let r = if is_min {
        fs.iter().copied().fold(f64::INFINITY, f64::min)
    } else {
        fs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    Ok(Val::Float(r))
}

/// Numeric order with int/float promotion; `None` when either side is not a number.
fn num_cmp(a: &Val, b: &Val) -> Option<Ordering> {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => Some(x.cmp(y)),
        _ => a.as_f64()?.partial_cmp(&b.as_f64()?),
    }
}

/// Element equality for `contains`: numeric promotion, element-wise lists, no cross-kind equality.
fn same(a: &Val, b: &Val) -> bool {
    match (a, b) {
        (Val::Bool(x), Val::Bool(y)) => x == y,
        (Val::Str(x), Val::Str(y)) => x == y,
        (Val::List(x), Val::List(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q))
        }
        _ => num_cmp(a, b) == Some(Ordering::Equal),
    }
}

/// Kani bounded proofs (`tools/gates/kani.sh`).
#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::resolved::VarEnv;
    use konyok_loader::gguf::kani_support::*;

    /// `div_ceil` on any two i64: never a panic or an overflow, an int exactly for a >= 0 and
    /// b > 0.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(9)]
    fn div_ceil_total() {
        let (a, b): (i64, i64) = (kani::any(), kani::any());
        let r = ok(call(
            "div_ceil",
            &[Val::Int(a), Val::Int(b)],
            &VarEnv::default(),
        ));
        assert!(matches!(r, Some(Val::Int(_))) == (a >= 0 && b > 0));
        std::mem::forget(r);
    }
}
