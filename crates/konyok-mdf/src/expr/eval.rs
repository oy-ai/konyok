// SPDX-License-Identifier: Apache-2.0

//! M1-06 (H). The expression evaluator.

use crate::resolved::{Env, Val};
use crate::schema::{BinOp, Expr, UnOp};
use konyok_core::{Error, Result};
use std::cmp::Ordering;

/// M1-06. Evaluate `e`. Total: never panics, never loops.
///
/// * `Var` → `env.var`; unknown → error naming it. `Field(s, n)` → `env.field`; unknown → error.
///   `Index(n, i)`: `n` must be a `List`, `i` an `Int` in `0..len`.
/// * `Str(t)` → `Val::Str(t)` unexpanded (functions expand templates).
/// * Arithmetic `+ - * / %` and unary `-`: int ⊕ int → checked i64 (overflow → error);
///   with a float operand both are f64 and a non-finite result is an error.
///   `/` on ints truncates toward zero; `%` on ints is the remainder with the dividend's sign
///   (Rust `checked_div` / `checked_rem`); `/` or `%` by zero (int or float) → error.
/// * Comparisons: numbers compare numerically (int promoted to float when mixed); `==` / `!=`
///   also on two bools, two strings or two lists (element-wise, numeric promotion inside); `<`
///   etc. on non-numbers → error. Result `Bool`.
/// * `&&`, `||`, `!`: operands must be `Bool`; `&&` / `||` short-circuit (the right side is
///   not evaluated, so its errors do not surface).
/// * `Call(f, args)`: evaluate every argument left to right, then [`super::call`].
/// * Type errors name the operator and the operand kinds. All errors are `Error::Format`.
pub fn eval(e: &Expr, env: &dyn Env) -> Result<Val> {
    match e {
        Expr::Int(v) => Ok(Val::Int(*v)),
        Expr::Float(v) => Ok(Val::Float(finite(*v)?)),
        Expr::Bool(b) => Ok(Val::Bool(*b)),
        Expr::Str(t) => Ok(Val::Str(t.clone())),
        Expr::Var(n) => env
            .var(n)
            .ok_or_else(|| Error::Format(format!("unknown name `{n}`"))),
        Expr::Field(s, n) => env
            .field(s, n)
            .ok_or_else(|| Error::Format(format!("unknown field `{s}.{n}`"))),
        Expr::Index(n, i) => index(n, i, env),
        Expr::Unary(op, a) => unary(*op, eval(a, env)?),
        Expr::Binary(op @ (BinOp::And | BinOp::Or), a, b) => {
            let left = need_bool(*op, &eval(a, env)?)?;
            if left == (*op == BinOp::Or) {
                return Ok(Val::Bool(left));
            }
            Ok(Val::Bool(need_bool(*op, &eval(b, env)?)?))
        }
        Expr::Binary(op, a, b) => binary(*op, &eval(a, env)?, &eval(b, env)?),
        Expr::Call(f, args) => {
            let vals = args
                .iter()
                .map(|a| eval(a, env))
                .collect::<Result<Vec<_>>>()?;
            super::call(f, &vals, env)
        }
    }
}

/// `name[i]`: `name` must be a list, `i` an in-range int.
fn index(n: &str, i: &Expr, env: &dyn Env) -> Result<Val> {
    let base = env
        .var(n)
        .ok_or_else(|| Error::Format(format!("unknown name `{n}`")))?;
    let Val::List(items) = &base else {
        return Err(Error::Format(format!(
            "`{n}` is {}, not a list",
            kind(&base)
        )));
    };
    let Val::Int(idx) = eval(i, env)? else {
        return Err(Error::Format(format!("index of `{n}` must be an int")));
    };
    usize::try_from(idx)
        .ok()
        .and_then(|k| items.get(k))
        .cloned()
        .ok_or_else(|| {
            Error::Format(format!(
                "index {idx} out of range for `{n}` (length {})",
                items.len()
            ))
        })
}

fn unary(op: UnOp, v: Val) -> Result<Val> {
    match (op, v) {
        (UnOp::Neg, Val::Int(a)) => a
            .checked_neg()
            .map(Val::Int)
            .ok_or_else(|| Error::Format(format!("integer overflow in `-{a}`"))),
        (UnOp::Neg, Val::Float(a)) => Ok(Val::Float(-a)),
        (UnOp::Not, Val::Bool(b)) => Ok(Val::Bool(!b)),
        (_, v) => {
            let s = if op == UnOp::Neg { "-" } else { "!" };
            Err(Error::Format(format!("`{s}` cannot apply to {}", kind(&v))))
        }
    }
}

/// Every binary operator on evaluated operands (`eval` short-circuits `&&` and `||` itself).
fn binary(op: BinOp, x: &Val, y: &Val) -> Result<Val> {
    match op {
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => arith(op, x, y),
        BinOp::Eq => Ok(Val::Bool(equal(op, x, y)?)),
        BinOp::Ne => Ok(Val::Bool(!equal(op, x, y)?)),
        BinOp::Lt => Ok(Val::Bool(order(op, x, y)?.is_lt())),
        BinOp::Le => Ok(Val::Bool(order(op, x, y)?.is_le())),
        BinOp::Gt => Ok(Val::Bool(order(op, x, y)?.is_gt())),
        BinOp::Ge => Ok(Val::Bool(order(op, x, y)?.is_ge())),
        BinOp::And => Ok(Val::Bool(need_bool(op, x)? && need_bool(op, y)?)),
        BinOp::Or => Ok(Val::Bool(need_bool(op, x)? || need_bool(op, y)?)),
    }
}

fn arith(op: BinOp, x: &Val, y: &Val) -> Result<Val> {
    match (x, y, num(x), num(y)) {
        (Val::Int(a), Val::Int(b), _, _) => int_op(op, *a, *b),
        (_, _, Some(a), Some(b)) => float_op(op, a, b),
        _ => Err(type_err(op, x, y)),
    }
}

fn int_op(op: BinOp, a: i64, b: i64) -> Result<Val> {
    let r = match op {
        BinOp::Add => a.checked_add(b),
        BinOp::Sub => a.checked_sub(b),
        BinOp::Mul => a.checked_mul(b),
        BinOp::Div => a.checked_div(b),
        _ => a.checked_rem(b),
    };
    r.map(Val::Int).ok_or_else(|| match (op, b) {
        (BinOp::Div | BinOp::Rem, 0) => Error::Format(format!("`{}` by zero", sym(op))),
        _ => Error::Format(format!("integer overflow in `{a} {} {b}`", sym(op))),
    })
}

fn float_op(op: BinOp, a: f64, b: f64) -> Result<Val> {
    if matches!(op, BinOp::Div | BinOp::Rem) && b == 0.0 {
        return Err(Error::Format(format!("`{}` by zero", sym(op))));
    }
    let r = match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        _ => a % b,
    };
    finite(r).map(Val::Float)
}

fn equal(op: BinOp, x: &Val, y: &Val) -> Result<bool> {
    match (x, y) {
        (Val::Int(a), Val::Int(b)) => Ok(a == b),
        (Val::Bool(a), Val::Bool(b)) => Ok(a == b),
        (Val::Str(a), Val::Str(b)) => Ok(a == b),
        (Val::List(a), Val::List(b)) => {
            if a.len() != b.len() {
                return Ok(false);
            }
            for (p, q) in a.iter().zip(b) {
                if !equal(op, p, q)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => match (num(x), num(y)) {
            (Some(a), Some(b)) => Ok(a == b),
            _ => Err(type_err(op, x, y)),
        },
    }
}

/// The order of two values; evaluated floats are finite, so two numbers always have one.
fn order(op: BinOp, x: &Val, y: &Val) -> Result<Ordering> {
    match (x, y, num(x), num(y)) {
        (Val::Int(a), Val::Int(b), _, _) => Ok(a.cmp(b)),
        (_, _, Some(a), Some(b)) => a.partial_cmp(&b).ok_or_else(|| type_err(op, x, y)),
        _ => Err(type_err(op, x, y)),
    }
}

/// An int or float as f64 (ints promote); other kinds have no number.
fn num(v: &Val) -> Option<f64> {
    match v {
        Val::Int(a) => Some(*a as f64),
        Val::Float(a) => Some(*a),
        _ => None,
    }
}

fn need_bool(op: BinOp, v: &Val) -> Result<bool> {
    match v {
        Val::Bool(b) => Ok(*b),
        _ => Err(Error::Format(format!(
            "`{}` expects bools, got {}",
            sym(op),
            kind(v)
        ))),
    }
}

fn finite(v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::Format(format!("non-finite float `{v}`")))
    }
}

fn type_err(op: BinOp, x: &Val, y: &Val) -> Error {
    Error::Format(format!(
        "`{}` cannot apply to {} and {}",
        sym(op),
        kind(x),
        kind(y)
    ))
}

fn kind(v: &Val) -> &'static str {
    match v {
        Val::Int(_) => "an int",
        Val::Float(_) => "a float",
        Val::Bool(_) => "a bool",
        Val::Str(_) => "a string",
        Val::List(_) => "a list",
    }
}

fn sym(op: BinOp) -> &'static str {
    match op {
        BinOp::Or => "||",
        BinOp::And => "&&",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Rem => "%",
    }
}

/// Kani bounded proofs (`tools/gates/kani.sh`): the arithmetic is total on every input.
#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use konyok_loader::gguf::kani_support::*;

    /// `+` and `-` on any two i64: an error exactly on overflow, else the exact result; unary `-`.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(3)]
    fn int_add_sub_neg_exact() {
        let (a, b): (i64, i64) = (kani::any(), kani::any());
        let (x, y) = (i128::from(a), i128::from(b));
        let sub: bool = kani::any();
        let (op, exact) = if sub {
            (BinOp::Sub, x - y)
        } else {
            (BinOp::Add, x + y)
        };
        let fits = i128::from(i64::MIN) <= exact && exact <= i128::from(i64::MAX);
        match ok(int_op(op, a, b)) {
            Some(Val::Int(r)) => assert!(i128::from(r) == exact),
            _ => assert!(!fits),
        }
        match ok(unary(UnOp::Neg, Val::Int(a))) {
            Some(Val::Int(r)) => assert!(i128::from(r) == -x),
            _ => assert!(a == i64::MIN),
        }
    }

    /// `*` on any two i64: never a panic; an error only on overflow (never for a 0 or 1 factor).
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(3)]
    fn int_mul_total() {
        let (a, b): (i64, i64) = (kani::any(), kani::any());
        match ok(int_op(BinOp::Mul, a, b)) {
            Some(Val::Int(r)) => assert!((a == 0 || b == 0) == (r == 0)),
            _ => assert!(a != 0 && b != 0 && a != 1 && b != 1),
        }
    }

    /// `/` and `%` on any two i64: an error exactly for a zero divisor or `i64::MIN / -1`.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(3)]
    fn int_div_rem_total() {
        let (a, b): (i64, i64) = (kani::any(), kani::any());
        let op = if kani::any() { BinOp::Div } else { BinOp::Rem };
        let r = ok(int_op(op, a, b));
        assert!(r.is_none() == (b == 0 || (a == i64::MIN && b == -1)));
    }

    /// One float operator on any finite operands (an int promoted on the left): never a
    /// non-finite result, never a panic.
    fn float_case(op: BinOp) {
        let b: f64 = kani::any();
        let x = if kani::any() {
            let a: f64 = kani::any();
            kani::assume(a.is_finite());
            Val::Float(a)
        } else {
            Val::Int(kani::any())
        };
        kani::assume(b.is_finite());
        match ok(binary(op, &x, &Val::Float(b))) {
            Some(Val::Float(r)) => assert!(r.is_finite()),
            Some(Val::Bool(_)) | None => {}
            Some(_) => panic!("arithmetic returned a non-number"),
        }
    }

    /// One proof per operator choice: [`float_case`] on it.
    macro_rules! float_proofs {
        ($($name:ident => $op:expr;)*) => {$(
            #[kani::proof]
            #[kani::stub(std::fmt::format, no_format)]
            #[kani::stub(std::str::from_utf8, utf8_ascii)]
            #[kani::unwind(3)]
            fn $name() {
                float_case($op);
            }
        )*};
    }

    float_proofs! {
        float_add_sub => if kani::any() { BinOp::Add } else { BinOp::Sub };
        float_mul => BinOp::Mul;
        float_div => BinOp::Div;
        float_rem => BinOp::Rem;
        float_compare => BinOp::Le;
    }
}
