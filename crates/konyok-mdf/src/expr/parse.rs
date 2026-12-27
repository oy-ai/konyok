// SPDX-License-Identifier: Apache-2.0

//! M1-05 (H). The expression parser (precedence climbing over 2.1 `E`).

use super::lex::lex;
use crate::limits::Limits;
use crate::schema::{BinOp, Expr, FUNCTIONS, Tok, UnOp};
use konyok_core::{Error, Result};

/// M1-05. Parse `src` ([`super::lex`] first) into an [`Expr`].
///
/// Grammar (lowest precedence first; binary operators are left-associative; a comparison is
/// non-associative: `a < b < c` is an error):
/// `or = and ('||' and)*; and = cmp ('&&' cmp)*; cmp = sum (op sum)?; sum = mul (('+'|'-') mul)*;
/// mul = un (('*'|'/'|'%') un)*; un = ('-'|'!') un | atom`;
/// `atom = Int | Float | Bool | Str | Ident '.' Ident (Field) | Ident '[' E ']' (Index) |
/// F '(' E (',' E)* ')' (Call) | Ident (Var) | '(' E ')'`.
///
/// * `-` before an `Int` or `Float` literal is still `Unary(Neg, ..)` (no folding).
/// * A call needs a name in [`crate::schema::FUNCTIONS`] and at least one argument; an ident
///   followed by `(` that is not a function is an error. A function name without `(` is a `Var`.
/// * Tree depth > `lim.max_expr_depth` → error. A leaf is 1; `Unary`, `Binary`, `Index`, `Call`
///   and a parenthesised group `( E )` each add 1 over their deepest child (so `((a))` is 3 for
///   the limit although the tree is just `Var(a)`). Recursion must stay bounded by that depth, so a hostile
///   `((((...` of 256 bytes returns an error instead of overflowing the stack.
/// * Trailing tokens → error. Errors are `Error::Format` and quote `src`.
pub fn parse(src: &str, lim: &Limits) -> Result<Expr> {
    let toks = lex(src, lim)?;
    let mut p = Parser {
        src,
        toks,
        pos: 0,
        max: lim.max_expr_depth,
        nest: 0,
    };
    let (e, _) = p.or()?;
    if p.pos < p.toks.len() {
        return Err(p.err("unexpected token after the expression"));
    }
    Ok(e)
}

/// An expression with its tree depth.
type Parsed = (Expr, usize);

struct Parser<'a> {
    src: &'a str,
    toks: Vec<Tok>,
    pos: usize,
    max: usize,
    /// Currently open nested constructs (`(`, unary operand, index, call arguments); bounds the
    /// recursion independently of the tree depth check.
    nest: usize,
}

impl Parser<'_> {
    fn err(&self, what: &str) -> Error {
        Error::Format(format!("{what} in {:?}", self.src))
    }

    fn peek_punct(&self, p: &str) -> bool {
        matches!(self.toks.get(self.pos), Some(Tok::Punct(q)) if *q == p)
    }

    fn eat(&mut self, p: &str) -> bool {
        let hit = self.peek_punct(p);
        if hit {
            self.pos += 1;
        }
        hit
    }

    fn expect(&mut self, p: &str) -> Result<()> {
        if self.eat(p) {
            Ok(())
        } else {
            Err(self.err(&format!("expected {p:?}")))
        }
    }

    /// Checks a tree depth against the limit.
    fn fit(&self, d: usize) -> Result<usize> {
        if d > self.max {
            Err(self.err(&format!("expression nests deeper than {}", self.max)))
        } else {
            Ok(d)
        }
    }

    /// Enters one nested construct.
    fn enter(&mut self) -> Result<()> {
        self.nest += 1;
        if self.nest > self.max {
            Err(self.err(&format!("expression nests deeper than {}", self.max)))
        } else {
            Ok(())
        }
    }

    fn leave(&mut self) {
        self.nest -= 1;
    }

    fn bin(&self, op: BinOp, l: Parsed, r: Parsed) -> Result<Parsed> {
        let d = self.fit(l.1.max(r.1) + 1)?;
        Ok((Expr::Binary(op, Box::new(l.0), Box::new(r.0)), d))
    }

    fn or(&mut self) -> Result<Parsed> {
        let mut l = self.and()?;
        while self.eat("||") {
            let r = self.and()?;
            l = self.bin(BinOp::Or, l, r)?;
        }
        Ok(l)
    }

    fn and(&mut self) -> Result<Parsed> {
        let mut l = self.cmp()?;
        while self.eat("&&") {
            let r = self.cmp()?;
            l = self.bin(BinOp::And, l, r)?;
        }
        Ok(l)
    }

    fn cmp(&mut self) -> Result<Parsed> {
        let l = self.sum()?;
        let op = match self.toks.get(self.pos) {
            Some(Tok::Punct("==")) => BinOp::Eq,
            Some(Tok::Punct("!=")) => BinOp::Ne,
            Some(Tok::Punct("<")) => BinOp::Lt,
            Some(Tok::Punct("<=")) => BinOp::Le,
            Some(Tok::Punct(">")) => BinOp::Gt,
            Some(Tok::Punct(">=")) => BinOp::Ge,
            _ => return Ok(l),
        };
        self.pos += 1;
        let r = self.sum()?;
        self.bin(op, l, r)
    }

    fn sum(&mut self) -> Result<Parsed> {
        let mut l = self.mul()?;
        loop {
            let op = if self.eat("+") {
                BinOp::Add
            } else if self.eat("-") {
                BinOp::Sub
            } else {
                break;
            };
            let r = self.mul()?;
            l = self.bin(op, l, r)?;
        }
        Ok(l)
    }

    fn mul(&mut self) -> Result<Parsed> {
        let mut l = self.un()?;
        loop {
            let op = if self.eat("*") {
                BinOp::Mul
            } else if self.eat("/") {
                BinOp::Div
            } else if self.eat("%") {
                BinOp::Rem
            } else {
                break;
            };
            let r = self.un()?;
            l = self.bin(op, l, r)?;
        }
        Ok(l)
    }

    fn un(&mut self) -> Result<Parsed> {
        let op = if self.eat("-") {
            UnOp::Neg
        } else if self.eat("!") {
            UnOp::Not
        } else {
            return self.atom();
        };
        self.enter()?;
        let (e, d) = self.un()?;
        self.leave();
        Ok((Expr::Unary(op, Box::new(e)), self.fit(d + 1)?))
    }

    fn atom(&mut self) -> Result<Parsed> {
        let Some(t) = self.toks.get(self.pos).cloned() else {
            return Err(self.err("unexpected end of expression"));
        };
        self.pos += 1;
        match t {
            Tok::Int(n) => Ok((Expr::Int(n), 1)),
            Tok::Float(x) => Ok((Expr::Float(x), 1)),
            Tok::Bool(b) => Ok((Expr::Bool(b), 1)),
            Tok::Str(s) => Ok((Expr::Str(s), 1)),
            Tok::Ident(name) => self.ident(name),
            Tok::Punct("(") => {
                self.enter()?;
                let (e, d) = self.or()?;
                self.expect(")")?;
                self.leave();
                Ok((e, self.fit(d + 1)?))
            }
            Tok::Punct(_) => Err(self.err("unexpected token")),
        }
    }

    /// The atoms that start with an identifier: field, index, call or variable.
    fn ident(&mut self, name: String) -> Result<Parsed> {
        if self.eat(".") {
            let Some(Tok::Ident(field)) = self.toks.get(self.pos).cloned() else {
                return Err(self.err("expected a field name after '.'"));
            };
            self.pos += 1;
            return Ok((Expr::Field(name, field), 1));
        }
        if self.eat("[") {
            self.enter()?;
            let (e, d) = self.or()?;
            self.expect("]")?;
            self.leave();
            return Ok((Expr::Index(name, Box::new(e)), self.fit(d + 1)?));
        }
        if self.eat("(") {
            if !FUNCTIONS.contains(&name.as_str()) {
                return Err(self.err(&format!("unknown function {name:?}")));
            }
            self.enter()?;
            let mut args = Vec::new();
            let mut depth = 0;
            loop {
                let (e, d) = self.or()?;
                depth = depth.max(d);
                args.push(e);
                if !self.eat(",") {
                    break;
                }
            }
            self.expect(")")?;
            self.leave();
            return Ok((Expr::Call(name, args), self.fit(depth + 1)?));
        }
        Ok((Expr::Var(name), 1))
    }
}
