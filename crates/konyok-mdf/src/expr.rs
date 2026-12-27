// SPDX-License-Identifier: Apache-2.0

//! Expressions (2.1 `Expr`): lex → parse → eval. Module root (contract: declarations only).
//! The token and tree types are in [`crate::schema`] (`Tok`, `Expr`), values and environments
//! in [`crate::resolved`] (`Val`, `Env`).

mod call;
mod eval;
mod lex;
mod parse;

pub use call::call;
pub use eval::eval;
pub use lex::lex;
pub use parse::parse;

/// Parse and evaluate in one step.
pub fn eval_str(
    src: &str,
    env: &dyn crate::resolved::Env,
    lim: &crate::limits::Limits,
) -> konyok_core::Result<crate::resolved::Val> {
    eval(&parse(src, lim)?, env)
}
