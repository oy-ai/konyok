// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O). Attachments resolved (C6;  D9): one [`AttachPlan`] per
//! `attach.<id>`, beside [`Resolved`] (no field is added to it). `drafter` and `mtp` need an
//! MDF of `family: drafter`, `vision` one of `family: vision`, `lora` none.

use crate::limits::Limits;
use crate::resolved::{Resolved, Val};
use crate::schema::{Attach, AttachKind, ScalarTy};
use std::collections::BTreeMap;

mod opts;
mod ports;
mod resolve;
mod taps;

pub use opts::opts;
pub use ports::ports;
pub use resolve::resolve;
pub use taps::taps;

/// One resolved attachment.
#[derive(Debug, Clone, PartialEq)]
pub struct AttachPlan {
    pub id: String,
    pub kind: AttachKind,
    /// Source id ([`src_id`]).
    pub src: String,
    /// The attachment's MDF resolved on its own header (`None` for `lora`). Its sources
    /// (N08 re-spec): `main` = the attachment's file, `host` = the host's `main` (drafter, mtp:
    /// a weight `{name: token_embd.weight, src: host}` reads the target's tensor). Host values
    /// (tapped features, the MTP stream) enter its graph through `port` nodes, typed there.
    pub part: Option<Resolved>,
    /// Host layers tapped (`drafter` only), strictly rising.
    pub taps: Vec<u32>,
    /// The host values the attachment's `port` nodes read (`drafter`, `mtp`), in document order.
    pub ports: Vec<HostPort>,
    /// Typed opts ([`decls`]), defaults filled.
    pub opts: BTreeMap<String, Val>,
}

/// One linked port: a `port` node of the attached graph and the name of the host value it reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostPort {
    pub port: String,
    pub value: String,
}

/// One typed opt: `words` (non-empty) restricts a `str`; `[min, max]` bounds a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptDecl {
    pub name: &'static str,
    pub ty: ScalarTy,
    pub words: &'static [&'static str],
    pub min: i64,
    pub max: i64,
}

const fn num(name: &'static str, ty: ScalarTy, min: i64, max: i64) -> OptDecl {
    OptDecl {
        name,
        ty,
        words: &[],
        min,
        max,
    }
}

const DRAFTER: [OptDecl; 1] = [num("block", ScalarTy::Uint, 1, 16)];
const MTP: [OptDecl; 1] = [OptDecl {
    name: "vocab",
    ty: ScalarTy::Str,
    words: &["full", "sub"],
    min: 0,
    max: 0,
}];
/// A free string opt of at most `max` bytes (`min` unused).
const fn text(name: &'static str, max: i64) -> OptDecl {
    OptDecl {
        name,
        ty: ScalarTy::Str,
        words: &[],
        min: 0,
        max,
    }
}

/// `max_tokens`; `begin`, `end`, `pad` (O amendment, 3v): the text before an image, after it, and
/// the placeholder, as written in the model's vocabulary (`"<|image>"`, `"<image|>"`,
/// `"<|image|>"`); default "" = none (no text; `pad` = the `inject` token's id). V12-21 reads them
/// from `AttachPlan::opts` and tokenizes each with special tokens into `konyok_media::Media`'s
/// `lead` / `tail` / `pad` (NV5), refusing a `pad` that is not one token equal to `inject`'s `token`.
const VISION: [OptDecl; 4] = [
    num(
        "max_tokens",
        ScalarTy::Uint,
        1,
        Limits::DEFAULT.max_image_tokens as i64,
    ),
    text("begin", 64),
    text("end", 64),
    text("pad", 64),
];
const LORA: [OptDecl; 1] = [num("scale", ScalarTy::Float, 0, 16)];

/// The opts of `kind` (D9): drafter `block`; mtp `vocab: full | sub`; vision `max_tokens`,
/// `begin`, `end`, `pad`; lora `scale`.
pub fn decls(kind: AttachKind) -> &'static [OptDecl] {
    match kind {
        AttachKind::Drafter => &DRAFTER,
        AttachKind::Mtp => &MTP,
        AttachKind::Vision => &VISION,
        AttachKind::Lora => &LORA,
    }
}

/// The source id of `attach.<id>`: `main` for `src: {self: true}`, else `attach.<id>`.
pub fn src_id(id: &str, a: &Attach) -> String {
    if a.src.this == Some(true) {
        "main".to_string()
    } else {
        format!("attach.{id}")
    }
}
