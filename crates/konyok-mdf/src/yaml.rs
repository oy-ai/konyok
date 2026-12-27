// SPDX-License-Identifier: Apache-2.0

//! M1-01 (H). The strict YAML profile (2.1, V1) over saphyr-parser events. The ONLY file that
//! imports `saphyr_parser`.

use crate::limits::Limits;
use crate::node::Node;
use konyok_core::{Error, Result};
use saphyr_parser::{Event, Parser, ScalarStyle, ScanError};
use std::collections::HashSet;

mod scalar;
pub use scalar::scalar;

/// M1-01. Parse MDF text into a [`Node`] (events of `saphyr_parser::Parser::new_from_str` → tree).
///
/// * `text.len() > lim.max_bytes` → error before parsing.
/// * Exactly one document; an empty stream (only comments/whitespace) is an error; a second
///   document is an error.
/// * Rejected: anchors (an event with anchor id ≠ 0), aliases, tags (any `Some(tag)`), merge keys
///   (`<<` as a plain key), non-string keys (a key that is a collection, or a plain scalar that
///   [`scalar`] does not turn into `Node::Str`; quoted keys are strings), duplicate keys.
/// * Nesting deeper than `lim.max_depth` (each open sequence or mapping counts 1) is an error,
///   reported as soon as the event that crosses it arrives.
/// * Scalars: plain → [`scalar`]`(text, false)`; single- or double-quoted, literal or folded →
///   [`scalar`]`(text, true)` (always `Str`).
/// * Parser errors carry line and column. Every error is `Error::Format` beginning `"mdf yaml: "`.
/// * Never panics, on any input (fuzz target M1-43).
pub fn parse(text: &str, lim: &Limits) -> Result<Node> {
    if text.len() > lim.max_bytes {
        return Err(fail(format!(
            "{} bytes exceed the limit of {}",
            text.len(),
            lim.max_bytes
        )));
    }
    let mut stack: Vec<Frame> = Vec::new();
    let mut root: Option<Node> = None;
    let mut documents = 0usize;
    for item in Parser::new_from_str(text) {
        let (event, _span) = item.map_err(scan_error)?;
        match event {
            Event::Nothing | Event::StreamStart | Event::DocumentEnd => {}
            Event::StreamEnd => break,
            Event::DocumentStart(_) => {
                documents += 1;
                if documents > 1 {
                    return Err(fail("more than one document"));
                }
            }
            Event::Alias(_) => return Err(fail("aliases are not allowed")),
            Event::Scalar(value, style, anchor, tag) => {
                refuse_anchor_or_tag(anchor, tag.is_some())?;
                let quoted = !matches!(style, ScalarStyle::Plain);
                if key_expected(&stack) {
                    let key = key_text(&value, quoted)?;
                    if let Some(Frame::Map(map)) = stack.last_mut() {
                        if !map.keys.insert(key.clone()) {
                            return Err(fail(format!("duplicate key {key:?}")));
                        }
                        map.pending = Some(key);
                    }
                } else {
                    attach(&mut stack, &mut root, scalar(&value, quoted))?;
                }
            }
            Event::SequenceStart(anchor, tag) => {
                refuse_anchor_or_tag(anchor, tag.is_some())?;
                open(&mut stack, lim, Frame::Seq(Vec::new()))?;
            }
            Event::MappingStart(anchor, tag) => {
                refuse_anchor_or_tag(anchor, tag.is_some())?;
                open(&mut stack, lim, Frame::Map(MapFrame::default()))?;
            }
            Event::SequenceEnd => match stack.pop() {
                Some(Frame::Seq(items)) => attach(&mut stack, &mut root, Node::Seq(items))?,
                _ => return Err(fail("unbalanced sequence")),
            },
            Event::MappingEnd => match stack.pop() {
                Some(Frame::Map(map)) if map.pending.is_none() => {
                    attach(&mut stack, &mut root, Node::Map(map.kv))?;
                }
                _ => return Err(fail("unbalanced mapping or a key without a value")),
            },
        }
    }
    if !stack.is_empty() {
        return Err(fail("unexpected end of input"));
    }
    root.ok_or_else(|| fail("no document"))
}

/// An open collection while its events arrive.
enum Frame {
    Seq(Vec<Node>),
    Map(MapFrame),
}

#[derive(Default)]
struct MapFrame {
    kv: Vec<(String, Node)>,
    keys: HashSet<String>,
    /// The key whose value is the next node.
    pending: Option<String>,
}

fn fail(msg: impl std::fmt::Display) -> Error {
    Error::Format(format!("mdf yaml: {msg}"))
}

fn scan_error(e: ScanError) -> Error {
    let at = e.marker();
    fail(format!(
        "line {} column {}: {}",
        at.line(),
        at.col(),
        e.info()
    ))
}

fn refuse_anchor_or_tag(anchor: usize, tagged: bool) -> Result<()> {
    if anchor != 0 {
        return Err(fail("anchors are not allowed"));
    }
    if tagged {
        return Err(fail("tags are not allowed"));
    }
    Ok(())
}

/// True where the next node is a mapping key.
fn key_expected(stack: &[Frame]) -> bool {
    matches!(stack.last(), Some(Frame::Map(m)) if m.pending.is_none())
}

fn key_text(text: &str, quoted: bool) -> Result<String> {
    if quoted {
        return Ok(text.to_owned());
    }
    if text == "<<" {
        return Err(fail("merge keys are not allowed"));
    }
    match scalar(text, false) {
        Node::Str(s) => Ok(s),
        _ => Err(fail("a mapping key must be a string; quote it")),
    }
}

fn open(stack: &mut Vec<Frame>, lim: &Limits, frame: Frame) -> Result<()> {
    if key_expected(stack) {
        return Err(fail("a mapping key must be a string"));
    }
    if stack.len() >= lim.max_depth {
        return Err(fail(format!("nesting deeper than {}", lim.max_depth)));
    }
    stack.push(frame);
    Ok(())
}

/// Give a finished node to the innermost open collection, or make it the document root.
fn attach(stack: &mut [Frame], root: &mut Option<Node>, node: Node) -> Result<()> {
    match stack.last_mut() {
        None => {
            if root.is_some() {
                return Err(fail("more than one value in a document"));
            }
            *root = Some(node);
        }
        Some(Frame::Seq(items)) => items.push(node),
        Some(Frame::Map(map)) => {
            let key = map
                .pending
                .take()
                .ok_or_else(|| fail("a mapping value without a key"))?;
            map.kv.push((key, node));
        }
    }
    Ok(())
}

/// Kani bounded proofs (`tools/gates/kani.sh`): the V1 depth limit.
#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use konyok_loader::gguf::kani_support::*;

    /// Opening a collection two levels deep against any `max_depth`: refused exactly when it
    /// would exceed it. The stack is forgotten: the drop glue of the recursive `Node` would
    /// unroll to the bound.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(3)]
    fn open_respects_max_depth() {
        let mut stack = vec![Frame::Seq(Vec::new()), Frame::Seq(Vec::new())];
        let lim = Limits {
            max_depth: usize::from(kani::any::<u8>() % 5),
            ..Limits::DEFAULT
        };
        let opened = ok(open(&mut stack, &lim, Frame::Seq(Vec::new()))).is_some();
        assert!(opened == (2 < lim.max_depth) && stack.len() == 2 + usize::from(opened));
        std::mem::forget(stack);
    }
}
