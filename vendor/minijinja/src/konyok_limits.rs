//! konyok patch (HH-PATCH.md): resource limits for templates that come from untrusted files.
//!
//! Chat templates ship inside model files, so a template is attacker-controlled input. Fuel bounds
//! the number of instructions; this module bounds what a single instruction can produce and how much
//! work formatting nested values can do:
//!
//! * a thread-local *work budget*: every value an instruction produces is charged by its own size
//!   (string bytes / 16, one unit per container slot; elements were charged when produced), every
//!   emitted string by its length, every container entry that is formatted (`Display` / `Debug`)
//!   by one unit plus its string bytes / 16. When the budget runs out the render fails.
//! * hard caps on one string ([`MAX_STRING_LEN`]) and one container ([`MAX_SEQ_LEN`]),
//! * a nesting limit ([`MAX_DEPTH`]) on every literal or call result (the only values that can nest
//!   deeper) and when formatting, so no recursion (formatting, comparison, drop) outgrows the stack,
//! * no namespace inside a sequence, map or namespace, so values never form reference cycles.
//!
//! Everything is inert until [`set_budget`] is called on the rendering thread and the environment
//! has fuel set: ordinary minijinja users are unaffected.

use std::cell::Cell;

use crate::error::{Error, ErrorKind};
use crate::value::{ObjectRepr, Value, ValueKind};

/// Longest string one operation may produce (bytes).
pub const MAX_STRING_LEN: usize = 64 << 20;
/// Most entries in one sequence or map.
pub const MAX_SEQ_LEN: usize = 1 << 20;
/// Deepest nesting of sequences / maps.
pub const MAX_DEPTH: usize = 256;

thread_local! {
    static BUDGET: Cell<Option<u64>> = const { Cell::new(None) };
    static RENDER_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Arm (`Some(units)`) or disarm (`None`) the work budget of the current thread.
pub fn set_budget(units: Option<u64>) {
    BUDGET.with(|b| b.set(units));
    RENDER_DEPTH.with(|d| d.set(0));
}

/// Units left on this thread (`None`: unlimited).
pub fn remaining() -> Option<u64> {
    BUDGET.with(|b| b.get())
}

/// Charge `units`; `false` once the budget is exhausted.
pub fn consume(units: u64) -> bool {
    BUDGET.with(|b| match b.get() {
        None => true,
        Some(left) => match left.checked_sub(units) {
            Some(l) => {
                b.set(Some(l));
                true
            }
            None => {
                b.set(Some(0));
                false
            }
        },
    })
}

fn armed() -> bool {
    BUDGET.with(|b| b.get().is_some())
}

fn limit_error(what: &str) -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!("template exceeded its resource limits ({what})"),
    )
}

/// Check that a string of `len` bytes may be produced.
pub fn check_len(len: usize) -> Result<(), Error> {
    if armed() && len > MAX_STRING_LEN {
        return Err(limit_error("string too long"));
    }
    Ok(())
}

/// Check that a container of `n` entries may be produced.
pub fn check_count(n: usize) -> Result<(), Error> {
    if armed() && n > MAX_SEQ_LEN {
        return Err(limit_error("too many items"));
    }
    Ok(())
}

/// Whether [`check_value`] walks a produced value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Scan {
    /// Built from values that already passed the check (`+`, `*`, `~`, slices): it holds nothing
    /// deeper or new, so only its own size is checked.
    None,
    /// A literal (`[a, b]`, `{k: v}`, `(a, b)`) or the result of a filter, method or function: it
    /// may nest one level deeper than anything before, or hold a namespace. Walked.
    Walk,
}

/// Size caps and budget charge for a value an instruction just produced, and for [`Scan::Walk`]
/// values: nesting at most [`MAX_DEPTH`] (dropping or comparing a deeper value recurses past any
/// stack), and no namespace inside it (namespaces are the only mutable values; kept out of every
/// container they cannot form reference cycles: `{% set ns.me = ns %}`, `ns.l = [ns]`). The walk
/// charges one unit per element it visits.
pub fn check_value(v: &Value, scan: Scan) -> Result<(), Error> {
    if !armed() {
        return Ok(());
    }
    if let Some(s) = v.as_str() {
        if s.len() > MAX_STRING_LEN {
            return Err(limit_error("string too long"));
        }
        if !consume(1 + s.len() as u64 / 16) {
            return Err(limit_error("work budget"));
        }
        return Ok(());
    }
    let Some(obj) = v.as_object() else {
        return Ok(());
    };
    if !matches!(obj.repr(), ObjectRepr::Seq | ObjectRepr::Map) {
        return Ok(());
    }
    let n = obj.enumerator_len().unwrap_or(0);
    if n > MAX_SEQ_LEN {
        return Err(limit_error("too many items"));
    }
    if !consume(1 + n as u64) {
        return Err(limit_error("work budget"));
    }
    if scan == Scan::Walk {
        walk(v, 1)?;
    }
    Ok(())
}

fn is_namespace(v: &Value) -> bool {
    v.downcast_object_ref::<crate::value::namespace_object::Namespace>()
        .is_some()
}

/// The children of `v` (`depth` levels below the produced value).
fn walk(v: &Value, depth: usize) -> Result<(), Error> {
    let Some(obj) = v.as_object() else {
        return Ok(());
    };
    let kids: Vec<Value> = match obj.repr() {
        ObjectRepr::Seq => obj.try_iter().map(|i| i.collect()).unwrap_or_default(),
        ObjectRepr::Map => obj
            .try_iter_pairs()
            .map(|i| i.map(|(_, v)| v).collect())
            .unwrap_or_default(),
        // iterables are lazy (range(), loops): never enumerate them here
        _ => return Ok(()),
    };
    if !consume(kids.len() as u64) {
        return Err(limit_error("work budget"));
    }
    for k in &kids {
        if is_namespace(k) {
            return Err(limit_error("a namespace cannot be stored inside another value"));
        }
        if k.as_object().is_some_and(|o| matches!(o.repr(), ObjectRepr::Seq | ObjectRepr::Map)) {
            if depth >= MAX_DEPTH {
                return Err(limit_error("nesting too deep"));
            }
            walk(k, depth + 1)?;
        }
    }
    Ok(())
}

/// `SetAttr` on a namespace: the assigned value must not be a namespace (see [`check_value`]).
pub fn check_assign(value: &Value) -> Result<(), Error> {
    if armed() && is_namespace(value) {
        return Err(limit_error("a namespace cannot be stored inside another value"));
    }
    Ok(())
}

/// Charge the output of an `Emit` of `v` (containers are charged as they are formatted).
pub fn charge_emit(v: &Value) -> Result<(), Error> {
    if v.kind() == ValueKind::String && !consume(v.as_str().map_or(0, |s| s.len() as u64 / 16)) {
        return Err(limit_error("work budget"));
    }
    Ok(())
}

/// Guard for formatting one container: depth and budget. Formatting fails (`fmt::Error`) past them.
pub(crate) struct RenderGuard(bool);

impl RenderGuard {
    pub(crate) fn enter() -> Result<RenderGuard, std::fmt::Error> {
        if !armed() {
            return Ok(RenderGuard(false));
        }
        let d = RENDER_DEPTH.with(|d| {
            let n = d.get() + 1;
            d.set(n);
            n
        });
        let g = RenderGuard(true);
        if d > MAX_DEPTH || !consume(1) {
            return Err(std::fmt::Error);
        }
        Ok(g)
    }

    /// Charge one formatted entry.
    pub(crate) fn entry(&self, v: &Value) -> std::fmt::Result {
        if self.0 && !consume(1 + v.as_str().map_or(0, |s| s.len() as u64 / 16)) {
            return Err(std::fmt::Error);
        }
        Ok(())
    }
}

impl Drop for RenderGuard {
    fn drop(&mut self) {
        if self.0 {
            RENDER_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
}
