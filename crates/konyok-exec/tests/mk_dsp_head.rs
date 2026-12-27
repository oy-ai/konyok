// SPDX-License-Identifier: Apache-2.0

//! F-ds-23 (oracle b): the fragment's launches occur in the recorded `ds-t4-dsp` draft calls.

#![cfg(target_vendor = "apple")]
#![allow(
    clippy::type_complexity,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::plan::CallKind;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_plan::tracecmp;

/// The draft calls of `ds-t4-dsp`, emitted with only `frag` (register `reg` word 0 set when
/// given): per call its launches, and the recorded call.
fn drafts(
    frag: &str,
    reg: Option<&'static str>,
) -> Vec<(Vec<konyok_ir::kernel::Launch>, Vec<tracecmp::Rec>)> {
    let rw = m3::row("ds-t4-dsp");
    let mut m = rw.model();
    let mut out = Vec::new();
    for c in rw.calls.iter().filter(|c| c.kind == "draft") {
        let mut got = Vec::new();
        for st in rw.steps(c) {
            let mut e = TraceEnc::new(st, Some(frag));
            if let Some(k) = reg {
                konyok_ir::kernel::Encoder::regs(&mut e, k)[0] = 1;
            }
            m.emit(CallKind::Draft, &mut e)
                .unwrap_or_else(|err| panic!("draft call {}: {err}", c.i));
            got.extend_from_slice(e.launches());
        }
        out.push((got, rw.rec(c)));
    }
    assert!(!out.is_empty(), "ds-t4-dsp: no draft call");
    out
}

/// Every launch of the fragment occurs in the recorded draft call, in order.
#[test]
fn in_order() {
    for (got, rec) in drafts("F-ds-23", None) {
        assert!(!got.is_empty(), "F-ds-23: no launch");
        let mut from = 0;
        for l in &got {
            let at = tracecmp::within(std::slice::from_ref(l), &rec, from)
                .unwrap_or_else(|| panic!("F-ds-23: {} not found from line {from}", l.name));
            from = at + 1;
        }
    }
}
