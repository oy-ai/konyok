// SPDX-License-Identifier: Apache-2.0

//! S-ds-7 (T-S): the dsp kernels tile the `dflash` graph of `ds-t4-dsp` (its draft calls plan
//! with them, prepared header-only on the target's `host` source), run their prologue on every
//! draft step, and reach each fragment in the order of `dspark_draft`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::plan::CallKind;
use konyok_exec::plan::enc_trace::TraceEnc;

/// Emits every draft call of `ds-t4-dsp` with only `frag`: the first error, or the number of
/// launches (none while `frag` is a stub: it errors before launching).
fn draft(frag: &str) -> Result<usize, String> {
    let rw = m3::row("ds-t4-dsp");
    let mut m = rw.model();
    let (mut n, mut launches) = (0, 0);
    for c in rw.calls.iter().filter(|c| c.kind == "draft") {
        for st in rw.steps(c) {
            n += 1;
            let mut e = TraceEnc::new(st, Some(frag));
            if let Err(err) = m.emit(CallKind::Draft, &mut e) {
                return Err(err.to_string());
            }
            launches += e.launches().len();
        }
    }
    assert!(n > 0, "ds-t4-dsp: no draft call");
    Ok(launches)
}

/// No fragment: the plan tiles, prepares and runs every prologue.
#[test]
fn plans() {
    assert_eq!(draft("-"), Ok(0));
}

/// Each draft fragment's kernel is in the plan: its stub is reached (the error names it), or,
/// once implemented, it launches; the target-side features are not encoded in a draft call.
#[test]
fn fragments_reached() {
    for f in ["F-ds-20", "F-ds-21", "F-ds-22", "F-ds-23"] {
        match draft(f) {
            Err(err) => assert!(
                err.contains("not implemented yet") && err.contains(f),
                "{f}: {err}"
            ),
            Ok(n) => assert!(n > 0, "{f}: not reached (no stub error, no launches)"),
        }
    }
    assert_eq!(draft("F-ds-19"), Ok(0));
}

/// The ds kernels leave the drafter alone and the dsp kernels the target.
#[test]
fn flavors() {
    use konyok_ir::kernel::{Backend, Numerics};
    use konyok_ir::{Kernel, KernelRegistry, SelectCx};
    m3::link();
    let rw = m3::row("ds-t4");
    let st = m3::step(1, 0, rw.max_t, rw.max_ctx);
    let cx = SelectCx {
        g: &rw.g,
        class: st.class,
        numerics: Numerics::Exact,
        backend: Backend::Metal,
        caps: None,
    };
    let used = vec![false; rw.g.nodes.len()];
    for id in [
        "dsp_feat", "dsp_kv", "dsp_mix", "dsp_hc", "dsp_attn", "dsp_ffn", "dsp_head", "dsp_conf",
    ] {
        let k: &'static dyn Kernel = KernelRegistry::require(id).unwrap();
        for root in 0..rw.g.nodes.len() as u32 {
            if let Some(m) = konyok_ir::pat::find(&rw.g, k.decl().pat, root, &used) {
                assert!(!k.guard(&m, &cx), "{id} on ds-t4 node {root}");
            }
        }
    }
}
