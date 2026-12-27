// SPDX-License-Identifier: Apache-2.0

//! W2-12: `PlanLoad` header-only on the `ds-t4` header: weights, values, scratch, state, io as
//! references; declarations recorded.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

#[path = "common/m3.rs"]
mod m3;

use konyok_exec::metal::fmt::Fmt;
use konyok_exec::plan::PlanLoad;
use konyok_ir::kernel::{BufId, Io};
use std::sync::Arc;

#[test]
fn header_only() {
    let rw = m3::row("ds-t4");
    let g = Arc::new(rw.g.clone());
    let mut ld =
        PlanLoad::header(Arc::new(rw.r.clone()), g.clone(), rw.src.clone(), 640, 2048).unwrap();
    assert_eq!((ld.max_t(), ld.max_ctx(), ld.tops()), (640, 2048, false));
    assert_eq!(ld.hp("n_embd"), rw.r.hparams.get("n_embd"));
    assert!(ld.fmts("ds").gemv.is_empty());
    let mut n = 0;
    for bw in
        rw.r.weights
            .iter()
            .filter(|b| b.slot == "w" && b.file.is_some())
    {
        let w = ld.wt(bw.node as u32, &bw.slot).unwrap();
        assert_eq!(w.fmt, Fmt::of_ggml(w.ty), "{}", bw.declared);
        assert!(w.k > 0 && w.rows > 0 && w.rb > 0, "{}", bw.declared);
        assert_eq!(
            w.buf.len(),
            w.rows * w.rb * w.n_expert.max(1),
            "{}",
            bw.declared
        );
        assert!(matches!(w.buf.0.id, BufId::W(_)));
        n += 1;
    }
    assert!(n > 10);
    let missing = rw.r.weights.iter().find(|b| b.file.is_none());
    if let Some(bw) = missing {
        assert!(ld.wt_opt(bw.node as u32, &bw.slot).unwrap().is_none());
    }
    let v = g.logits.unwrap();
    assert_eq!(ld.producer(v), g.vals[v as usize].src);
    let x = ld.val(v, 0, "logits", 400);
    assert_eq!((x.0.id, x.len()), (BufId::Val(v, 0), 400 * 640));
    assert_eq!(ld.scratch("tmp", 96).len(), 96);
    let s = ld.state(0, 1, 10, 5);
    assert_eq!((s.0.id, s.len()), (BufId::State(0, 1), 10 * 2048 + 5));
    assert_eq!(ld.io(Io::Tokens).0.id, BufId::Io(Io::Tokens));
    let d = ld.decls();
    assert_eq!(d.hints, [(v, 0, "logits", 400)]);
    assert_eq!(d.scratch, [("tmp", 96)]);
    assert_eq!(d.state, [(0, 1, 10, 5)]);
}
