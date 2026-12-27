// SPDX-License-Identifier: Apache-2.0

//! W2-10: `TraceEnc` records launches; its JSONL is the `trace_dispatch` format with buffer ids
//! by first use of (id, offset).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_ir::kernel::{BufId, BufRef, Encoder, Io, Launch, RowChains, StepCx};
use konyok_ir::{CallClass, SeqBucket, TBucket};
use smallvec::smallvec;

fn step() -> StepCx {
    StepCx {
        class: CallClass {
            t: TBucket::One,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        },
        nt: 1,
        p0: 7,
        max_t: 32,
        max_ctx: 1024,
        want: smallvec![0],
        sampling: RowChains::default(),
        drafts: false,
        fast: false,
        pipe: None,
        prefix: "",
    }
}

fn b(id: BufId, off: u64) -> BufRef {
    BufRef { id, off, len: 64 }
}

fn l(e: &mut TraceEnc, name: &str, bufs: &[BufRef], grid: [u32; 3]) {
    let pso = e.pso(name).unwrap();
    e.launch(Launch {
        name: name.into(),
        pso,
        bufs: bufs.iter().copied().collect(),
        writes: 1 << (bufs.len() - 1),
        params: smallvec![4, 9],
        grid,
        threads: 64,
    });
}

#[test]
fn records() {
    let mut e = TraceEnc::new(step(), None);
    assert_eq!(e.step().p0, 7);
    assert_eq!(e.only(), None);
    assert_eq!(e.pso("a").unwrap(), e.pso("a").unwrap());
    assert_ne!(
        e.pso("a").unwrap(),
        e.pso_src("b", "kernel void b() {}").unwrap()
    );
    let (x, w, t) = (BufId::Val(3, 0), BufId::W(1), BufId::Io(Io::Tokens));
    l(&mut e, "embed", &[b(t, 0), b(w, 0), b(x, 0)], [1, 1, 1]);
    l(&mut e, "skip", &[b(x, 0)], [0, 1, 1]);
    e.write(b(t, 0), &[1, 2, 3, 4]).unwrap();
    e.host(Box::new(|_| Ok(()))).unwrap();
    e.commit();
    e.barrier();
    e.wait(0, 1);
    e.signal(1, 2);
    l(
        &mut e,
        "gemv_q8_0",
        &[b(w, 64), b(x, 0), b(x, 64)],
        [2, 1, 1],
    );
    assert_eq!(e.regs("flip"), &[0; 6]);
    e.regs("flip")[1] = 5;
    assert_eq!(e.regs("flip")[1], 5);
    let names: Vec<_> = e.launches().iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names, ["embed", "gemv_q8_0"]);
    assert_eq!(
        e.jsonl(),
        concat!(
            r#"{"name":"embed","grid":[1,1,1],"threads":64,"params":[4, 9],"buffers":["b0", "b1", "b2"]}"#,
            "\n",
            r#"{"name":"gemv_q8_0","grid":[2,1,1],"threads":64,"params":[4, 9],"buffers":["b3", "b2", "b4"]}"#,
            "\n"
        )
    );
    let r = konyok_plan::tracecmp::parse(&e.jsonl()).unwrap();
    assert_eq!(r.len(), 2);
    assert_eq!(r[1].bufs, [3, 2, 4]);
}

#[test]
fn only() {
    let e = TraceEnc::new(step(), Some("ds_attn_qkv"));
    assert_eq!(e.only(), Some("ds_attn_qkv"));
}
