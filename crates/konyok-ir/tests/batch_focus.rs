// SPDX-License-Identifier: Apache-2.0

//! BAT0 ( §2): `Encoder::seqs` / `Encoder::focus` / `per_seq`. A
//! single-sequence encoder (the defaults) runs a sequence-dependent emit once, unfocused, so its
//! launch list is today's; a batching encoder runs it once per sequence, focused, in row order.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::Result;
use konyok_ir::kernel::{BufRef, Encoder, HostJob, Launch, PsoId, RowChains, StepCx, per_seq};
use konyok_ir::ty::SeqRows;
use konyok_ir::{CallClass, SeqBucket, TBucket};
use smallvec::smallvec;

/// A recording encoder; `seqs` empty = the trait defaults for `seqs` / `focus`.
struct Rec {
    whole: StepCx,
    cur: StepCx,
    seqs: Vec<SeqRows>,
    batching: bool,
    log: Vec<String>,
    regs: [u64; 6],
}

impl Rec {
    fn new(batching: bool, seqs: Vec<SeqRows>) -> Rec {
        let nt = seqs.iter().map(|s| s.rows.len()).sum::<usize>().max(1);
        let step = StepCx {
            class: CallClass {
                t: if nt == 1 { TBucket::One } else { TBucket::Few },
                seqs: if seqs.len() > 1 {
                    SeqBucket::Many
                } else {
                    SeqBucket::One
                },
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            nt,
            p0: if seqs.len() == 1 { seqs[0].pos0 } else { 0 },
            max_t: 8,
            max_ctx: 4096,
            want: smallvec![],
            sampling: RowChains::default(),
            drafts: false,
            fast: false,
            pipe: None,
            prefix: "q_",
        };
        Rec {
            whole: step.clone(),
            cur: step,
            seqs,
            batching,
            log: Vec::new(),
            regs: [0; 6],
        }
    }
}

impl Encoder for Rec {
    fn step(&self) -> &StepCx {
        &self.cur
    }
    fn pso(&mut self, _entry: &str) -> Result<PsoId> {
        Ok(0)
    }
    fn pso_src(&mut self, _entry: &str, _src: &str) -> Result<PsoId> {
        Ok(0)
    }
    fn launch(&mut self, l: Launch) {
        self.log.push(format!(
            "launch {} nt {} p0 {}",
            l.name, self.cur.nt, self.cur.p0
        ));
    }
    fn write(&mut self, _to: BufRef, _bytes: &[u8]) -> Result<()> {
        Ok(())
    }
    fn commit(&mut self) {}
    fn barrier(&mut self) {}
    fn wait(&mut self, _ev: u8, _v: u64) {}
    fn signal(&mut self, _ev: u8, _v: u64) {}
    fn host(&mut self, _job: HostJob) -> Result<()> {
        Ok(())
    }
    fn regs(&mut self, _key: &'static str) -> &mut [u64; 6] {
        &mut self.regs
    }
    fn tap(&mut self, _b: &str, _l: i32, _r: BufRef, _n: usize, _rows: usize) -> Result<()> {
        Ok(())
    }
    fn seqs(&self) -> &[SeqRows] {
        if self.batching { &self.seqs } else { &[] }
    }
    fn focus(&mut self, i: Option<usize>) -> Result<()> {
        if !self.batching {
            return Err(konyok_core::Error::Internal(
                "focus on a single-sequence encoder".into(),
            ));
        }
        self.cur = match i {
            None => self.whole.clone(),
            Some(i) => {
                let s = &self.seqs[i];
                StepCx {
                    nt: s.rows.len(),
                    p0: s.pos0,
                    ..self.whole.clone()
                }
            }
        };
        self.log.push(format!("focus {i:?}"));
        Ok(())
    }
}

fn seq(rows: std::ops::Range<usize>, pos0: usize, slot: usize) -> SeqRows {
    SeqRows {
        rows,
        pos0,
        slot,
        shift: 0,
    }
}

/// A sequence-dependent emit: its launch reads the focused step.
fn attn(e: &mut dyn Encoder) -> Result<()> {
    e.launch(Launch {
        name: "attn".into(),
        pso: 0,
        bufs: smallvec![],
        writes: 0,
        params: smallvec![e.step().p0 as u64],
        grid: [1, e.step().nt as u32, 1],
        threads: 32,
    });
    Ok(())
}

#[test]
fn one_sequence_is_unfocused() {
    let mut e = Rec::new(false, vec![seq(0..3, 17, 0)]);
    per_seq(&mut e, &mut attn).unwrap();
    assert_eq!(e.log, ["launch attn nt 3 p0 17"]);
    let mut e = Rec::new(true, vec![seq(0..3, 17, 4)]);
    per_seq(&mut e, &mut attn).unwrap();
    assert_eq!(e.log, ["launch attn nt 3 p0 17"]);
}

#[test]
fn default_focus_refuses_a_second_sequence() {
    struct One(Rec);
    impl Encoder for One {
        fn step(&self) -> &StepCx {
            self.0.step()
        }
        fn pso(&mut self, e: &str) -> Result<PsoId> {
            self.0.pso(e)
        }
        fn pso_src(&mut self, e: &str, s: &str) -> Result<PsoId> {
            self.0.pso_src(e, s)
        }
        fn launch(&mut self, l: Launch) {
            self.0.launch(l)
        }
        fn write(&mut self, to: BufRef, b: &[u8]) -> Result<()> {
            self.0.write(to, b)
        }
        fn commit(&mut self) {}
        fn barrier(&mut self) {}
        fn wait(&mut self, _ev: u8, _v: u64) {}
        fn signal(&mut self, _ev: u8, _v: u64) {}
        fn host(&mut self, j: HostJob) -> Result<()> {
            self.0.host(j)
        }
        fn regs(&mut self, k: &'static str) -> &mut [u64; 6] {
            self.0.regs(k)
        }
        fn tap(&mut self, b: &str, l: i32, r: BufRef, n: usize, rows: usize) -> Result<()> {
            self.0.tap(b, l, r, n, rows)
        }
    }
    let mut e = One(Rec::new(false, vec![]));
    assert!(e.seqs().is_empty());
    e.focus(None).unwrap();
    e.focus(Some(0)).unwrap();
    assert!(e.focus(Some(1)).is_err());
}

#[test]
fn several_sequences_run_focused_in_row_order() {
    let mut e = Rec::new(
        true,
        vec![seq(0..1, 40, 2), seq(1..5, 7, 0), seq(5..6, 900, 1)],
    );
    assert_eq!(e.step().nt, 6);
    per_seq(&mut e, &mut attn).unwrap();
    assert_eq!(
        e.log,
        [
            "focus Some(0)",
            "launch attn nt 1 p0 40",
            "focus Some(1)",
            "launch attn nt 4 p0 7",
            "focus Some(2)",
            "launch attn nt 1 p0 900",
            "focus None"
        ]
    );
    assert_eq!(e.step().nt, 6, "unfocused again: the whole call");
}

#[test]
fn an_error_unfocuses() {
    let mut e = Rec::new(true, vec![seq(0..1, 0, 0), seq(1..2, 0, 1)]);
    let mut n = 0;
    let r = per_seq(&mut e, &mut |e: &mut dyn Encoder| {
        n += 1;
        if n == 2 {
            Err(konyok_core::Error::Internal("boom".into()))
        } else {
            attn(e)
        }
    });
    assert!(r.is_err());
    assert_eq!(e.log.last().map(String::as_str), Some("focus None"));
    assert_eq!(e.step().nt, 2);
}
