// SPDX-License-Identifier: Apache-2.0

//! BAT-04: `PlanModel` slots over one state pool ( §3–4). A host twin of
//! the device keeps a per-position state part and a fixed tail; it answers from the state it
//! reads back through the slot's view, so a wrong view, a lost move or a shared tail changes the
//! tokens. Every slot, interleaved with the others in a pool small enough to move and compact
//! regions, gives the tokens and the state bytes of its solo run; a single sequence never takes
//! the slot path.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_core::{Error, ErrorKind, Result};
use konyok_exec::plan::cx::PlanLoad;
use konyok_exec::plan::device::{CallDev, GEMV_T, Hint, RegEntry};
use konyok_exec::plan::opts::{CALL_ROWS, Opts};
use konyok_exec::plan::run::PlanModel;
use konyok_graph::{BAN_MAX, DeviceDecode, DeviceSampling, DraftSrc, NO_BAN, VerifyCall};
use konyok_ir::kernel::{BufId, BufRef, Encoder, Io, StepCx};
use konyok_ir::ty::SeqRows;
use konyok_plan::plan::{Decls, Plan};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Bytes per position of the twin's state part, bytes of its fixed tail.
const T: u64 = 4;
const F: u64 = 8;
const ST: BufId = BufId::State(0, 0);

fn decls() -> Decls {
    Decls {
        state: vec![(0, 0, T, F)],
        ..Decls::default()
    }
}

#[derive(Debug, Default)]
struct Count {
    run: usize,
    run_slot: usize,
    /// BAT-07: calls over several sequences, and the sequences they held.
    run_seqs: usize,
    seqs: usize,
    /// The next call writes the state of its rows, then reports a device error.
    fail: bool,
    /// Per call over several sequences: its sampling chain and its rows' first draws.
    picks: Vec<(Vec<Option<DeviceSampling>>, Vec<f32>)>,
    /// Per call over several sequences: whether it may round its products.
    fast: Vec<bool>,
}

/// The error a call reports when [`Count::fail`] is set (once).
fn outcome(count: &Mutex<Count>) -> Result<()> {
    if std::mem::take(&mut count.lock().unwrap().fail) {
        return Err(Error::Internal("command buffer failed".into()));
    }
    Ok(())
}

#[derive(Debug)]
struct Twin {
    mem: HashMap<BufId, Vec<u8>>,
    vocab: u64,
    /// The sequence's own rows end here; its fixed tail follows.
    ctx: usize,
    count: Arc<Mutex<Count>>,
}

impl Twin {
    fn new(vocab: usize, ctx: usize, count: Arc<Mutex<Count>>) -> Twin {
        Twin {
            mem: HashMap::new(),
            vocab: vocab as u64,
            ctx,
            count,
        }
    }
    fn i32s(&mut self, row0: usize, n: usize) -> Vec<i32> {
        self.bytes(BufRef {
            id: BufId::Io(Io::Tokens),
            off: 4 * row0 as u64,
            len: 4 * n as u64,
        })
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
    }
    /// The twin's model: row `r` writes its token at its position, the tail sums the tokens, and
    /// the chosen token hashes the whole state read back (positions `0..=p`) and the tail.
    fn call(&mut self, step: &StepCx, state: &dyn Fn(BufRef) -> Result<BufRef>) -> Result<()> {
        self.call_at(step, 0, state)
    }
    /// [`Twin::call`] over the call's rows `row0..row0 + step.nt` (one sequence of several).
    fn call_at(
        &mut self,
        step: &StepCx,
        row0: usize,
        state: &dyn Fn(BufRef) -> Result<BufRef>,
    ) -> Result<()> {
        let toks = self.i32s(row0, step.nt);
        let tail = state(BufRef {
            id: ST,
            off: self.ctx as u64 * T,
            len: F,
        })?;
        let mut chosen = Vec::new();
        for (r, &t) in toks.iter().enumerate() {
            let p = step.p0 + r;
            let at = state(BufRef {
                id: ST,
                off: p as u64 * T,
                len: T,
            })?;
            self.bytes(at).copy_from_slice(&(t as u32).to_le_bytes());
            let tb = self.bytes(tail);
            let sum = u64::from_le_bytes(tb[..8].try_into().unwrap()) + t as u64;
            tb.copy_from_slice(&sum.to_le_bytes());
            let rows = state(BufRef {
                id: ST,
                off: 0,
                len: (p as u64 + 1) * T,
            })?;
            let mut h = sum.wrapping_mul(0x9E37_79B9);
            for c in self.bytes(rows).as_chunks::<4>().0 {
                h = h
                    .wrapping_mul(31)
                    .wrapping_add(u64::from(u32::from_le_bytes(*c)));
            }
            if step.want.contains(&(r as u32)) {
                chosen.push((h % self.vocab) as i32);
            }
        }
        let b: Vec<u8> = chosen.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.bytes(BufRef {
            id: BufId::Io(Io::Chosen),
            off: 4 * row0 as u64,
            len: b.len() as u64,
        })
        .copy_from_slice(&b);
        Ok(())
    }
}

impl CallDev for Twin {
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        let v = self.mem.entry(b.id).or_default();
        let end = (b.off + b.len) as usize;
        if v.len() < end {
            v.resize(end, 0);
        }
        &mut v[b.off as usize..end]
    }
    fn run(
        &mut self,
        step: StepCx,
        _hist: &[u32],
        _emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.count.lock().unwrap().run += 1;
        self.call(&step, &|b| Ok(b))?;
        outcome(&self.count)
    }
    fn run_slot(
        &mut self,
        step: StepCx,
        _hist: &[u32],
        state: &dyn Fn(BufRef) -> Result<BufRef>,
        _emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.count.lock().unwrap().run_slot += 1;
        self.call(&step, state)?;
        outcome(&self.count)
    }
    fn batches(&self) -> bool {
        true
    }
    /// BAT-07: every sequence's rows of one call, each through its slot's view.
    fn run_seqs(
        &mut self,
        step: StepCx,
        seqs: &[SeqRows],
        hists: &[&[u32]],
        _hints: &[Hint],
        state: &dyn Fn(usize, BufRef) -> Result<BufRef>,
        _emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        assert_eq!(seqs.len(), hists.len());
        assert_eq!(step.class.seqs, konyok_ir::SeqBucket::Many);
        assert!(step.nt <= step.max_t, "rows the buffers do not hold");
        assert_eq!(step.nt, seqs.iter().map(|s| s.rows.len()).sum::<usize>());
        {
            let mut c = self.count.lock().unwrap();
            c.run_seqs += 1;
            c.seqs += seqs.len();
        }
        let draws = self
            .bytes(BufRef {
                id: BufId::Io(Io::Uniforms),
                off: 0,
                len: 8 * step.nt as u64,
            })
            .as_chunks::<8>()
            .0
            .iter()
            .map(|pair| f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]))
            .collect();
        let chains = (0..step.nt).map(|row| step.sampling.of(row)).collect();
        let pick = (chains, draws);
        self.count.lock().unwrap().picks.push(pick);
        self.count.lock().unwrap().fast.push(step.fast);
        for s in seqs {
            let nt = s.rows.len();
            let one = StepCx {
                nt,
                p0: s.pos0,
                want: (0..nt as u32).collect(),
                ..step.clone()
            };
            self.call_at(&one, s.rows.start, &|b| state(s.slot, b))?;
        }
        outcome(&self.count)
    }
}

fn model(count: &Arc<Mutex<Count>>) -> PlanModel {
    let rw = m3::row("ds-t4");
    let mut m = rw.model();
    let (vocab, ctx) = (m.n_vocab(), m.n_ctx());
    assert!(ctx >= 64 && m.chunk() >= 6, "{ctx} {}", m.chunk());
    m.set_state(&decls(), 1, ctx).unwrap();
    m.set_device(Box::new(Twin::new(vocab, ctx, count.clone())));
    m
}

/// One request's script: prompt chunks, then a stretch of `n`, then a truncate and a verify.
#[derive(Clone)]
struct Req {
    prompt: Vec<u32>,
    chunk: usize,
    n: usize,
}

/// The state of a sequence: tokens so far, and its export of `[0, pos)`.
#[derive(Debug, PartialEq)]
struct Out {
    toks: Vec<u32>,
    snap: konyok_graph::Snap,
}

/// Run phase `k` of `r` on the selected slot of `d`; `true` when the request is done.
fn phase(d: &mut dyn DeviceDecode, r: &Req, k: usize, toks: &mut Vec<u32>) -> bool {
    let chunks: Vec<&[u32]> = r.prompt.chunks(r.chunk).collect();
    if k < chunks.len() {
        let last = k + 1 == chunks.len();
        d.prefill(chunks[k], None, last, None, &[]).unwrap();
        if last {
            toks.push(d.chosen());
        }
        return false;
    }
    match k - chunks.len() {
        0 => {
            let s = d.stretch(*toks.last().unwrap(), r.n, &[]).unwrap();
            toks.extend(s);
            false
        }
        1 => {
            let p = d.pos() - 2;
            d.truncate(p);
            toks.truncate(toks.len() - 2);
            let v = d.verify(&[*toks.last().unwrap()], false, &[]).unwrap();
            toks.extend(v.chosen);
            false
        }
        _ => true,
    }
}

fn solo(r: &Req) -> Out {
    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = model(&count);
    let d: &mut dyn DeviceDecode = &mut m;
    let mut toks = Vec::new();
    let mut k = 0;
    while !phase(d, r, k, &mut toks) {
        k += 1;
    }
    let snap = d.export(0, d.pos()).unwrap();
    let c = count.lock().unwrap();
    assert!(c.run > 0 && c.run_slot == 0, "{c:?}");
    Out { toks, snap }
}

fn prompt(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (seed * 977 + i * 13) % 500).collect()
}

#[test]
fn slots_compute_their_solo_runs() {
    let reqs = [
        Req {
            prompt: prompt(1, 11),
            chunk: 4,
            n: 5,
        },
        Req {
            prompt: prompt(2, 6),
            chunk: 6,
            n: 9,
        },
        Req {
            prompt: prompt(3, 17),
            chunk: 5,
            n: 3,
        },
    ];
    let want: Vec<Out> = reqs.iter().map(solo).collect();

    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = model(&count);
    m.with_slots(3, 64, 4).unwrap();
    let ctx = m.n_ctx();
    m.set_state(&decls(), 1, ctx).unwrap();
    assert_eq!(m.pool().unwrap().cap(), 64);
    let d: &mut dyn DeviceDecode = &mut m;
    assert_eq!(d.slots(), 3);
    assert!(d.select(3).is_err());
    let mut toks = vec![Vec::new(); 3];
    let mut k = [0usize; 3];
    let mut done = [false; 3];
    let mut turn = 0;
    while done.iter().any(|d| !d) {
        for s in 0..3 {
            if done[s] || (s == 1 && turn == 0) {
                continue;
            }
            d.select(s).unwrap();
            done[s] = phase(d, &reqs[s], k[s], &mut toks[s]);
            k[s] += 1;
        }
        turn += 1;
    }
    for (s, w) in want.iter().enumerate() {
        d.select(s).unwrap();
        let got = Out {
            toks: toks[s].clone(),
            snap: d.export(0, d.pos()).unwrap(),
        };
        assert_eq!(&got, w, "slot {s}");
    }
    {
        let c = count.lock().unwrap();
        assert!(c.run == 0 && c.run_slot > 0, "{c:?}");
    }
    let pool = m.pool().unwrap();
    let regs: Vec<_> = (0..3).map(|s| pool.region(s).unwrap()).collect();
    for (s, r) in regs.iter().enumerate() {
        m.select(s).unwrap();
        assert_eq!(r.live, m.pos(), "slot {s}: live follows the sequence");
        assert!(r.len >= r.live && r.base % 4 == 0 && r.base + r.len <= 64);
    }
    for i in 0..3 {
        for j in i + 1..3 {
            let (a, b) = (regs[i], regs[j]);
            assert!(
                a.base + a.len <= b.base || b.base + b.len <= a.base,
                "{a:?} {b:?}"
            );
        }
    }
    let s0 = {
        m.select(0).unwrap();
        m.export(0, m.pos()).unwrap()
    };
    m.select(1).unwrap();
    m.truncate(0);
    let p = s0.hi;
    m.import(&s0, p).unwrap();
    assert_eq!(m.pos(), p);
    assert_eq!(m.export(0, p).unwrap(), s0);
    m.select(2).unwrap();
    let n = 64 - m.pos();
    assert!(n <= m.chunk(), "{n} rows in one call");
    assert!(m.prefill(&vec![1; n], None, false, None, &[]).is_err());
}

#[test]
fn slots_are_set_before_the_first_call() {
    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = model(&count);
    assert_eq!(m.slots(), 1);
    assert!(m.pool().is_none());
    assert!(m.with_slots(0, 64, 4).is_err());
    m.prefill(&[1, 2], None, true, None, &[]).unwrap();
    assert!(m.with_slots(2, 64, 4).is_err());
    let ctx = m.n_ctx();
    assert!(m.set_state(&decls(), 1, ctx).is_err());
}

/// BAT-07: one round of verifies: per slot its rows (the newest token, then drafts).
type Round = Vec<(usize, Vec<u32>, bool)>;

/// The rounds of [`verifies_batch_into_one_call`]: slot 2 sits out round 1; round 2 holds more
/// rows than one decode-sized call (3 + 3 + 3 > 2 each for three slots), so it splits.
fn rounds() -> Vec<Round> {
    vec![
        vec![
            (0, vec![7, 8], true),
            (1, vec![9], false),
            (2, vec![4, 5], true),
        ],
        vec![(1, vec![3, 1], true), (0, vec![2], false)],
        vec![
            (0, vec![1, 2, 3], true),
            (1, vec![4, 5, 6], true),
            (2, vec![7, 8, 9], false),
        ],
        vec![
            (2, vec![11], false),
            (0, vec![12], true),
            (1, vec![13], false),
        ],
    ]
}

/// Every slot's prompt, prefilled with its chosen token appended.
fn prefill_all(d: &mut dyn DeviceDecode, prompts: &[Vec<u32>]) {
    for (s, p) in prompts.iter().enumerate() {
        d.select(s).unwrap();
        d.prefill(p, None, true, None, &[]).unwrap();
    }
}

#[test]
fn verifies_batch_into_one_call() {
    let prompts: Vec<Vec<u32>> = (0..3).map(|s| prompt(s + 5, 5 + 3 * s as usize)).collect();
    let mut want: Vec<(Vec<Vec<u32>>, konyok_graph::Snap)> = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        let count = Arc::new(Mutex::new(Count::default()));
        let mut m = model(&count);
        m.prefill(p, None, true, None, &[]).unwrap();
        let mut got = Vec::new();
        for r in rounds() {
            for (slot, toks, drafts) in r {
                if slot == s {
                    got.push(m.verify(&toks, drafts, &[]).unwrap().chosen);
                }
            }
        }
        let snap = m.export(0, m.pos()).unwrap();
        want.push((got, snap));
    }

    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = model(&count);
    m.with_slots(3, 96, 4).unwrap();
    let ctx = m.n_ctx();
    m.set_state(&decls(), 1, ctx).unwrap();
    prefill_all(&mut m, &prompts);
    let mut got: Vec<Vec<Vec<u32>>> = vec![Vec::new(); 3];
    for r in rounds() {
        let calls: Vec<VerifyCall<'_>> = r
            .iter()
            .map(|(slot, toks, drafts)| VerifyCall {
                slot: *slot,
                toks,
                drafts: *drafts,
                uni: &[],
                fast: false,
                logits: false,
            })
            .collect();
        let out = m.verify_many(&calls).unwrap();
        assert_eq!(out.len(), calls.len());
        for (c, v) in calls.iter().zip(out) {
            assert_eq!(v.chosen.len(), c.toks.len());
            assert_eq!(v.kept.len(), if c.drafts { c.toks.len() - 1 } else { 0 });
            got[c.slot].push(v.chosen);
        }
    }
    for (s, (w, snap)) in want.iter().enumerate() {
        assert_eq!(&got[s], w, "slot {s}");
        m.select(s).unwrap();
        assert_eq!(&m.export(0, m.pos()).unwrap(), snap, "slot {s}");
    }
    let c = count.lock().unwrap();
    assert_eq!((c.run_seqs, c.seqs), (4, 3 + 2 + 2 + 3), "{c:?}");
    assert_eq!(c.run, 0, "{c:?}");
}

/// A call may round its products only when every request of it takes that and the model is not set
/// to be exact.
#[test]
fn one_exact_request_makes_the_call_exact() {
    let count = Arc::new(Mutex::new(Count::default()));
    let mut model = slot_model(3, &count);
    let prompts: Vec<Vec<u32>> = (0..3).map(|slot| prompt(slot, 5)).collect();
    prefill_all(&mut model, &prompts);
    let token: &[u32] = &[5];
    for (exact, wants) in [
        (false, [true; 3]),
        (false, [true, false, true]),
        (false, [false; 3]),
        (true, [true; 3]),
    ] {
        model.set_exact(exact);
        let calls = [0, 1, 2].map(|slot| VerifyCall {
            slot,
            toks: token,
            fast: wants[slot],
            ..VerifyCall::default()
        });
        model.verify_many(&calls).unwrap();
    }
    assert_eq!(count.lock().unwrap().fast, [true, false, false, false]);
}

/// A slot that wants its logits takes part in the call of the others whatever chain it sampled
/// with before: its row draws nothing, and the call bans no tokens.
#[test]
fn a_slot_that_wants_its_logits_leaves_its_chain() {
    let count = Arc::new(Mutex::new(Count::default()));
    let mut model = m3::row("q38-t8").model();
    let (vocab, ctx) = (model.n_vocab(), model.n_ctx());
    model.set_device(Box::new(Twin::new(vocab, ctx, count.clone())));
    model.with_slots(3, 3 * ctx, 4).unwrap();
    model.set_state(&decls(), 1, ctx).unwrap();
    let warm = DeviceSampling {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        ban: [NO_BAN; BAN_MAX],
    };
    let mut banning = warm;
    banning.ban[0] = 7;
    for (slot, sampling) in [None, Some(warm), Some(banning)].into_iter().enumerate() {
        model.select(slot).unwrap();
        let start = prompt(slot as u32, 5);
        model.prefill(&start, None, true, sampling, &[]).unwrap();
    }
    let token: &[u32] = &[5];
    let draws: &[f32] = &[0.25, 0.0];
    let calls = [0, 1, 2].map(|slot| VerifyCall {
        slot,
        toks: token,
        uni: if slot == 1 { draws } else { &[] },
        logits: slot == 2,
        ..VerifyCall::default()
    });
    let out = model.verify_many(&calls).unwrap();
    let held: Vec<bool> = out.iter().map(|row| !row.logits.is_empty()).collect();
    assert_eq!(held, [false, false, true]);
    assert_eq!(out[2].logits.len(), model.n_vocab());
    let count = count.lock().unwrap();
    assert_eq!((count.run_seqs, count.seqs), (1, 3), "{count:?}");
    let chains = vec![None, None, Some(warm)];
    assert_eq!(count.picks, [(chains, vec![0.0, 0.0, 0.25])]);
}

/// `request` on the selected sequence as the scheduler starts it on a free slot: rewind to
/// nothing, prefill, decode; its tokens and its state.
fn serve(d: &mut dyn DeviceDecode, request: &[u32]) -> Out {
    d.truncate(0);
    d.prefill(request, None, true, None, &[]).unwrap();
    let first = d.chosen();
    let mut tokens = vec![first];
    tokens.extend(d.stretch(first, 4, &[]).unwrap());
    Out {
        toks: tokens,
        snap: d.export(0, d.pos()).unwrap(),
    }
}

/// A model with `slots` slots of the twin's state (`1`: a single sequence, no pool).
fn slot_model(slots: usize, count: &Arc<Mutex<Count>>) -> PlanModel {
    let mut m = model(count);
    if slots > 1 {
        m.with_slots(slots, 96, 4).unwrap();
        let ctx = m.n_ctx();
        m.set_state(&decls(), 1, ctx).unwrap();
    }
    m
}

#[test]
fn a_failed_first_call_leaves_nothing_to_the_next_request() {
    let (lost, next) = (prompt(11, 5), prompt(12, 6));
    let want = serve(&mut model(&Arc::default()), &next);
    for slots in [1, 2] {
        let count = Arc::new(Mutex::new(Count::default()));
        let mut m = slot_model(slots, &count);
        m.select(slots - 1).unwrap();
        count.lock().unwrap().fail = true;
        assert!(m.prefill(&lost, None, true, None, &[]).is_err());
        assert_eq!(m.pos(), 0, "{slots} slots");
        assert_eq!(serve(&mut m, &next), want, "{slots} slots");
    }
}

#[test]
fn a_failed_later_call_leaves_nothing_to_the_next_request() {
    let (lost, next) = (prompt(13, 5), prompt(14, 6));
    let want = serve(&mut model(&Arc::default()), &next);
    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = slot_model(2, &count);
    m.prefill(&lost, None, true, None, &[]).unwrap();
    count.lock().unwrap().fail = true;
    assert!(m.stretch(m.chosen(), 1, &[]).is_err());
    assert_eq!(m.pos(), 0, "no position resumes on a half-written state");
    assert_eq!(serve(&mut m, &next), want);
}

#[test]
fn a_failed_shared_call_clears_its_slots_only() {
    let next = prompt(15, 6);
    let want = serve(&mut model(&Arc::default()), &next);
    let prompts: Vec<Vec<u32>> = (0..3).map(|s| prompt(s + 16, 5)).collect();
    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = slot_model(3, &count);
    prefill_all(&mut m, &prompts);
    m.select(2).unwrap();
    let kept = m.export(0, m.pos()).unwrap();
    count.lock().unwrap().fail = true;
    let (row, greedy): (&[u32], &[f32]) = (&[7], &[]);
    let calls = [0, 1].map(|slot| VerifyCall {
        slot,
        toks: row,
        drafts: false,
        uni: greedy,
        fast: false,
        logits: false,
    });
    assert!(m.verify_many(&calls).is_err());
    assert_eq!(count.lock().unwrap().run_seqs, 1);
    m.select(2).unwrap();
    assert_eq!(
        m.export(0, m.pos()).unwrap(),
        kept,
        "the slot outside the call"
    );
    for slot in [0, 1] {
        m.select(slot).unwrap();
        assert_eq!(m.pos(), 0, "slot {slot}");
        assert_eq!(serve(&mut m, &next), want, "slot {slot}");
    }
}

/// Greedy runs of `slots` slots of fixture row `row`, planned for calls of `rows` rows, are the solo
/// runs; every step after the first, which plans the decode calls, takes `calls` calls of several
/// slots.
fn slots_decode_in(row: &str, slots: usize, rows: usize, calls: usize) {
    let fresh = |count: &Arc<Mutex<Count>>| {
        let mut fixture = m3::row(row);
        fixture.max_t = fixture.max_t.max(rows);
        let mut m = fixture.model();
        m.set_call_rows(rows);
        let (vocab, ctx) = (m.n_vocab(), m.n_ctx());
        m.set_state(&decls(), 1, ctx).unwrap();
        m.set_device(Box::new(Twin::new(vocab, ctx, count.clone())));
        m
    };
    let prompts: Vec<Vec<u32>> = (0..slots as u32).map(|slot| prompt(slot + 1, 5)).collect();
    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = fresh(&count);
    m.with_slots(slots, slots * 16, 4).unwrap();
    let ctx = m.n_ctx();
    m.set_state(&decls(), 1, ctx).unwrap();
    let mut got = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate() {
        m.select(slot).unwrap();
        m.prefill(prompt, None, true, None, &[]).unwrap();
        got.push(vec![m.chosen()]);
    }
    let steps = 4;
    let greedy: &[f32] = &[];
    for step in 0..=steps {
        if step == 1 {
            let mut count = count.lock().unwrap();
            (count.run_seqs, count.seqs) = (0, 0);
        }
        let last: Vec<[u32; 1]> = got.iter().map(|run| [*run.last().unwrap()]).collect();
        let calls: Vec<VerifyCall<'_>> = last
            .iter()
            .enumerate()
            .map(|(slot, token)| VerifyCall {
                slot,
                toks: token,
                drafts: false,
                uni: greedy,
                fast: false,
                logits: false,
            })
            .collect();
        for (run, step) in got.iter_mut().zip(m.verify_many(&calls).unwrap()) {
            run.extend(step.chosen);
        }
    }
    {
        let c = count.lock().unwrap();
        assert_eq!(
            (c.run_seqs, c.seqs),
            (steps * calls, steps * slots),
            "{c:?}"
        );
        assert_eq!(c.run_slot, slots, "the prompts: {c:?}");
    }
    values_hold_rows(&m, slots / calls);
    logits_hold_a_decode_call(&m, rows);
    for (prompt, run) in prompts.iter().zip(&got) {
        let mut alone = fresh(&Arc::default());
        alone.prefill(prompt, None, true, None, &[]).unwrap();
        let mut want = vec![alone.chosen()];
        want.extend(alone.stretch(want[0], steps + 1, &[]).unwrap());
        assert_eq!(run, &want);
    }
}

/// Every value of the plans for calls of several sequences has room for `rows` rows.
fn values_hold_rows(model: &PlanModel, rows: usize) {
    let shared = |plan: &&konyok_plan::plan::Plan| plan.class.seqs == konyok_ir::SeqBucket::Many;
    let mut seen = 0;
    for plan in model.plans().iter().filter(shared) {
        for &(value, part, name, row) in &plan.decl.hints {
            let place = plan.arena.slot[value as usize][usize::from(part)];
            if place == u32::MAX {
                continue;
            }
            let held = plan.arena.bytes[place as usize];
            assert!(
                held >= row * rows as u64,
                "{name}: {held} bytes for {rows} rows of {row}"
            );
            seen += 1;
        }
    }
    assert!(seen > 0, "no value in a plan for several sequences");
}

/// The logits have room for `rows` rows, those of a decode call, however long a prompt's call is.
fn logits_hold_a_decode_call(model: &PlanModel, rows: usize) {
    let mut seen = 0;
    for plan in model.plans() {
        for &(value, part, name, _) in &plan.decl.hints {
            let most = if name == "logits" { rows } else { 4096 };
            let held = plan.decl.rows_of(value, part, 4096);
            assert_eq!(held, most as u64, "{name}");
            seen += usize::from(name == "logits");
        }
    }
    assert!(seen > 0, "no plan writes logits");
}

/// As many slots as a decode call has rows ([`GEMV_T`]) decode in one call, step after step.
#[test]
fn eight_slots_decode_in_one_call() {
    slots_decode_in("ds-t4", GEMV_T, GEMV_T, 1);
}

/// A family whose kernels take wide calls decodes 16 and 32 slots in one call when it is planned for
/// them, and in calls of eight when it is not.
#[test]
fn wide_calls_hold_every_slot() {
    slots_decode_in("q4-t8", 2 * GEMV_T, CALL_ROWS, 1);
    slots_decode_in("q4-t8", CALL_ROWS, CALL_ROWS, 1);
    slots_decode_in("q4-t8", 2 * GEMV_T, GEMV_T, 2);
}

/// A family without such kernels keeps calls of eight whatever it is planned for.
#[test]
fn other_families_keep_calls_of_eight() {
    slots_decode_in("ds-t4", 2 * GEMV_T, CALL_ROWS, 2);
}

/// Slots share a call whatever they sample with; the rows of one chain are neighbours.
#[test]
fn every_sampling_chain_joins_the_call() {
    let chain = DeviceSampling {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.0,
        ban: [NO_BAN; BAN_MAX],
    };
    let mut banned = DeviceSampling {
        temperature: 0.0,
        ..chain
    };
    banned.ban[0] = 3;
    let samplings = [None, Some(chain), None, Some(banned)];
    let (token, draws): (&[u32], &[f32]) = (&[5], &[0.25, 0.5]);
    let round = |row: &str, drafts: bool| {
        let count = Arc::new(Mutex::new(Count::default()));
        let mut m = m3::row(row).model();
        let (vocab, ctx) = (m.n_vocab(), m.n_ctx());
        m.set_device(Box::new(Twin::new(vocab, ctx, count.clone())));
        m.with_slots(4, 4 * ctx, 4).unwrap();
        m.set_state(&decls(), 1, ctx).unwrap();
        for (slot, sampling) in samplings.iter().enumerate() {
            m.select(slot).unwrap();
            m.prefill(&[1, 2], None, true, *sampling, draws).unwrap();
        }
        let calls: Vec<VerifyCall<'_>> = (0..4)
            .map(|slot| VerifyCall {
                slot,
                toks: token,
                drafts,
                uni: draws,
                fast: false,
                logits: false,
            })
            .collect();
        m.verify_many(&calls).unwrap();
        std::mem::take(&mut count.lock().unwrap().picks)
    };
    let chains = vec![None, None, Some(chain), Some(banned)];
    for row in ["q38-t8", "ds-t4"] {
        for drafts in [false, true] {
            assert_eq!(
                round(row, drafts),
                [(chains.clone(), vec![0.25; 4])],
                "{row}"
            );
        }
    }
}

#[test]
fn one_sequence_verifies_alone() {
    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = model(&count);
    m.prefill(&prompt(9, 6), None, true, None, &[]).unwrap();
    let calls = [VerifyCall {
        slot: 0,
        toks: &[1, 2],
        drafts: true,
        uni: &[],
        fast: false,
        logits: false,
    }];
    m.verify_many(&calls).unwrap();
    let c = count.lock().unwrap();
    assert!(c.run_seqs == 0 && c.run_slot == 0 && c.run == 2, "{c:?}");
}

/// BAT-07: MTP drafts read the trunk rows of the slot's last forward: none yet is refused before
/// anything runs, alone or on a pool (the head's state rides in every slot, `state::PART_STATE`).
#[test]
fn mtp_drafts_follow_their_forward() {
    let rw = m3::row("q38-t8");
    let count = Arc::new(Mutex::new(Count::default()));
    let mut m = rw.model();
    let (vocab, ctx) = (m.n_vocab(), m.n_ctx());
    m.set_device(Box::new(Twin::new(vocab, ctx, count.clone())));
    let e = m.draft(DraftSrc::Mtp, 1, 3).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}");
    assert_eq!(m.draft(DraftSrc::Mtp, 1, 0).unwrap().0, Vec::<u32>::new());
    m.with_slots(2, 2 * ctx, 4).unwrap();
    let e = m.draft(DraftSrc::Mtp, 1, 3).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}");
    let mut d = m3::row("ds-t4").model();
    let e = d.draft(DraftSrc::Mtp, 1, 3).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Unsupported, "{e}");
    assert_eq!(count.lock().unwrap().run, 0);
}

/// BAT-04/07: the load path plans the decode and prefill classes, sets the sequence's state
/// parts from what the kernels declared, and with `slots > 1` keeps the slots in one pool.
#[test]
fn load_sets_state_and_slots() {
    let rw = m3::row("ds-t4");
    let o = |slots: usize| Opts {
        n_ctx: rw.max_ctx,
        ubatch: rw.max_t,
        slots,
        pool_ctx: 3 * rw.max_ctx,
        ..Opts::default()
    };
    let one = PlanModel::load(rw.r.clone(), rw.src.clone(), o(1)).unwrap();
    assert_eq!(one.slots(), 1);
    assert!(one.pool().is_none());
    let parts = one.seq().parts().to_vec();
    assert!(!parts.is_empty(), "the kernels declare state");
    let b1 = one.state_buffers();
    assert_eq!(b1.len(), parts.len());
    for (&(s, p, t, f), &(s2, p2, n)) in parts.iter().zip(&b1) {
        assert_eq!((s, p, n), (s2, p2, rw.max_ctx as u64 * t + f));
    }
    let three = PlanModel::load(rw.r.clone(), rw.src.clone(), o(3)).unwrap();
    assert_eq!(three.slots(), 3);
    let pool = three.pool().unwrap();
    assert_eq!((pool.cap(), pool.slots()), (3 * rw.max_ctx, 3));
    assert_eq!(three.seq().parts(), &parts[..]);
    let six = PlanModel::load(rw.r.clone(), rw.src.clone(), o(6)).unwrap();
    assert_eq!(six.pool().unwrap().cap(), pool.cap());
    let (of_three, of_six) = (three.state_buffers(), six.state_buffers());
    let mut shared = 0;
    for (&(_, _, t, f), (&(_, _, bytes), &(_, _, more))) in
        parts.iter().zip(of_three.iter().zip(&of_six))
    {
        let rows = pool.cap() as u64 * t;
        if f > 0 && more == bytes {
            assert!(bytes - rows > 2 * f && bytes - rows < 3 * f);
            shared += 1;
        } else {
            assert_eq!((bytes, more), (rows + 3 * f, rows + 6 * f));
        }
    }
    assert!(shared > 0, "the pooled rows of the slots are one tail");
}

/// What [`Queue`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Tally {
    /// Calls encoded and held, started, dropped unrun; calls encoded and run at once.
    held: usize,
    started: usize,
    dropped: usize,
    direct: usize,
    /// The next call that runs fails.
    fail: bool,
    /// The device takes no plan for the next call.
    unprepared: bool,
    /// Calls that ask for the device's results while they encode.
    island: bool,
}

/// A call as its command stream keeps it: per sequence its rows and the places of its state (rows,
/// tail), resolved when it was encoded.
#[derive(Debug)]
struct Stream {
    step: StepCx,
    seqs: Vec<(SeqRows, u64, u64)>,
    regs: Vec<RegEntry>,
}

/// [`Twin`] behind a command queue: a held call takes its places when it is encoded, and computes
/// when it is waited for, from the inputs that are in the buffers then.
#[derive(Debug)]
struct Queue {
    twin: Twin,
    hold: bool,
    held: Option<Stream>,
    running: Option<Stream>,
    regs: Vec<RegEntry>,
    tally: Arc<Mutex<Tally>>,
}

impl Queue {
    /// The error of a call when [`Tally::fail`] is set (once).
    fn fault(&mut self) -> Result<()> {
        if std::mem::take(&mut self.tally.lock().unwrap().fail) {
            return Err(Error::Internal("lost device".into()));
        }
        Ok(())
    }
    fn compute(&mut self, stream: &Stream) -> Result<()> {
        let tail = self.twin.ctx as u64 * T;
        for (seq, rows, end) in &stream.seqs {
            let count = seq.rows.len();
            let one = StepCx {
                nt: count,
                p0: seq.pos0,
                want: (0..count as u32).collect(),
                ..stream.step.clone()
            };
            self.twin.call_at(&one, seq.rows.start, &|b| {
                let off = if b.off == tail { *end } else { rows + b.off };
                Ok(BufRef { off, ..b })
            })?;
        }
        Ok(())
    }
}

impl CallDev for Queue {
    fn wants_plans(&self) -> bool {
        true
    }
    fn prepare(&mut self, _part: usize, _plan: &Plan, _load: &PlanLoad) -> Result<()> {
        if std::mem::take(&mut self.tally.lock().unwrap().unprepared) {
            return Err(Error::Internal("no plan".into()));
        }
        Ok(())
    }
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        assert!(self.running.is_none(), "the host reads a running call");
        self.twin.bytes(b)
    }
    fn run(
        &mut self,
        step: StepCx,
        hist: &[u32],
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.ahead_drop();
        self.twin.run(step, hist, emit)
    }
    fn run_slot(
        &mut self,
        step: StepCx,
        hist: &[u32],
        state: &dyn Fn(BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.ahead_drop();
        self.twin.run_slot(step, hist, state, emit)
    }
    fn batches(&self) -> bool {
        true
    }
    fn put_regs(&mut self, regs: Vec<RegEntry>) {
        self.regs = regs;
    }
    fn take_regs(&mut self) -> Vec<RegEntry> {
        std::mem::take(&mut self.regs)
    }
    fn run_seqs(
        &mut self,
        step: StepCx,
        seqs: &[SeqRows],
        hists: &[&[u32]],
        _hints: &[Hint],
        state: &dyn Fn(usize, BufRef) -> Result<BufRef>,
        _emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.ahead_drop();
        let hold = std::mem::take(&mut self.hold);
        for (seq, hist) in seqs.iter().zip(hists) {
            assert_eq!(hist.len(), seq.pos0 + seq.rows.len());
        }
        let mut places = Vec::new();
        for seq in seqs {
            let tail = BufRef {
                id: ST,
                off: self.twin.ctx as u64 * T,
                len: F,
            };
            let rows = BufRef {
                off: 0,
                len: T,
                ..tail
            };
            places.push((
                seq.clone(),
                state(seq.slot, rows)?.off,
                state(seq.slot, tail)?.off,
            ));
        }
        let turn = |slot| {
            let before = self.regs.iter().find(|entry| entry.0 == slot);
            before.map_or(1, |entry| entry.2[0] + 1)
        };
        let one = seqs.len() == 1;
        let regs = seqs
            .iter()
            .map(|seq| (!one).then_some(seq.slot))
            .map(|slot| (slot, "turn", [turn(slot); 6]))
            .collect();
        let stream = Stream {
            step,
            seqs: places,
            regs,
        };
        if !hold {
            self.tally.lock().unwrap().direct += 1;
            self.fault()?;
            self.compute(&stream)?;
            self.regs = stream.regs;
            return Ok(());
        }
        let mut tally = self.tally.lock().unwrap();
        if !tally.island {
            tally.held += 1;
            self.held = Some(stream);
        }
        Ok(())
    }
    fn hold_next(&mut self) -> bool {
        self.hold = true;
        true
    }
    fn held(&self) -> bool {
        self.held.is_some()
    }
    fn ahead_commit(&mut self) -> Result<Vec<RegEntry>> {
        assert!(self.running.is_none(), "two running calls");
        let stream = self.held.take().unwrap();
        let regs = stream.regs.clone();
        self.tally.lock().unwrap().started += 1;
        self.running = Some(stream);
        Ok(regs)
    }
    fn ahead_drop(&mut self) {
        if self.held.take().is_some() {
            self.tally.lock().unwrap().dropped += 1;
        }
    }
    fn wait(&mut self) -> Result<()> {
        let Some(stream) = self.running.take() else {
            return Ok(());
        };
        self.fault()?;
        self.compute(&stream)
    }
}

/// Three slots with their prompts on a [`Queue`], and the last token of each.
struct Lane {
    model: PlanModel,
    tally: Arc<Mutex<Tally>>,
    runs: Vec<Vec<u32>>,
    /// The next steps may round.
    fast: bool,
}

impl Lane {
    /// Regions of whole multiples of `align` positions.
    fn new(ahead: bool, align: usize) -> Lane {
        let tally = Arc::new(Mutex::new(Tally::default()));
        let mut model = model(&Arc::default());
        let context = model.n_ctx();
        let twin = Twin::new(model.n_vocab(), context, Arc::default());
        model.set_device(Box::new(Queue {
            twin,
            hold: false,
            held: None,
            running: None,
            regs: Vec::new(),
            tally: tally.clone(),
        }));
        model.with_slots(3, 3 * 32, align).unwrap();
        model.set_state(&decls(), 1, context).unwrap();
        model.set_encode_ahead(ahead);
        let mut lane = Lane {
            model,
            tally,
            runs: vec![Vec::new(); 3],
            fast: false,
        };
        for slot in 0..3 {
            lane.start(slot, &prompt(slot as u32 + 1, 5 + slot));
        }
        lane
    }
    fn start(&mut self, slot: usize, prompt: &[u32]) {
        self.model.select(slot).unwrap();
        self.model.prefill(prompt, None, true, None, &[]).unwrap();
        self.runs[slot].push(self.model.chosen());
    }
    /// One step of `slots`.
    fn step(&mut self, slots: &[usize]) -> Result<()> {
        let greedy: &[f32] = &[];
        let last: Vec<Vec<u32>> = slots
            .iter()
            .map(|&slot| self.runs[slot][self.runs[slot].len() - 1..].to_vec())
            .collect();
        let calls: Vec<VerifyCall<'_>> = slots
            .iter()
            .zip(&last)
            .map(|(&slot, token)| VerifyCall {
                slot,
                toks: token,
                drafts: false,
                uni: greedy,
                fast: self.fast,
                logits: false,
            })
            .collect();
        let steps = self.model.verify_many(&calls)?;
        for (&slot, step) in slots.iter().zip(steps) {
            self.runs[slot].extend(step.chosen);
        }
        Ok(())
    }
    fn feed_again(&mut self, slot: usize) {
        self.model.select(slot).unwrap();
        assert_eq!(self.model.pos(), 0, "slot {slot}");
        let mut fed = prompt(slot as u32 + 1, 5 + slot);
        let (last, before) = self.runs[slot].split_last().unwrap();
        fed.extend_from_slice(before);
        self.model.prefill(&fed, None, true, None, &[]).unwrap();
        assert_eq!(self.model.chosen(), *last, "slot {slot}");
    }
    /// Rewinds `slot` by one position.
    fn rewind(&mut self, slot: usize) {
        self.model.select(slot).unwrap();
        self.model.truncate(self.model.pos() - 1);
        self.runs[slot].pop();
    }
    fn tally(&self) -> Tally {
        *self.tally.lock().unwrap()
    }
    /// The slots' tokens and state.
    fn outcome(mut self) -> Vec<Out> {
        (0..3)
            .map(|slot| {
                self.model.select(slot).unwrap();
                Out {
                    toks: self.runs[slot].clone(),
                    snap: self.model.export(0, self.model.pos()).unwrap(),
                }
            })
            .collect()
    }
}

/// `script` with and without encode-ahead leaves the same tokens and state; the tally with it.
fn same_either_way(script: &dyn Fn(&mut Lane)) -> Tally {
    same_with_regions(32, script)
}

fn same_with_regions(align: usize, script: &dyn Fn(&mut Lane)) -> Tally {
    let [plain, ahead] = [false, true].map(|enabled| {
        let mut lane = Lane::new(enabled, align);
        script(&mut lane);
        (lane.tally(), lane.outcome())
    });
    assert_eq!((plain.0.held, plain.0.started), (0, 0), "off");
    assert_eq!(plain.1, ahead.1);
    ahead.0
}

/// Steps of the same slots: each held call is started, only the first is encoded on demand.
#[test]
fn a_predicted_step_starts_as_encoded() {
    let tally = same_either_way(&|lane| {
        for _ in 0..6 {
            lane.step(&[0, 1, 2]).unwrap();
        }
    });
    let want = Tally {
        held: 7,
        started: 6,
        ..Tally::default()
    };
    assert_eq!(tally, want);
}

/// Regions that grow and move under the steps: the step that needs it is encoded after the move.
#[test]
fn a_growing_region_is_not_predicted() {
    let tally = same_with_regions(4, &|lane| {
        for _ in 0..12 {
            lane.step(&[0, 1, 2]).unwrap();
        }
    });
    assert_eq!((tally.started, tally.dropped, tally.direct), (12, 0, 0));
}

/// A rewound slot, a new prompt, slots that leave or return, an exact step after fast ones: the held call is dropped.
#[test]
fn a_wrong_prediction_is_dropped() {
    let rewound = same_either_way(&|lane| {
        lane.step(&[0, 1, 2]).unwrap();
        lane.step(&[0, 1, 2]).unwrap();
        lane.rewind(1);
        lane.step(&[0, 1, 2]).unwrap();
    });
    assert_eq!(
        (rewound.started, rewound.dropped, rewound.direct),
        (3, 1, 0)
    );
    let left = same_either_way(&|lane| {
        lane.step(&[0, 1, 2]).unwrap();
        lane.step(&[0, 2]).unwrap();
        lane.step(&[0, 2]).unwrap();
        lane.step(&[0, 1, 2]).unwrap();
    });
    assert_eq!((left.started, left.dropped, left.direct), (4, 2, 0));
    let prompted = same_either_way(&|lane| {
        lane.step(&[0, 1]).unwrap();
        lane.start(2, &prompt(9, 3));
        lane.step(&[0, 1]).unwrap();
    });
    assert_eq!((prompted.started, prompted.dropped), (2, 1));
    let exact = same_either_way(&|lane| {
        lane.fast = true;
        lane.step(&[0, 1, 2]).unwrap();
        lane.step(&[0, 1, 2]).unwrap();
        lane.fast = false;
        lane.step(&[0, 1, 2]).unwrap();
    });
    assert_eq!((exact.started, exact.dropped), (3, 1));
}

/// A failed call leaves nothing held and empties its slots; fed again, they go on with the same
/// tokens.
#[test]
fn an_error_drops_the_held_call() {
    let tally = same_either_way(&|lane| {
        lane.step(&[0, 1, 2]).unwrap();
        lane.tally.lock().unwrap().fail = true;
        assert!(lane.step(&[0, 1, 2]).is_err());
        for slot in 0..3 {
            lane.feed_again(slot);
        }
        lane.step(&[0, 1, 2]).unwrap();
        lane.step(&[0, 1, 2]).unwrap();
    });
    assert_eq!((tally.started, tally.dropped, tally.direct), (4, 1, 0));
}

/// A prompt that packs the pool moves the regions a call is held for, then the device takes no
/// plan for it: the held call is dropped, and its slots' next step is encoded for the new places.
#[test]
fn a_failed_prepare_after_a_move_starts_no_held_call() {
    let tally = same_with_regions(4, &|lane| {
        for slot in [1, 2] {
            lane.start(slot, &prompt(slot as u32 + 4, 18));
        }
        lane.step(&[1, 2]).unwrap();
        let regions = |lane: &mut Lane| {
            [1, 2].map(|slot| {
                lane.model.select(slot).unwrap();
                lane.model.seq().view().base
            })
        };
        let before = regions(lane);
        let held = lane.model.holds_step();
        assert_eq!(held, lane.tally().held > 0, "a held step");
        lane.model.select(0).unwrap();
        lane.tally.lock().unwrap().unprepared = true;
        let ran = lane.model.prefill(&prompt(9, 26), None, true, None, &[]);
        assert!(ran.is_err(), "the prompt ran");
        let after = regions(lane);
        assert!(
            before.iter().zip(&after).all(|(b, a)| b != a),
            "a region stayed"
        );
        lane.step(&[1, 2]).unwrap();
        lane.step(&[1, 2]).unwrap();
        lane.feed_again(0);
    });
    assert_eq!((tally.started, tally.dropped, tally.direct), (3, 1, 0));
}

/// A call that needs the device's results while it encodes runs at once, and is tried once.
#[test]
fn a_call_that_cannot_be_held_runs_at_once() {
    let tally = same_either_way(&|lane| {
        lane.tally.lock().unwrap().island = true;
        for _ in 0..3 {
            lane.step(&[0, 1, 2]).unwrap();
        }
    });
    assert_eq!((tally.held, tally.started, tally.direct), (0, 0, 3));
}

/// A loaded model of `slots` slots with `context` positions each, prefill calls of `rows` rows and
/// the default pool, on a [`Twin`] whose one state part is `state`.
fn loaded(name: &str, slots: usize, context: usize, rows: usize, state: u32) -> PlanModel {
    let row = m3::row(name);
    let opts = Opts {
        n_ctx: context,
        ubatch: rows,
        slots,
        pool_ctx: slots * context,
        mtp: true,
        ..Opts::default()
    };
    let mut model = PlanModel::load(row.r.clone(), row.src.clone(), opts).unwrap();
    let parts = Decls {
        state: vec![(0, 0, T, F), (state, 0, T, F)],
        ..Decls::default()
    };
    model.set_state(&parts, 1, context).unwrap();
    let vocabulary = model.n_vocab();
    model.set_device(Box::new(Twin::new(vocabulary, context, Arc::default())));
    model
}

/// The default pool (`slots * n_ctx`) holds every slot at its full context, whatever `n_ctx`.
#[test]
fn every_slot_reaches_its_context() {
    for context in [512, 300] {
        let mut model = loaded("ds-t4", 2, context, 64, 1);
        for slot in 0..2 {
            model.select(slot).unwrap();
            for chunk in prompt(slot as u32 + 1, context).chunks(64) {
                let ran = model.prefill(chunk, None, false, None, &[]);
                let at = model.pos();
                assert!(
                    ran.is_ok(),
                    "context {context}, slot {slot} at {at}: {ran:?}"
                );
            }
        }
    }
}

/// A model that does not draft holds no state of the head in its file, and its trunk runs no pass
/// that keeps rows for it.
#[test]
fn a_model_that_does_not_draft_loads_no_head() {
    let row = m3::row("q4-t8");
    let [without, with] = [false, true].map(|mtp| {
        let opts = Opts {
            n_ctx: 512,
            ubatch: 64,
            mtp,
            ..Opts::default()
        };
        PlanModel::load(row.r.clone(), row.src.clone(), opts).unwrap()
    });
    let of_head = |model: &PlanModel| {
        let states = model.state_buffers();
        let head = konyok_exec::plan::state::PART_STATE;
        states.iter().filter(|state| state.0 >= head).count()
    };
    assert!(of_head(&with) > 0);
    assert_eq!(of_head(&without), 0);
    assert!(without.state_buffers().len() < with.state_buffers().len());
    assert!(!with.mtp_fills(0, 1).unwrap().is_empty());
    assert!(without.mtp_fills(0, 1).unwrap().is_empty());
}

/// The rows of a decode call have room for drafts only where a head makes them.
#[test]
fn a_model_without_a_head_plans_no_rows_for_drafts() {
    for (name, rows) in [("q4-t8", CALL_ROWS), ("q38-t8", 64)] {
        let row = m3::row(name);
        let opts = Opts {
            n_ctx: 512,
            ubatch: 128,
            slots: 64,
            pool_ctx: 64 * 512,
            mtp: true,
            ..Opts::default()
        };
        let model = PlanModel::load(row.r.clone(), row.src.clone(), opts).unwrap();
        assert_eq!(model.call_rows(), rows, "{name}");
    }
}

/// Every position a draft pass writes lies in the slot's own region, also when the sequence ends
/// where the region does.
#[test]
fn drafts_stay_in_their_region() {
    let head = konyok_exec::plan::state::PART_STATE;
    for length in [200, 256] {
        let mut model = loaded("q4-t8", 2, 512, 64, head);
        for slot in [1, 0] {
            model.select(slot).unwrap();
            let tokens = prompt(slot as u32 + 1, length);
            let calls = tokens.len().div_ceil(64);
            for (call, chunk) in tokens.chunks(64).enumerate() {
                let last = call + 1 == calls;
                model.prefill(chunk, None, last, None, &[]).unwrap();
            }
        }
        let last = model.chosen();
        let drafted = model.draft(DraftSrc::Mtp, last, 3);
        assert!(drafted.is_ok(), "{length} positions: {drafted:?}");
    }
}

/// The rows a head wrote for its drafts are still there when the verify of those drafts moves the
/// slot's region.
#[test]
fn drafts_move_with_their_region() {
    const LENGTH: usize = 253;
    let head = konyok_exec::plan::state::PART_STATE;
    let run = |slots: usize| {
        let mut model = loaded("q4-t8", slots, 512, 64, head);
        let mut fill = |slot: usize, length: usize| {
            model.select(slot).unwrap();
            let tokens = prompt(slot as u32 + 1, length);
            let calls = tokens.len().div_ceil(64);
            for (call, chunk) in tokens.chunks(64).enumerate() {
                let last = call + 1 == calls;
                model.prefill(chunk, None, last, None, &[]).unwrap();
            }
        };
        if slots > 1 {
            fill(1, 200);
        }
        fill(0, LENGTH);
        let last = model.chosen();
        let base = |model: &PlanModel| model.seq().view().base;
        let before = base(&model);
        if slots > 1 {
            model.select(1).unwrap();
            model
                .prefill(&prompt(9, 60), None, true, None, &[])
                .unwrap();
            model.select(0).unwrap();
        }
        model.truncate(LENGTH - 1);
        model.prefill(&[7], None, true, None, &[]).unwrap();
        model.draft(DraftSrc::Mtp, last, 3).unwrap();
        model.verify(&[1, 2, 3, 4], false, &[]).unwrap();
        (before != base(&model), model.export(0, LENGTH + 2).unwrap())
    };
    let ((_, want), (moved, got)) = (run(1), run(2));
    assert!(moved, "the verify moves the region");
    assert_eq!(got, want);
}

/// A decode call takes a row of every slot also when a prefill call has fewer rows.
#[test]
fn every_slot_decodes_beside_a_narrow_prefill() {
    let mut model = loaded("ds-t4", 8, 256, 4, 1);
    assert_eq!(model.chunk(), 4);
    let mut last = Vec::new();
    for slot in 0..8 {
        model.select(slot).unwrap();
        model
            .prefill(&prompt(slot as u32 + 1, 3), None, true, None, &[])
            .unwrap();
        last.push([model.chosen()]);
    }
    let draws: &[f32] = &[];
    let calls: Vec<VerifyCall<'_>> = last
        .iter()
        .enumerate()
        .map(|(slot, token)| VerifyCall {
            slot,
            toks: token,
            drafts: false,
            uni: draws,
            fast: false,
            logits: false,
        })
        .collect();
    assert_eq!(model.verify_many(&calls).unwrap().len(), 8);
}
