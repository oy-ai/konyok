// SPDX-License-Identifier: Apache-2.0

//! BAT-03: `DevEnc` with several sequences ( §2): a `per_seq` emit over
//! a focused call computes, row for row and state for state, what each sequence's solo call
//! computes (the TraceEnc twin of the contract: focused = concatenated solo runs).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic, clippy::type_complexity)]

use konyok_core::{ErrorKind, Result};
use konyok_exec::metal::buf::Buf;
use konyok_exec::metal::ctx::Ctx;
use konyok_exec::metal::enc::Enc;
use konyok_exec::metal::enc_dev::DevEnc;
use konyok_ir::kernel::{BufId, BufRef, Encoder, HostIo, Launch, RowChains, StepCx, per_seq};
use konyok_ir::ty::SeqRows;
use konyok_ir::{CallClass, SeqBucket, TBucket};
use smallvec::smallvec;
use std::sync::{Arc, Mutex};

/// One thread walks the rows: state row `p0 + r` = x[r], y[r] = sum of the state rows
/// `0..=p0 + r` + the call's register.
const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void bat03_scan(device const float* x [[buffer(0)]], device float* st [[buffer(1)]],
                       device float* y [[buffer(2)]], constant ulong* p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    for (ulong r = 0; r < p[0]; r++) {
        st[p[1] + r] = x[r];
        float acc = 0.0f;
        for (ulong k = 0; k <= p[1] + r; k++) acc += st[k];
        y[r] = acc + float(p[2]);
    }
}
"#;

const CTX: usize = 32;
const X: u32 = 0;
const Y: u32 = 1;
const HINTS: [(u32, u8, &str, u64); 2] = [(X, 0, "x", 4), (Y, 0, "y", 4)];

fn step(nt: usize, p0: usize, want: &[u32]) -> StepCx {
    StepCx {
        class: CallClass {
            t: if nt == 1 { TBucket::One } else { TBucket::Few },
            seqs: SeqBucket::Many,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        },
        nt,
        p0,
        max_t: 8,
        max_ctx: CTX,
        want: want.iter().copied().collect(),
        sampling: RowChains::default(),
        drafts: false,
        fast: false,
        pipe: None,
        prefix: "",
    }
}

/// The emit of a sequence-dependent kernel: its launch under `per_seq`, twice (a register
/// counts the launches of the call); every host island sees its sequence's history.
fn emit(
    e: &mut dyn Encoder,
    seen: &Arc<Mutex<Vec<(usize, usize, Vec<u32>, Vec<u32>)>>>,
) -> Result<()> {
    for _ in 0..2 {
        per_seq(e, &mut |e| {
            let pso = e.pso_src("bat03_scan", SRC)?;
            let s = e.step().clone();
            let flip = {
                let r = e.regs("flip");
                r[0] += 1;
                r[0]
            };
            let nt = s.nt as u64;
            let rows = move |v: u32| BufRef {
                id: BufId::Val(v, 0),
                off: 0,
                len: 4 * nt,
            };
            let st = BufRef {
                id: BufId::State(0, 0),
                off: 0,
                len: 4 * CTX as u64,
            };
            e.launch(Launch {
                name: "bat03_scan".into(),
                pso,
                bufs: smallvec![rows(X), st, rows(Y)],
                writes: 0b110,
                params: smallvec![s.nt as u64, s.p0 as u64, flip],
                grid: [1, 1, 1],
                threads: 1,
            });
            let seen = seen.clone();
            let (nt, p0, want) = (s.nt, s.p0, s.want.to_vec());
            e.host(Box::new(move |io: &mut dyn HostIo| {
                let y0 =
                    f32::from_le_bytes(io.bytes(rows(Y)).get(..4).unwrap().try_into().unwrap());
                assert!(y0 > 0.0);
                seen.lock()
                    .unwrap()
                    .push((nt, p0, want, io.history().to_vec()));
                Ok(())
            }))
        })?;
    }
    Ok(())
}

struct Mem {
    x: Buf,
    y: Buf,
    st: Vec<Buf>,
}

impl Mem {
    fn new(c: &Ctx, rows: usize, slots: usize) -> Mem {
        let st = (0..slots)
            .map(|s| {
                let b = c.shared(4 * CTX).unwrap();
                let v: Vec<f32> = (0..CTX).map(|k| (s * 100 + k) as f32 * 0.5).collect();
                b.write(&v);
                b
            })
            .collect();
        Mem {
            x: c.shared(4 * rows.max(1)).unwrap(),
            y: c.shared(4 * rows.max(1)).unwrap(),
            st,
        }
    }
    fn get(&self, b: BufRef, slot: usize) -> Result<Buf> {
        let base = match b.id {
            BufId::Val(X, 0) => &self.x,
            BufId::Val(Y, 0) => &self.y,
            BufId::State(0, 0) => &self.st[slot],
            _ => return Err(konyok_core::Error::Internal(format!("{b:?}"))),
        };
        Ok(base.at(b.off as usize, b.len as usize))
    }
}

#[test]
fn focused_call_equals_the_solo_calls() {
    let mut ctx = Ctx::new().unwrap();
    let seqs = [
        SeqRows {
            rows: 0..3,
            pos0: 5,
            slot: 1,
            shift: 0,
        },
        SeqRows {
            rows: 3..5,
            pos0: 0,
            slot: 0,
            shift: 0,
        },
    ];
    let x: Vec<f32> = (0..5).map(|r| 1.0 + r as f32 * 0.25).collect();
    let hists: [&[u32]; 2] = [&[1, 2, 3, 4, 5, 10, 11, 12], &[20, 21]];

    let mb = Mem::new(&ctx, 5, 2);
    mb.x.write(&x);
    let seen_b = Arc::new(Mutex::new(Vec::new()));
    {
        let mut enc = Enc::new(&ctx, 0);
        let buf = |b: BufRef| mb.get(b, 0);
        let sbuf = |slot: usize, b: BufRef| mb.get(b, slot);
        let mut e = DevEnc::new(&mut ctx, &mut enc, step(5, 0, &[4]), &buf, &[])
            .with_seqs(&seqs, &HINTS, &sbuf)
            .with_histories(&hists);
        assert_eq!(e.seqs().len(), 2);
        assert!(e.focus(Some(2)).is_err());
        emit(&mut e, &seen_b).unwrap();
        assert_eq!(
            (e.step().nt, e.step().p0),
            (5, 0),
            "unfocused after per_seq"
        );
        e.finish().unwrap();
    }

    let mut ys = Vec::new();
    let mut sts = [None, None];
    let seen_s = Arc::new(Mutex::new(Vec::new()));
    for (i, s) in seqs.iter().enumerate() {
        let n = s.rows.len();
        let ms = Mem::new(&ctx, n, 2);
        ms.x.write(&x[s.rows.clone()]);
        let want: Vec<u32> = [4u32]
            .iter()
            .filter(|&&w| s.rows.contains(&(w as usize)))
            .map(|&w| w - s.rows.start as u32)
            .collect();
        let mut enc = Enc::new(&ctx, 0);
        let buf = |b: BufRef| ms.get(b, s.slot);
        let mut e = DevEnc::new(&mut ctx, &mut enc, step(n, s.pos0, &want), &buf, &[])
            .with_history(hists[i]);
        emit(&mut e, &seen_s).unwrap();
        e.finish().unwrap();
        ys.extend(ms.y.read_f32(n));
        sts[s.slot] = Some(ms.st[s.slot].read_f32(CTX));
    }

    let yb = mb.y.read_f32(5);
    assert_eq!(
        yb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ys.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "rows: {yb:?} vs {ys:?}"
    );
    for (slot, st) in sts.iter().enumerate() {
        assert_eq!(
            &mb.st[slot].read_f32(CTX),
            st.as_ref().unwrap(),
            "slot {slot}"
        );
    }
    let (mut b, mut s) = (
        seen_b.lock().unwrap().clone(),
        seen_s.lock().unwrap().clone(),
    );
    b.sort();
    s.sort();
    assert_eq!(b, s);
}

#[test]
fn unhinted_value_under_focus_fails() {
    let mut ctx = Ctx::new().unwrap();
    let seqs = [
        SeqRows {
            rows: 0..1,
            pos0: 0,
            slot: 0,
            shift: 0,
        },
        SeqRows {
            rows: 1..2,
            pos0: 0,
            slot: 1,
            shift: 0,
        },
    ];
    let m = Mem::new(&ctx, 2, 2);
    let mut enc = Enc::new(&ctx, 0);
    let buf = |b: BufRef| m.get(b, 0);
    let sbuf = |slot: usize, b: BufRef| m.get(b, slot);
    let mut e = DevEnc::new(&mut ctx, &mut enc, step(2, 0, &[]), &buf, &[]).with_seqs(
        &seqs,
        &HINTS[..1],
        &sbuf,
    );
    let r = per_seq(&mut e, &mut |e| {
        let pso = e.pso_src("bat03_scan", SRC)?;
        let r = |v: u32| BufRef {
            id: BufId::Val(v, 0),
            off: 0,
            len: 4,
        };
        e.launch(Launch {
            name: "bat03_scan".into(),
            pso,
            bufs: smallvec![
                r(X),
                BufRef {
                    id: BufId::State(0, 0),
                    off: 0,
                    len: 4 * CTX as u64
                },
                r(Y)
            ],
            writes: 0b110,
            params: smallvec![1, 0, 0],
            grid: [1, 1, 1],
            threads: 1,
        });
        Ok(())
    });
    assert!(r.is_ok());
    assert!(
        e.finish().is_err(),
        "y has no hint: its rows cannot be shifted"
    );
}

/// Two slots as regions of one pool: under focus a state reference is known by its distance from
/// the unfocused binding, and the encoder's history is the focused sequence's.
#[test]
fn state_delta_and_history_follow_the_focus() {
    let mut ctx = Ctx::new().unwrap();
    let seqs = [
        SeqRows {
            rows: 0..1,
            pos0: 2,
            slot: 1,
            shift: 0,
        },
        SeqRows {
            rows: 1..2,
            pos0: 1,
            slot: 0,
            shift: 0,
        },
    ];
    let hists: [&[u32]; 2] = [&[7, 8, 9], &[5, 6]];
    let pool = ctx.shared(4 * 256).unwrap();
    let apart = ctx.shared(4 * 256).unwrap();
    let region = |slot: usize| [64, 256][slot];
    let state = |id: u32, off: u64| BufRef {
        id: BufId::State(id, 0),
        off,
        len: 16,
    };
    let buf = |b: BufRef| match b.id {
        BufId::State(2, 0) => Ok(pool.at(512 + b.off as usize, b.len as usize)),
        _ => Ok(pool.at(b.off as usize, b.len as usize)),
    };
    let slot_buf = |slot: usize, b: BufRef| match b.id {
        BufId::State(1, 0) => Ok(apart.at(region(slot) + b.off as usize, b.len as usize)),
        _ => Ok(pool.at(region(slot) + b.off as usize, b.len as usize)),
    };
    let mut enc = Enc::new(&ctx, 0);
    let mut dev = DevEnc::new(&mut ctx, &mut enc, step(2, 0, &[]), &buf, &[])
        .with_seqs(&seqs, &HINTS, &slot_buf)
        .with_history(hists[0])
        .with_histories(&hists);
    let e: &mut dyn Encoder = &mut dev;
    assert_eq!(e.state_delta(state(0, 0)), None, "no focus");
    assert_eq!(e.history(), hists[0]);
    for (seq, bytes) in [(0, 256), (1, 64)] {
        e.focus(Some(seq)).unwrap();
        assert_eq!(e.state_delta(state(0, 0)), Some(bytes), "sequence {seq}");
        assert_eq!(e.state_delta(state(0, 32)), Some(bytes), "sequence {seq}");
        assert_eq!(e.state_delta(state(1, 0)), None, "another buffer");
        assert_eq!(e.state_delta(state(2, 0)), None, "below the whole call's");
        assert_eq!(e.step().p0, seqs[seq].pos0, "the focus is kept");
        assert_eq!(e.history(), hists[seq]);
    }
    e.focus(None).unwrap();
    assert_eq!(e.state_delta(state(0, 0)), None, "unfocused again");
    assert_eq!(e.history(), hists[0]);
    dev.finish().unwrap();
}

/// Encode-ahead: a held call touches nothing until its writes and its commit, then leaves what a
/// call run at once leaves; a discarded one leaves nothing.
#[test]
fn a_held_call_runs_at_its_commit() {
    let mut ctx = Ctx::new().unwrap();
    let input: Vec<u8> = [1.5f32, 2.5]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let rows = |value| BufRef {
        id: BufId::Val(value, 0),
        off: 0,
        len: 8,
    };
    let scan = |e: &mut DevEnc<'_>| {
        e.write(rows(X), &input).unwrap();
        let pipeline = e.pso_src("bat03_scan", SRC).unwrap();
        let state = BufRef {
            id: BufId::State(0, 0),
            off: 0,
            len: 4 * CTX as u64,
        };
        for turn in 1..3 {
            e.launch(Launch {
                name: "bat03_scan".into(),
                pso: pipeline,
                bufs: smallvec![rows(X), state, rows(Y)],
                writes: 0b110,
                params: smallvec![2, 5, turn],
                grid: [1, 1, 1],
                threads: 1,
            });
            e.commit();
        }
    };
    let contents = |mem: &Mem| {
        let state = mem.st[0].read_f32(CTX);
        (mem.x.read_f32(2), mem.y.read_f32(2), state)
    };

    let direct = Mem::new(&ctx, 2, 1);
    let before = contents(&direct);
    let mut enc = Enc::new(&ctx, 0);
    let get = |b| direct.get(b, 0);
    let mut dev = DevEnc::new(&mut ctx, &mut enc, step(2, 5, &[1]), &get, &[]);
    scan(&mut dev);
    dev.finish().unwrap();
    let after = contents(&direct);
    assert_ne!(before, after);

    for commit in [true, false] {
        let mem = Mem::new(&ctx, 2, 1);
        let mut enc = Enc::new(&ctx, 0);
        let get = |b| mem.get(b, 0);
        let mut dev = DevEnc::new(&mut ctx, &mut enc, step(2, 5, &[1]), &get, &[]).ahead();
        scan(&mut dev);
        let host = dev.finish_ahead().unwrap();
        assert!(enc.can_defer());
        assert_eq!((host.writes.len(), enc.n_dispatch), (1, 2));
        assert_eq!(contents(&mem), before, "held");
        if commit {
            host.run().unwrap();
        } else {
            enc.discard();
        }
        enc.finish().unwrap();
        assert_eq!(&contents(&mem), if commit { &after } else { &before });
    }
}

/// The host's work on a held call's inputs waits for the inputs of that call, and the device for it.
#[test]
fn work_at_the_start_sees_the_inputs_of_its_call() {
    let mut ctx = Ctx::new().unwrap();
    let rows = |value| BufRef {
        id: BufId::Val(value, 0),
        off: 0,
        len: 8,
    };
    let state = BufRef {
        id: BufId::State(0, 0),
        off: 0,
        len: 4 * CTX as u64,
    };
    let double = |e: &mut DevEnc<'_>| {
        let job = move |io: &mut dyn HostIo| {
            for value in io.bytes(rows(X)).as_chunks_mut::<4>().0 {
                *value = (2.0 * f32::from_le_bytes(*value)).to_le_bytes();
            }
            Ok(())
        };
        e.at_start(&[rows(X)], Box::new(job)).unwrap();
        let pipeline = e.pso_src("bat03_scan", SRC).unwrap();
        e.launch(Launch {
            name: "bat03_scan".into(),
            pso: pipeline,
            bufs: smallvec![rows(X), state, rows(Y)],
            writes: 0b110,
            params: smallvec![2, 5, 1],
            grid: [1, 1, 1],
            threads: 1,
        });
    };
    let input = |mem: &Mem, values: [f32; 2]| {
        let bytes: Vec<u8> = values.iter().flat_map(|one| one.to_le_bytes()).collect();
        mem.x.write(&bytes);
    };
    let contents = |mem: &Mem| (mem.x.read_f32(2), mem.y.read_f32(2));

    let direct = Mem::new(&ctx, 2, 1);
    input(&direct, [1.5, 2.5]);
    let mut enc = Enc::new(&ctx, 0);
    let get = |b| direct.get(b, 0);
    let mut dev = DevEnc::new(&mut ctx, &mut enc, step(2, 5, &[1]), &get, &[]);
    double(&mut dev);
    dev.finish().unwrap();
    assert_eq!(direct.x.read_f32(2), [3.0, 5.0]);

    let mem = Mem::new(&ctx, 2, 1);
    input(&mem, [-9.0, -9.0]);
    let mut enc = Enc::new(&ctx, 0);
    let get = |b| mem.get(b, 0);
    let mut dev = DevEnc::new(&mut ctx, &mut enc, step(2, 5, &[1]), &get, &[]).ahead();
    double(&mut dev);
    let host = dev.finish_ahead().unwrap();
    assert!(enc.can_defer());
    assert_eq!(mem.x.read_f32(2), [-9.0, -9.0], "nothing ran yet");
    input(&mem, [1.5, 2.5]);
    host.run().unwrap();
    enc.finish().unwrap();
    assert_eq!(contents(&mem), contents(&direct));
}

/// A call that reads the device's results while it encodes cannot be held.
#[test]
fn an_island_or_a_tap_is_not_held() {
    let mut ctx = Ctx::new().unwrap();
    let mem = Mem::new(&ctx, 2, 1);
    let get = |b| mem.get(b, 0);
    let mut enc = Enc::new(&ctx, 0);
    let mut dev = DevEnc::new(&mut ctx, &mut enc, step(2, 0, &[1]), &get, &[])
        .with_taps(&["out"])
        .ahead();
    let island = dev.host(Box::new(|_| panic!("ran")));
    assert_eq!(island.unwrap_err().kind(), ErrorKind::Unsupported);
    let rows = BufRef {
        id: BufId::Val(Y, 0),
        off: 0,
        len: 8,
    };
    let tap = dev.tap("out", 0, rows, 2, 1);
    assert_eq!(tap.unwrap_err().kind(), ErrorKind::Unsupported);
    dev.tap("other", 0, rows, 2, 1).unwrap();
}
