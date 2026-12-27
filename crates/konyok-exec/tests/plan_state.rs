// SPDX-License-Identifier: Apache-2.0

//! W2-14: sequence state on host buffers: export / import round trip, truncate, refusals.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

use konyok_exec::plan::state::Seq;
use konyok_ir::kernel::{BufId, BufRef, HostIo};
use konyok_plan::plan::Decls;
use std::collections::BTreeMap;

const CTX: usize = 64;

fn decls() -> Decls {
    Decls {
        state: vec![(0, 0, 8, 16), (1, 0, 0, 40), (1, 1, 4, 0)],
        ..Decls::default()
    }
}

/// The state buffers on the host, by state part.
struct Mem(BTreeMap<(u32, u8), Vec<u8>>);

impl Mem {
    fn new(seed: u8) -> Mem {
        Mem(decls()
            .state
            .iter()
            .map(|&(s, p, t, f)| {
                let n = (t as usize) * CTX + f as usize;
                (
                    (s, p),
                    (0..n)
                        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
                        .collect(),
                )
            })
            .collect())
    }
}

impl HostIo for Mem {
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        let BufId::State(s, p) = b.id else {
            panic!("{b:?}")
        };
        &mut self.0.get_mut(&(s, p)).unwrap()[b.off as usize..(b.off + b.len) as usize]
    }
    fn history(&self) -> &[u32] {
        &[]
    }
}

#[test]
fn round_trip() {
    let (mut a, mut b) = (Mem::new(1), Mem::new(0));
    let mut sa = Seq::new(&decls(), CTX, 4, 2);
    let mut sb = Seq::new(&decls(), CTX, 4, 2);
    assert_eq!(sa.pos(), 0);
    sa.advance(12);
    let snap = sa.export(&mut a, 10, 12).unwrap();
    assert_eq!((snap.lo, snap.hi), (10, 12));
    assert!(snap.bytes() >= 2 * (8 + 4) + 16 + 40);
    sb.import(&mut b, &snap, 12).unwrap();
    assert_eq!(sb.pos(), 12);
    assert_eq!(sb.export(&mut b, 10, 12).unwrap(), snap);
    sb.truncate(5);
    assert_eq!(sb.pos(), 5);
    assert!(sb.import(&mut b, &snap, 13).is_err(), "not a restore point");
    let mut bad = snap.clone();
    bad.sections.pop();
    assert!(sb.import(&mut b, &bad, 12).is_err(), "a foreign snapshot");
    assert_eq!(sb.pos(), 5, "a refused import writes nothing");
}

/// BAT-04: two sequences over one pool: each one's references land in its region and its own
/// fixed tail, a grow's moves keep the rows, and a sequence alone maps nothing.
#[test]
fn views_of_one_pool() {
    use konyok_cache::kvpool::RegionPool;
    let d = decls();
    let solo = Seq::new(&d, CTX, 4, 2);
    let r = BufRef {
        id: BufId::State(0, 0),
        off: 24,
        len: 16,
    };
    assert_eq!(solo.map(r).unwrap(), r);

    let (cap, slots) = (32, 2);
    let mut pool = RegionPool::new(cap, 4, slots);
    assert!(pool.grow(0, 10).unwrap().is_empty());
    assert!(pool.grow(1, 4).unwrap().is_empty());
    let mut a = Seq::in_pool(&d, CTX, 4, 2, &pool, 0).unwrap();
    let mut b = Seq::in_pool(&d, CTX, 4, 2, &pool, 1).unwrap();
    assert!(Seq::in_pool(&d, CTX, 4, 2, &pool, 2).is_err());
    assert_eq!((a.view().base, a.view().len), (0, 12));
    assert_eq!((b.view().base, b.view().len, b.view().cap), (12, 4, cap));
    let row = |p: usize, n: usize| BufRef {
        id: BufId::State(0, 0),
        off: p as u64 * 8,
        len: n as u64 * 8,
    };
    assert_eq!(b.map(row(1, 2)).unwrap().off, 13 * 8);
    assert!(b.map(row(3, 2)).is_err(), "past the region");
    let tail = BufRef {
        id: BufId::State(0, 0),
        off: CTX as u64 * 8 + 4,
        len: 12,
    };
    assert_eq!(a.map(tail).unwrap().off, cap as u64 * 8 + 4);
    assert_eq!(b.map(tail).unwrap().off, cap as u64 * 8 + 16 + 4);
    assert!(
        b.map(BufRef {
            id: BufId::State(7, 0),
            ..tail
        })
        .is_err()
    );

    let mut mem = pool_memory(&a, slots);
    b.advance(3);
    pool.set_live(1, 3).unwrap();
    for (i, &(s, p, t, _)) in d.state.iter().enumerate() {
        let t = t as usize;
        mem.0.get_mut(&(s, p)).unwrap()[12 * t..15 * t].fill(i as u8 + 1);
    }
    let before = b.export(&mut mem, 1, 3).unwrap();
    let moves = pool.grow(0, 20).unwrap();
    assert!(!moves.is_empty());
    a.apply_moves(&mut mem, &moves);
    a.set_region(pool.region(0).unwrap());
    b.set_region(pool.region(1).unwrap());
    assert_eq!(a.view().len, 20);
    assert_ne!(b.view().base, 12);
    assert_eq!(b.export(&mut mem, 1, 3).unwrap(), before);
}

/// The zeroed device bytes of the pool of `seq`.
fn pool_memory(seq: &Seq, slots: usize) -> Mem {
    let parts = seq.buffers(slots).into_iter();
    Mem(parts
        .map(|(s, p, bytes)| ((s, p), vec![0; bytes as usize]))
        .collect())
}

/// The pooled rows of all slots are one tail of the pool's positions: its size does not grow with
/// the slots, a slot's rows move with its region, nothing of a neighbour is reached or wiped, and
/// a snapshot has the bytes of a sequence alone.
#[test]
fn pooled_rows_share_the_pool() {
    use konyok_cache::kvpool::RegionPool;
    use konyok_exec::plan::state::Tail;
    const ROW: u64 = 8;
    let fixed = (CTX as u64 / 4 + 1) * ROW;
    let d = Decls {
        state: vec![(0, 0, 2, 0), (1, 1, 0, fixed)],
        ..Decls::default()
    };
    let tails = [(1, 1, Tail::Pooled { ratio: 4, row: ROW })];
    let cap = 128;
    let sizes = |slots: usize| {
        let pool = RegionPool::new(cap, 8, slots);
        let seq = Seq::in_pool(&d, CTX, 4, CTX, &pool, 0).unwrap();
        seq.with_tails(&tails).buffers(slots)
    };
    assert_eq!(sizes(2), [(0, 0, 256), (1, 1, 33 * ROW)]);
    assert_eq!(sizes(16), sizes(2));

    let mut pool = RegionPool::new(cap, 8, 2);
    pool.grow(0, 8).unwrap();
    pool.grow(1, 16).unwrap();
    let slot = |pool: &RegionPool, i| {
        let seq = Seq::in_pool(&d, CTX, 4, CTX, pool, i).unwrap();
        seq.with_tails(&tails)
    };
    let (mut a, mut b) = (slot(&pool, 0), slot(&pool, 1));
    let rows = |first: u64, count: u64| BufRef {
        id: BufId::State(1, 1),
        off: first * ROW,
        len: count * ROW,
    };
    let base = b.view().base as u64 / 4;
    assert_eq!(b.map(rows(1, 2)).unwrap(), rows(base + 1, 2));
    assert!(b.map(rows(3, 2)).is_err(), "past the region");
    let whole = BufRef {
        len: fixed,
        ..rows(0, 0)
    };
    assert_eq!(b.map(whole).unwrap(), rows(base, 4));

    let mut alone = Seq::new(&d, CTX, 4, CTX).with_tails(&tails);
    let mut own = Mem(BTreeMap::from([
        ((0, 0), (0..2 * CTX as u8).collect()),
        ((1, 1), (0..fixed as u8).map(|i| i ^ 0x55).collect()),
    ]));
    alone.advance(12);
    let snap = alone.export(&mut own, 0, 12).unwrap();
    let mut mem = pool_memory(&a, 2);
    b.import(&mut mem, &snap, 12).unwrap();
    pool.set_live(1, 12).unwrap();
    assert_eq!(b.export(&mut mem, 0, 12).unwrap(), snap);

    let moves = pool.grow(0, 112).unwrap();
    assert!(!moves.is_empty());
    a.apply_moves(&mut mem, &moves);
    a.set_region(pool.region(0).unwrap());
    b.set_region(pool.region(1).unwrap());
    assert_ne!(b.view().base as u64 / 4, base);
    assert_eq!(b.export(&mut mem, 0, 12).unwrap(), snap);
    a.wipe(&mut mem, 0, CTX, true).unwrap();
    assert_eq!(b.export(&mut mem, 0, 12).unwrap(), snap);
    b.wipe(&mut mem, 8, CTX, true).unwrap();
    let left = b.export(&mut mem, 0, 12).unwrap();
    assert_eq!(left.sections[1][..16], snap.sections[1][..16]);
    assert_eq!(left.sections[1][16..], [0; 8]);
}

/// A wipe zeroes what the positions past a cut wrote and a later call could read: the states, the
/// pooled rows, the rows of an attached part. The model's own rows are written before they are
/// read.
#[test]
fn wipe_and_saved_states() {
    use konyok_exec::plan::state::{PART_STATE, Tail};
    let state = vec![
        (0, 0, 8, 16),
        (1, 0, 0, 40),
        (1, 1, 0, 64),
        (PART_STATE, 0, 4, 0),
    ];
    let d = Decls {
        state: state.clone(),
        ..Decls::default()
    };
    let pooled = Tail::Pooled { ratio: 4, row: 8 };
    let tails = [(0, 0, Tail::Unused), (1, 1, pooled)];
    let mut seq = Seq::new(&d, 32, 1, 32).with_tails(&tails);
    assert!(seq.recurrent());
    assert_eq!(seq.state_bytes(), 40);
    assert_eq!(seq.snapshot_bytes(0, 8), 8 * 12 + 40 + 2 * 8);
    assert!(seq.whole_blocks(8) && !seq.whole_blocks(6));
    let full = || {
        Mem(state
            .iter()
            .map(|&(s, p, t, f)| ((s, p), vec![7; (32 * t + f) as usize]))
            .collect())
    };
    let zeros = |m: &Mem, part| {
        let bytes: &Vec<u8> = &m.0[&part];
        let first = bytes.iter().position(|&b| b == 0);
        (first, bytes.iter().filter(|&&b| b == 0).count())
    };
    let mut m = full();
    seq.wipe(&mut m, 8, 16, false).unwrap();
    assert_eq!(zeros(&m, (0, 0)).1, 0);
    assert_eq!(zeros(&m, (1, 0)).1, 0);
    assert_eq!(zeros(&m, (1, 1)), (Some(16), 16));
    assert_eq!(zeros(&m, (PART_STATE, 0)), (Some(32), 32));
    let mut m = full();
    let mut kept = Vec::new();
    seq.save_states(&mut m, &mut kept).unwrap();
    seq.wipe(&mut m, 0, 32, true).unwrap();
    assert_eq!(zeros(&m, (1, 0)), (Some(0), 40));
    assert_eq!(zeros(&m, (1, 1)), (Some(0), 64));
    assert!(seq.load_states(&mut m, &kept[..0]).is_err());
    seq.load_states(&mut m, &kept).unwrap();
    assert_eq!(zeros(&m, (1, 0)).1, 0);
    seq.advance(12);
    let part = seq.export(&mut m, 4, 12).unwrap();
    assert!(seq.import(&mut m, &part, 12).is_err());
}
