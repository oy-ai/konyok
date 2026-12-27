// SPDX-License-Identifier: Apache-2.0

//! BAT-01: `RegionPool::grow` ( §4). Exact cases for the four rules,
//! then a seeded random walk over a simulated pool: after the moves are applied every slot's
//! live positions still hold its own content, regions never overlap and stay aligned.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_cache::kvpool::{Move, Region, RegionPool};

fn r(base: usize, len: usize, live: usize) -> Option<Region> {
    Some(Region { base, len, live })
}

fn mv(slot: usize, from: usize, to: usize, len: usize) -> Move {
    Move {
        slot,
        from,
        to,
        len,
    }
}

#[test]
fn new_regions_take_the_lowest_gap() {
    let mut p = RegionPool::new(4096, 256, 3);
    assert_eq!(p.grow(0, 300).unwrap(), []);
    assert_eq!(p.region(0), r(0, 512, 0));
    assert_eq!(p.grow(1, 100).unwrap(), []);
    assert_eq!(p.region(1), r(512, 256, 0));
    assert_eq!(p.used(), 768);
}

#[test]
fn a_region_that_holds_need_is_left_alone() {
    let mut p = RegionPool::new(4096, 256, 2);
    p.grow(0, 512).unwrap();
    p.set_live(0, 400).unwrap();
    assert_eq!(p.grow(0, 400).unwrap(), []);
    assert_eq!(p.grow(0, 512).unwrap(), []);
    assert_eq!(p.region(0), r(0, 512, 400));
}

#[test]
fn growth_in_place_over_free_space() {
    let mut p = RegionPool::new(4096, 256, 2);
    p.grow(0, 256).unwrap();
    p.grow(1, 256).unwrap();
    p.set_live(0, 200).unwrap();
    p.free(1);
    assert_eq!(p.grow(0, 1000).unwrap(), []);
    assert_eq!(p.region(0), r(0, 1024, 200));
}

#[test]
fn in_place_wins_over_a_lower_gap() {
    let mut p = RegionPool::new(4096, 256, 3);
    p.grow(0, 256).unwrap();
    p.grow(1, 256).unwrap();
    p.grow(2, 256).unwrap();
    p.set_live(1, 10).unwrap();
    p.free(0);
    p.set_live(2, 5).unwrap();
    assert_eq!(p.grow(2, 512).unwrap(), []);
    assert_eq!(p.region(2), r(512, 512, 5));
}

#[test]
fn a_move_into_a_gap() {
    let mut p = RegionPool::new(4096, 256, 2);
    p.grow(0, 512).unwrap();
    p.grow(1, 256).unwrap();
    p.set_live(0, 300).unwrap();
    assert_eq!(p.grow(0, 1024).unwrap(), [mv(0, 0, 768, 300)]);
    assert_eq!(p.region(0), r(768, 1024, 300));
    assert_eq!(p.region(1), r(512, 256, 0));
}

#[test]
fn a_gap_may_overlap_the_slot_itself() {
    let mut p = RegionPool::new(1024, 256, 3);
    p.grow(0, 256).unwrap();
    p.grow(1, 256).unwrap();
    p.grow(2, 256).unwrap();
    p.set_live(1, 7).unwrap();
    p.free(0);
    assert_eq!(p.grow(1, 512).unwrap(), [mv(1, 256, 0, 7)]);
    assert_eq!(p.region(1), r(0, 512, 7));
}

#[test]
fn a_move_of_nothing_is_left_out() {
    let mut p = RegionPool::new(4096, 256, 2);
    p.grow(0, 256).unwrap();
    p.grow(1, 256).unwrap();
    assert_eq!(p.grow(0, 512).unwrap(), []);
    assert_eq!(p.region(0), r(512, 512, 0));
}

#[test]
fn compaction_packs_then_shifts() {
    let mut p = RegionPool::new(1024, 256, 3);
    p.grow(2, 256).unwrap();
    p.grow(0, 256).unwrap();
    p.grow(1, 256).unwrap();
    p.set_live(0, 10).unwrap();
    p.set_live(1, 20).unwrap();
    p.free(2);
    assert_eq!(
        p.grow(0, 768).unwrap(),
        [mv(0, 256, 0, 10), mv(1, 512, 256, 20), mv(1, 256, 768, 20)]
    );
    assert_eq!(p.region(0), r(0, 768, 10));
    assert_eq!(p.region(1), r(768, 256, 20));
}

#[test]
fn compaction_places_a_new_slot_after_the_others() {
    let mut p = RegionPool::new(1024, 256, 3);
    p.grow(0, 256).unwrap();
    p.grow(2, 256).unwrap();
    p.grow(1, 256).unwrap();
    p.set_live(0, 3).unwrap();
    p.set_live(1, 4).unwrap();
    p.free(2);
    assert_eq!(p.grow(2, 512).unwrap(), [mv(1, 512, 256, 4)]);
    assert_eq!(p.region(0), r(0, 256, 3));
    assert_eq!(p.region(1), r(256, 256, 4));
    assert_eq!(p.region(2), r(512, 512, 0));
}

#[test]
fn too_big_changes_nothing() {
    let mut p = RegionPool::new(1024, 256, 2);
    p.grow(0, 512).unwrap();
    p.set_live(0, 100).unwrap();
    assert!(p.grow(1, 768).is_err());
    assert_eq!(p.region(1), None);
    assert!(p.grow(0, 1025).is_err());
    assert_eq!(p.region(0), r(0, 512, 100));
    assert!(p.grow(5, 1).is_err());
    assert_eq!(p.grow(1, 512).unwrap(), []);
}

/// A slot whose sequence was cleared gave back its whole region. Growing again it is packed to the
/// base of the region behind it, which makes way.
#[test]
fn an_empty_region_grows_in_front_of_the_one_at_its_base() {
    let mut p = RegionPool::new(1024, 256, 2);
    p.grow(0, 256).unwrap();
    p.grow(1, 512).unwrap();
    p.set_live(1, 7).unwrap();
    p.shrink(0, 0);
    assert_eq!(p.region(0), r(0, 0, 0));
    assert_eq!(
        p.grow(0, 512).unwrap(),
        [mv(1, 256, 0, 7), mv(1, 0, 512, 7)]
    );
    assert_eq!(p.region(0), r(0, 512, 0));
    assert_eq!(p.region(1), r(512, 512, 7));
}

/// Seeded walk: content survives every move list.
#[test]
fn random_walk_keeps_content() {
    const CAP: usize = 1 << 14;
    const SLOTS: usize = 5;
    let mut p = RegionPool::new(CAP, 64, SLOTS);
    let mut mem = vec![u32::MAX; CAP];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let tag = |s: usize, i: usize| (s as u32) << 24 | i as u32;
    for _ in 0..3000 {
        let s = rnd(SLOTS);
        match rnd(10) {
            0 => p.free(s),
            1 => {
                let n = rnd(2) * rnd(CAP / 2);
                p.shrink(s, n);
            }
            2..=4 => {
                if let Some(g) = p.region(s) {
                    let live = rnd(4).min(1) * rnd(g.len + 1);
                    p.set_live(s, live).unwrap();
                    for i in 0..live {
                        mem[g.base + i] = tag(s, i);
                    }
                }
            }
            _ => {
                let before: Vec<_> = (0..SLOTS).map(|i| p.region(i)).collect();
                let need = 1 + rnd(CAP / 3);
                match p.grow(s, need) {
                    Ok(moves) => {
                        for m in moves {
                            assert!(m.len > 0 && m.from != m.to, "{m:?}");
                            assert!(m.from + m.len <= CAP && m.to + m.len <= CAP, "{m:?}");
                            mem.copy_within(m.from..m.from + m.len, m.to);
                        }
                        let g = p.region(s).unwrap();
                        assert!(
                            g.len >= need && g.len.is_multiple_of(64) && g.base.is_multiple_of(64)
                        );
                    }
                    Err(_) => {
                        let after: Vec<_> = (0..SLOTS).map(|i| p.region(i)).collect();
                        assert_eq!(before, after, "a failed grow changed the pool");
                        let others: usize = (0..SLOTS)
                            .filter(|&i| i != s)
                            .filter_map(|i| p.region(i))
                            .map(|g| g.len)
                            .sum();
                        assert!(
                            need.next_multiple_of(64) + others > CAP,
                            "refused although it fits"
                        );
                    }
                }
            }
        }
        let mut rs: Vec<(usize, Region)> = (0..SLOTS)
            .filter_map(|i| p.region(i).map(|g| (i, g)))
            .collect();
        rs.sort_by_key(|(_, g)| g.base);
        rs.retain(|(_, g)| g.len > 0);
        for w in rs.windows(2) {
            assert!(w[0].1.base + w[0].1.len <= w[1].1.base, "overlap {w:?}");
        }
        for (i, g) in &rs {
            assert!(g.base + g.len <= CAP && g.live <= g.len);
            for k in 0..g.live {
                assert_eq!(mem[g.base + k], tag(*i, k), "slot {i} position {k} lost");
            }
        }
        assert_eq!(p.used(), rs.iter().map(|(_, g)| g.len).sum::<usize>());
    }
}
