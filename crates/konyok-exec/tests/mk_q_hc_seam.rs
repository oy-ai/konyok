// SPDX-License-Identifier: Apache-2.0

//! S-q-2 (S, T-S): the seam of `mk/q_hc.rs` ( §3.6): two sites per layer (the
//! head's mix is not one), the combine bound where the engine passes `post` (not on layer 0, not
//! after PLE), header-only `prepare`. The prologue tables are unit tests in `mk/q_hc.rs`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;
#[path = "common/mk_qb.rs"]
mod mk_qb;

use konyok_ir::kernel::BufId;

#[test]
fn two_sites_per_layer() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ms = mk_q::matches(&rw, "q_hc");
        let want: Vec<Option<u32>> = (0..rw.r.kinds.len() as u32)
            .flat_map(|i| [Some(i), Some(i)])
            .collect();
        assert_eq!(mk_q::layers(&ms), want, "{name}");
    }
}

#[test]
fn combines_where_the_engine_does() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ple = mk_q::ple_layer(&rw);
        let ms = mk_q::matches(&rw, "q_hc");
        for (j, (l, m)) in ms.iter().enumerate() {
            let l = l.unwrap();
            let want = j % 2 == 1 || (l > 0 && Some(l) != ple);
            assert_eq!(
                mk_q::has(m, "post"),
                want,
                "{name} layer {l} site {}",
                j % 2
            );
        }
    }
}

#[test]
fn prepare_on_the_header() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ld = mk_q::prepare_all(&rw, "q_hc");
        let names: Vec<&str> = ld.decls().scratch.iter().map(|s| s.0).collect();
        for s in ["q.xn", "q.lo", "q.inj_a", "q.inj_f", "q.cur"] {
            assert!(names.contains(&s), "{name}: scratch {s}");
        }
    }
}

/// A generated model whose hyper-connection weights are all converted at load (full precision in
/// the file), so the weights the kernel reads have no name there.
fn converted() -> m3::Row {
    let sizes = [
        ("qwen4exp.hyper_connection.low_rank", 32),
        ("qwen4exp.attention.key_length", 256),
        ("qwen4exp.attention.value_length", 256),
    ];
    let path = common::tiny_with("qwen4exp", false, "-kernel-sizes", &sizes);
    let (src, resolved) = common::resolved("qwen4exp", &path);
    let mut row = m3::row("q4-t8");
    row.name = "converted".into();
    row.src = src;
    row.g = m3::graph(&resolved);
    row.r = resolved;
    row
}

/// The last injection a site writes is its own, which the next site reads: the attention's and the
/// feed-forward's take turns, whether the weights are used as stored or converted.
#[test]
fn sites_take_turns_with_the_injection() {
    for row in [m3::row("q4-t8"), converted()] {
        let mut load = mk_q::load(&row);
        for (site, (layer, found)) in mk_q::matches(&row, "q_hc").iter().enumerate() {
            let step = m3::step(1, 7, row.max_t, row.max_ctx);
            let launches = mk_qb::emit(&row.g, &mut load, "q_hc", found, step, &[]).unwrap();
            let place = |name: &str| load.scratch_ref(name).unwrap().id;
            let (attention, feed_forward) = (place("q.inj_a"), place("q.inj_f"));
            let written: Vec<BufId> = launches
                .iter()
                .flat_map(|launch| {
                    let written = |at: &usize| launch.writes >> at & 1 == 1;
                    (0..launch.bufs.len())
                        .filter(written)
                        .map(|at| launch.bufs[at].id)
                })
                .filter(|&id| id == attention || id == feed_forward)
                .collect();
            let want = [attention, feed_forward][site % 2];
            assert_eq!(
                written.last(),
                Some(&want),
                "{} layer {layer:?} site {}: {written:?}",
                row.name,
                site % 2
            );
        }
    }
}
