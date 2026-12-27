// SPDX-License-Identifier: Apache-2.0

//! 5T0: layout adapters at load ( 2.3). One mod per task: `plan` (5L01),
//! `split` (5L02), `noop` (5L03), `dequant` (5L04), `bind5` (5L08).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_core::{ErrorKind, GgmlType};
use konyok_mdf::layout::{self, Data, Planned};
use m5::*;

const F32: GgmlType = GgmlType::F32;
const F16: GgmlType = GgmlType::F16;
const Q8: GgmlType = GgmlType::Q8_0;

mod plan {
    use super::*;

    #[test]
    fn no_via_is_the_file_tensor() {
        let m = fused_mem();
        let p = layout::plan(&bm(&m, "qkv", vec![]), &m).unwrap();
        assert_eq!(
            p,
            Planned {
                ty: ty(&[24, 8], F32),
                copy_bytes: 0
            }
        );
    }

    #[test]
    fn split_axis0_and_reshape_are_free() {
        let m = fused_mem();
        let via = vec![
            split0(&["8", "16"], 1),
            adp(serde_json::json!({"reshape": ["4", "32"]})),
        ];
        let p = layout::plan(&bm(&m, "qkv", via), &m).unwrap();
        assert_eq!(
            p,
            Planned {
                ty: ty(&[4, 32], F32),
                copy_bytes: 0
            }
        );
        let p = layout::plan(&bm(&m, "qkv", vec![split0(&["8", "16"], 0)]), &m).unwrap();
        assert_eq!(p.ty, ty(&[8, 8], F32));
    }

    #[test]
    fn dequant_counts_the_bytes_of_its_result() {
        let m = fused_mem();
        let p = layout::plan(&bm(&m, "req", vec![dq("f32")]), &m).unwrap();
        assert_eq!(
            p,
            Planned {
                ty: ty(&[4, 32], F32),
                copy_bytes: 4 * 32 * 4
            }
        );
    }

    #[test]
    fn dequant_to_the_same_type_is_free() {
        let m = fused_mem();
        assert_eq!(
            layout::plan(&bm(&m, "qkv", vec![dq("f32")]), &m)
                .unwrap()
                .copy_bytes,
            0
        );
        assert_eq!(
            layout::plan(&bm(&m, "req", vec![dq("q8_0")]), &m)
                .unwrap()
                .copy_bytes,
            0
        );
    }

    #[test]
    fn a_chain_charges_only_its_final_bytes() {
        let m = fused_mem();
        let p = layout::plan(&bm(&m, "qkv", vec![split0(&["8", "16"], 1), dq("f16")]), &m).unwrap();
        assert_eq!(
            p,
            Planned {
                ty: ty(&[16, 8], F16),
                copy_bytes: 16 * 8 * 2
            }
        );
    }

    #[test]
    fn transpose_true_copies_in_the_plan() {
        let m = fused_mem();
        let p = layout::plan(
            &bm(&m, "qkv", vec![adp(serde_json::json!({"transpose": true}))]),
            &m,
        )
        .unwrap();
        assert_eq!(
            p,
            Planned {
                ty: ty(&[8, 24], F32),
                copy_bytes: 768
            }
        );
    }

    #[test]
    fn a_joined_part_is_typed_by_its_source() {
        let m = fused_mem();
        let joined_with = |name| vec![adp(serde_json::json!({"concat": [name]}))];
        let p = layout::plan(&bm(&m, "qkv", joined_with("qkv")), &m).unwrap();
        assert_eq!(
            p,
            Planned {
                ty: ty(&[48, 8], F32),
                copy_bytes: 48 * 8 * 4
            }
        );
        fails(layout::plan(&bm(&m, "qkv", joined_with("absent")), &m));
    }

    #[test]
    fn an_absent_optional_weight_plans_as_nothing() {
        let m = fused_mem();
        let mut w = bm(&m, "qkv", vec![]);
        (w.file, w.ty, w.optional) = (None, None, true);
        fails_with(layout::plan(&w, &m), ErrorKind::NotFound, "");
    }

    #[test]
    fn split_sizes_that_do_not_sum_are_refused() {
        let m = fused_mem();
        fails(layout::plan(
            &bm(&m, "qkv", vec![split0(&["8", "8"], 0)]),
            &m,
        ));
        fails(layout::plan(
            &bm(&m, "qkv", vec![split0(&["8", "16"], 2)]),
            &m,
        ));
    }

    #[test]
    fn an_unknown_ggml_type_is_refused() {
        let m = fused_mem();
        fails(layout::plan(&bm(&m, "bogus", vec![]), &m));
        fails(layout::realize(&bm(&m, "bogus", vec![]), &m));
    }

    #[test]
    fn realize_starts_as_a_view_of_the_whole_file_tensor() {
        let m = fused_mem();
        let x = layout::realize(&bm(&m, "qkv", vec![]), &m).unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[24, 8], F32), Data::View { off: 0, len: 768 })
        );
    }

    #[test]
    fn realize_refuses_short_and_long_file_bytes() {
        let m = fused_mem();
        fails(layout::realize(&bm(&m, "short", vec![]), &m));
        let long = fused_mem().with("main", "long", &[2, 8], F32, vec![0; 100]);
        fails(layout::realize(&bm(&long, "long", vec![]), &long));
    }

    #[test]
    fn realize_folds_the_chain_and_checks_the_final_length() {
        let m = fused_mem();
        let w = bm(&m, "qkv", vec![split0(&["8", "16"], 1)]);
        let x = layout::realize(&w, &m).unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[16, 8], F32), Data::View { off: 256, len: 512 })
        );
    }

    #[test]
    fn an_adapter_that_is_not_queued_is_unsupported_and_named() {
        let m = fused_mem();
        let w = bm(&m, "qkv", vec![adp(serde_json::json!({"transpose": true}))]);
        fails_with(layout::realize(&w, &m), ErrorKind::Unsupported, "Transpose");
    }

    #[test]
    fn total_counts_each_source_file_and_chain_once() {
        let m = fused_mem();
        let a = bm(&m, "req", vec![dq("f32")]);
        let b = bm(&m, "req", vec![dq("f32")]);
        let c = bm(&m, "req", vec![dq("f16")]);
        let view = bm(&m, "qkv", vec![split0(&["8", "16"], 0)]);
        assert_eq!(
            layout::total(&[a.clone(), b, view.clone()], &m).unwrap(),
            512
        );
        assert_eq!(layout::total(&[a, c, view], &m).unwrap(), 512 + 256);
        assert_eq!(layout::total(&[], &m).unwrap(), 0);
    }
}

mod split {
    use super::*;

    fn cut(
        m: &Mem,
        file: &str,
        via: Vec<konyok_mdf::schema::Adapter>,
    ) -> konyok_core::Result<konyok_mdf::layout::Laid> {
        layout::realize(&bm(m, file, via), m)
    }

    #[test]
    fn rows_become_a_view() {
        let m = fused_mem();
        let q = cut(&m, "qkv", vec![split0(&["8", "16"], 0)]).unwrap();
        assert_eq!(
            (q.ty, q.data),
            (ty(&[8, 8], F32), Data::View { off: 0, len: 256 })
        );
        let k = cut(&m, "qkv", vec![split0(&["8", "16"], 1)]).unwrap();
        assert_eq!(
            (k.ty, k.data),
            (ty(&[16, 8], F32), Data::View { off: 256, len: 512 })
        );
    }

    #[test]
    fn the_view_holds_the_rows_of_the_file() {
        let m = fused_mem();
        let k = cut(&m, "qkv", vec![split0(&["8", "16"], 1)]).unwrap();
        assert_eq!(m.laid("main", "qkv", &k), f32s(&ramp(192)[64..]));
    }

    #[test]
    fn three_parts() {
        let m = fused_mem();
        let x = cut(&m, "qkv", vec![split0(&["4", "4", "16"], 2)]).unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[16, 8], F32), Data::View { off: 256, len: 512 })
        );
    }

    #[test]
    fn block_rows_stay_aligned() {
        let m = fused_mem();
        let x = cut(&m, "req", vec![split0(&["1", "3"], 1)]).unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[3, 32], Q8), Data::View { off: 34, len: 102 })
        );
    }

    #[test]
    fn an_owned_tensor_is_cut() {
        let m = fused_mem();
        let x = cut(&m, "req", vec![dq("f32"), split0(&["1", "3"], 1)]).unwrap();
        let all = decode(Q8, &m.0[&("main".into(), "req".into())].1, 4, 32);
        assert_eq!(x.ty, ty(&[3, 32], F32));
        assert_eq!(x.data, Data::Owned(f32s(&all[32..])));
    }

    #[test]
    fn sizes_that_do_not_sum_are_refused() {
        let m = fused_mem();
        fails(cut(&m, "qkv", vec![split0(&["8", "8"], 0)]));
        fails(cut(&m, "qkv", vec![split0(&["8", "17"], 0)]));
    }

    #[test]
    fn sizes_that_overflow_are_refused() {
        let m = fused_mem();
        let big = "9223372036854775807";
        fails(cut(&m, "qkv", vec![split0(&[big, big], 0)]));
        fails(cut(&m, "qkv", vec![split0(&["-8", "32"], 0)]));
    }

    #[test]
    fn a_take_past_the_sizes_is_refused() {
        let m = fused_mem();
        fails(cut(&m, "qkv", vec![split0(&["8", "16"], 2)]));
    }

    #[test]
    fn axis_one_is_unsupported_and_named() {
        let m = fused_mem();
        let a = adp(serde_json::json!({"split": {"axis": 1, "sizes": ["4", "4"], "take": 0}}));
        fails_with(cut(&m, "qkv", vec![a]), ErrorKind::Unsupported, "Split");
    }
}

mod noop {
    use super::*;

    fn reshape(d: &[&str]) -> konyok_mdf::schema::Adapter {
        adp(serde_json::json!({ "reshape": d }))
    }

    #[test]
    fn reshape_keeps_the_view() {
        let m = fused_mem();
        let x = layout::realize(&bm(&m, "qkv", vec![reshape(&["6", "32"])]), &m).unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[6, 32], F32), Data::View { off: 0, len: 768 })
        );
    }

    #[test]
    fn reshape_after_a_split_keeps_the_offset() {
        let m = fused_mem();
        let w = bm(
            &m,
            "qkv",
            vec![split0(&["8", "16"], 1), reshape(&["4", "32"])],
        );
        let x = layout::realize(&w, &m).unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[4, 32], F32), Data::View { off: 256, len: 512 })
        );
    }

    #[test]
    fn reshape_keeps_owned_bytes() {
        let m = fused_mem();
        let w = bm(&m, "req", vec![dq("f32"), reshape(&["2", "64"])]);
        let x = layout::realize(&w, &m).unwrap();
        let all = decode(Q8, &m.0[&("main".into(), "req".into())].1, 4, 32);
        assert_eq!((x.ty, x.data), (ty(&[2, 64], F32), Data::Owned(f32s(&all))));
    }

    #[test]
    fn a_reshape_that_changes_the_element_count_is_refused() {
        let m = fused_mem();
        fails(layout::realize(
            &bm(&m, "qkv", vec![reshape(&["5", "32"])]),
            &m,
        ));
        fails(layout::plan(
            &bm(&m, "qkv", vec![reshape(&["5", "32"])]),
            &m,
        ));
    }

    #[test]
    fn a_reshape_that_overflows_is_refused() {
        let m = fused_mem();
        fails(layout::realize(
            &bm(&m, "qkv", vec![reshape(&["4294967296", "4294967296"])]),
            &m,
        ));
        fails(layout::realize(
            &bm(&m, "qkv", vec![reshape(&["-24", "-8"])]),
            &m,
        ));
    }

    #[test]
    fn transform_leaves_the_tensor_alone() {
        let m = fused_mem();
        let w = bm(
            &m,
            "qkv",
            vec![adp(serde_json::json!({"transform": "hadamard"}))],
        );
        let x = layout::realize(&w, &m).unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[24, 8], F32), Data::View { off: 0, len: 768 })
        );
    }

    #[test]
    fn transpose_false_and_identity_permute_leave_it_alone() {
        let m = fused_mem();
        for a in [
            serde_json::json!({"transpose": false}),
            serde_json::json!({"permute": [0, 1]}),
        ] {
            let x = layout::realize(&bm(&m, "qkv", vec![adp(a)]), &m).unwrap();
            assert_eq!(
                (x.ty, x.data),
                (ty(&[24, 8], F32), Data::View { off: 0, len: 768 })
            );
        }
    }

    #[test]
    fn a_real_permute_is_unsupported_and_named() {
        let m = fused_mem();
        let w = bm(&m, "qkv", vec![adp(serde_json::json!({"permute": [1, 0]}))]);
        fails_with(layout::realize(&w, &m), ErrorKind::Unsupported, "Permute");
    }
}

mod dequant {
    use super::*;

    fn run(file: &str, to: &str) -> (Mem, konyok_core::Result<konyok_mdf::layout::Laid>) {
        link_kquant();
        let m = fused_mem();
        let r = layout::realize(&bm(&m, file, vec![dq(to)]), &m);
        (m, r)
    }
    fn raw(m: &Mem, file: &str) -> Vec<u8> {
        m.0[&("main".into(), file.into())].1.clone()
    }

    #[test]
    fn f32_to_f16() {
        let (_, r) = run("qkv", "f16");
        let x = r.unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[24, 8], F16), Data::Owned(f16s(&ramp(192))))
        );
    }

    #[test]
    fn f16_to_f32_is_exact() {
        let m = Mem::default().with("main", "h", &[2, 8], F16, f16s(&ramp(16)));
        let x = layout::realize(&bm(&m, "h", vec![dq("f32")]), &m).unwrap();
        let want: Vec<f32> = ramp(16)
            .iter()
            .map(|v| half::f16::from_f32(*v).to_f32())
            .collect();
        assert_eq!(x.data, Data::Owned(f32s(&want)));
    }

    #[test]
    fn q8_0_to_f32_is_the_format_decoder() {
        let (m, r) = run("req", "f32");
        let x = r.unwrap();
        assert_eq!(x.ty, ty(&[4, 32], F32));
        assert_eq!(
            x.data,
            Data::Owned(f32s(&decode(Q8, &raw(&m, "req"), 4, 32)))
        );
    }

    #[test]
    fn q8_0_to_f16() {
        let (m, r) = run("req", "f16");
        let want = f16s(&decode(Q8, &raw(&m, "req"), 4, 32));
        assert_eq!(r.unwrap().data, Data::Owned(want));
    }

    #[test]
    fn f32_and_f16_to_q8_0_encode_each_row() {
        let m = Mem::default()
            .with("main", "w32", &[4, 32], F32, f32s(&ramp(128)))
            .with("main", "w16", &[4, 32], F16, f16s(&ramp(128)));
        let a = layout::realize(&bm(&m, "w32", vec![dq("q8_0")]), &m).unwrap();
        assert_eq!(
            (a.ty, a.data),
            (ty(&[4, 32], Q8), Data::Owned(q8(&ramp(128))))
        );
        let h: Vec<f32> = ramp(128)
            .iter()
            .map(|v| half::f16::from_f32(*v).to_f32())
            .collect();
        let b = layout::realize(&bm(&m, "w16", vec![dq("q8_0")]), &m).unwrap();
        assert_eq!(b.data, Data::Owned(q8(&h)));
    }

    #[test]
    fn the_same_type_is_a_view() {
        let m = fused_mem();
        let x = layout::realize(&bm(&m, "req", vec![dq("q8_0")]), &m).unwrap();
        assert_eq!(
            (x.ty, x.data),
            (ty(&[4, 32], Q8), Data::View { off: 0, len: 136 })
        );
    }

    #[test]
    fn iq4_nl_to_q8_0_keeps_the_block_scale() {
        let (m, r) = run("iq", "q8_0");
        let x = r.unwrap();
        assert_eq!(x.ty, ty(&[2, 32], Q8));
        let Data::Owned(out) = &x.data else {
            panic!("an exact transcode owns its bytes")
        };
        let src = raw(&m, "iq");
        assert_eq!(out.len(), 68);
        for r in 0..2 {
            assert_eq!(
                out[r * 34..r * 34 + 2],
                src[r * 18..r * 18 + 2],
                "scale of row {r}"
            );
        }
        assert_eq!(decode(Q8, out, 2, 32), decode(IQ4_NL, &src, 2, 32));
    }

    #[test]
    fn iq4_nl_to_f32_is_the_format_decoder() {
        let (m, r) = run("iq", "f32");
        assert_eq!(
            r.unwrap().data,
            Data::Owned(f32s(&decode(IQ4_NL, &raw(&m, "iq"), 2, 32)))
        );
    }

    #[test]
    fn a_width_that_is_not_a_block_is_refused() {
        let (_, r) = run("odd", "q8_0");
        fails(r);
        let (_, r) = run("qkv", "q8_0");
        fails(r);
    }

    #[test]
    fn an_unknown_source_type_is_refused() {
        let (_, r) = run("bogus", "f32");
        fails(r);
    }
}

mod bind5 {
    use super::*;
    use konyok_mdf::bind::bind;
    use konyok_mdf::resolved::{Aliases, FlatNode, Segment, WeightRef};
    use konyok_mdf::schema::Adapter;

    fn node(ws: Vec<WeightRef>) -> FlatNode {
        let mut n = nd("n", Segment::Pre, None, &[], &[]);
        n.op = "linear".into();
        n.weights = ws;
        n
    }
    fn w(slot: &str, site: &str, via: Vec<Adapter>) -> WeightRef {
        WeightRef {
            slot: slot.into(),
            name: "qkv".into(),
            src: "main".into(),
            optional: false,
            fallback: None,
            via,
            site: site.into(),
        }
    }
    fn run(ws: Vec<WeightRef>) -> konyok_core::Result<Vec<konyok_mdf::resolved::BoundWeight>> {
        let srcs =
            konyok_mdf::resolved::Sources::main(meta(&[]), tindex(&[("qkv", &[24, 8], F32)]));
        bind(&[node(ws)], &srcs, &Aliases::new())
    }
    fn two(a: Adapter, b: Adapter) -> konyok_core::Result<Vec<konyok_mdf::resolved::BoundWeight>> {
        run(vec![w("q", "s.q", vec![a]), w("k", "s.k", vec![b])])
    }

    #[test]
    fn two_takes_of_one_split_bind() {
        let b = two(split0(&["8", "16"], 0), split0(&["8", "16"], 1)).unwrap();
        assert_eq!(
            (b.len(), b[0].file.as_deref(), b[1].file.as_deref()),
            (2, Some("qkv"), Some("qkv"))
        );
    }

    #[test]
    fn the_tails_after_the_split_may_agree() {
        let ws = vec![
            w("q", "s.q", vec![split0(&["8", "16"], 0), dq("f32")]),
            w("k", "s.k", vec![split0(&["8", "16"], 1), dq("f32")]),
        ];
        assert_eq!(run(ws).unwrap().len(), 2);
    }

    #[test]
    fn three_slots_with_a_repeated_take_bind() {
        let ws = vec![
            w("q", "s.q", vec![split0(&["8", "16"], 0)]),
            w("k", "s.k", vec![split0(&["8", "16"], 1)]),
            w("v", "s.v", vec![split0(&["8", "16"], 1)]),
        ];
        assert_eq!(run(ws).unwrap().len(), 3);
    }

    #[test]
    fn equal_via_still_binds() {
        assert!(two(dq("f16"), dq("f16")).is_ok());
        assert!(run(vec![w("q", "s.q", vec![]), w("k", "s.k", vec![])]).is_ok());
    }

    #[test]
    fn splits_of_other_sizes_or_axes_conflict() {
        fails(two(split0(&["8", "16"], 0), split0(&["16", "8"], 1)));
        let ax1 = adp(serde_json::json!({"split": {"axis": 1, "sizes": ["8", "16"], "take": 1}}));
        fails(two(split0(&["8", "16"], 0), ax1));
    }

    #[test]
    fn a_split_and_no_adapter_conflict() {
        fails(run(vec![
            w("q", "s.q", vec![split0(&["8", "16"], 0)]),
            w("k", "s.k", vec![]),
        ]));
    }

    #[test]
    fn one_take_with_different_tails_conflicts() {
        let ws = vec![
            w("q", "s.q", vec![split0(&["8", "16"], 0), dq("f32")]),
            w("k", "s.k", vec![split0(&["8", "16"], 0)]),
        ];
        fails(run(ws));
    }

    #[test]
    fn other_adapters_keep_the_old_rule() {
        let rs = adp(serde_json::json!({"reshape": ["6", "32"]}));
        fails(two(adp(serde_json::json!({"transpose": true})), rs));
    }

    #[test]
    fn the_error_names_the_tensor_and_both_sites() {
        let e = fails(two(dq("f16"), dq("f32")));
        let t = e.to_string();
        assert!(
            t.contains("qkv") && t.contains("s.q") && t.contains("s.k"),
            "{t}"
        );
    }
}
