// SPDX-License-Identifier: Apache-2.0

//! 5T0: compose documents ( 2.3, D3-D5; C1-C4). One mod per task: `stream`
//! (5M01), `take` (5M02), `adapt` (5M03), `tok` (5M04), `resolve` (5M05).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::compose::At;
use konyok_mdf::resolved::{AttrVal, FlatNode, Segment, Val};
use m5::*;
use serde_json::json;

fn attr<'a>(n: &'a FlatNode, k: &str) -> Option<&'a AttrVal> {
    n.attrs.iter().find(|(a, _)| a == k).map(|(_, v)| v)
}

mod stream {
    use super::*;
    use konyok_mdf::compose::{carried, stream};

    #[test]
    fn the_toy_llama_carries_x() {
        assert_eq!(stream(&toy_r()).unwrap(), "x");
    }

    #[test]
    fn a_second_name_between_layers_is_not_the_stream() {
        assert_eq!(stream(&ds_r()).unwrap(), "x");
    }

    #[test]
    fn one_layer_and_two_layers() {
        assert_eq!(stream(&chain(1, None)).unwrap(), "x");
        assert_eq!(stream(&chain(2, None)).unwrap(), "x");
    }

    #[test]
    fn tokens_is_never_carried() {
        let mut r = chain(2, None);
        for n in r.nodes.iter_mut().filter(|n| n.segment == Segment::Layers) {
            n.ins.push("tokens".into());
        }
        assert_eq!(stream(&r).unwrap(), "x");
    }

    #[test]
    fn a_graph_that_carries_nothing_is_refused() {
        let ns = vec![
            nd("embed", Segment::Pre, None, &["tokens"], &["x"]),
            nd("blk", Segment::Layers, Some(0), &["tokens"], &["y"]),
            nd("out", Segment::Post, None, &["y"], &["logits"]),
        ];
        fails(stream(&rs(ns, 1)));
    }

    #[test]
    fn two_carried_names_are_listed() {
        let e = fails(stream(&chain(2, Some("skip"))));
        let t = e.to_string();
        assert!(t.contains("skip") && t.contains('x'), "{t}");
    }

    #[test]
    fn carried_is_read_before_written_without_tokens() {
        let ns = vec![
            nd("a", Segment::Pre, None, &["tokens", "p"], &["y"]),
            nd("b", Segment::Pre, None, &["y", "z"], &["z"]),
            nd("c", Segment::Pre, None, &["z", "q"], &["q"]),
        ];
        let got: Vec<String> = carried(&ns).into_iter().collect();
        assert_eq!(got, ["p", "q", "z"]);
    }

    #[test]
    fn carried_ignores_what_is_written_first() {
        let ns = vec![
            nd("a", Segment::Pre, None, &["tokens"], &["y"]),
            nd("b", Segment::Pre, None, &["y"], &["y"]),
        ];
        assert!(carried(&ns).is_empty());
        assert!(carried(&[]).is_empty());
    }
}

mod take {
    use super::*;
    use konyok_mdf::compose::{PartRef, take};
    use konyok_mdf::resolved::StateTy;

    fn part(src: &str, segment: Segment, layers: Option<(u32, u32)>) -> PartRef {
        PartRef {
            src: src.into(),
            segment,
            layers,
        }
    }
    fn names(ns: &[FlatNode]) -> Vec<&String> {
        ns.iter()
            .flat_map(|n| n.ins.iter().chain(&n.outs))
            .collect()
    }

    #[test]
    fn pre_renames_the_stream() {
        let (r, mut at) = (ds_r(), At::default());
        let ns = take(&r, &part("a", Segment::Pre, None), "x", &mut at).unwrap();
        assert!(!ns.is_empty() && ns.iter().all(|n| n.segment == Segment::Pre));
        assert_eq!(
            (&ns[0].ins, &ns[0].outs),
            (&strs(&["tokens"]), &strs(&["stream"]))
        );
        assert!(ns.iter().flat_map(|n| &n.weights).all(|w| w.src == "a"));
        assert_eq!(at.layer, 0);
    }

    #[test]
    fn layers_get_composed_indices_kinds_and_states() {
        let (r, mut at) = (ds_r(), At::default());
        let ns = take(&r, &part("a", Segment::Layers, Some((0, 2))), "x", &mut at).unwrap();
        let ls: Vec<u32> = ns.iter().filter_map(|n| n.layer).collect();
        assert!(ls.contains(&0) && ls.contains(&1) && ls.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(
            (at.layer, at.kinds.as_slice()),
            (2, &strs(&["first", "next"])[..])
        );
        assert_eq!(at.states.len(), 2);
        for (j, st) in at.states.iter().enumerate() {
            assert!(st.id.starts_with(&format!("{j}.")), "{}", st.id);
            assert_eq!(
                (st.layer, &st.ty),
                (
                    Some(j as u32),
                    &StateTy::Kv {
                        heads: 2,
                        dim: 4,
                        round: None
                    }
                )
            );
        }
        let used: Vec<&String> = ns.iter().filter_map(|n| n.state.as_ref()).collect();
        assert!(used.iter().all(|u| at.states.iter().any(|s| &&s.id == u)));
    }

    #[test]
    fn a_part_in_the_middle_keeps_source_names_and_takes_composed_indices() {
        let (r, mut at) = (
            ds_r(),
            At {
                layer: 5,
                ..At::default()
            },
        );
        let ns = take(&r, &part("a", Segment::Layers, Some((1, 2))), "x", &mut at).unwrap();
        assert!(
            ns.iter()
                .all(|n| n.layer == Some(5) && n.kind.as_deref() == Some("next"))
        );
        let ws: Vec<_> = ns.iter().flat_map(|n| &n.weights).collect();
        assert!(
            ws.iter().any(|w| w.name == "blk.1.attn_norm.weight"),
            "source index kept"
        );
        assert!(ws.iter().all(|w| w.site.starts_with("layers.5.")), "{ws:?}");
        assert_eq!(
            (
                at.layer,
                at.kinds.as_slice(),
                at.states[0].id.starts_with("5.")
            ),
            (6, &strs(&["next"])[..], true)
        );
    }

    #[test]
    fn a_layer_taken_twice_has_two_states() {
        let (r, mut at) = (ds_r(), At::default());
        let p = part("a", Segment::Layers, Some((0, 1)));
        let one = take(&r, &p, "x", &mut at).unwrap();
        let two = take(&r, &p, "x", &mut at).unwrap();
        assert_eq!(at.states.len(), 2);
        assert_ne!(at.states[0].id, at.states[1].id);
        let w = |ns: &[FlatNode]| -> Vec<String> {
            ns.iter()
                .flat_map(|n| n.weights.iter().map(|w| w.name.clone()))
                .collect()
        };
        assert_eq!(w(&one), w(&two));
        assert!(one.iter().all(|n| n.layer == Some(0)) && two.iter().all(|n| n.layer == Some(1)));
    }

    #[test]
    fn every_other_name_is_scoped_to_the_run() {
        let r = ds_r();
        for run in [0u32, 3] {
            let mut at = At {
                run,
                ..At::default()
            };
            let ns = take(&r, &part("a", Segment::Layers, Some((0, 2))), "x", &mut at).unwrap();
            let pre = format!("r{run}:");
            for n in names(&ns) {
                assert!(
                    n == "stream" || n == "tokens" || n == "logits" || n.starts_with(&pre),
                    "{n}"
                );
            }
            assert!(
                names(&ns).iter().any(|n| **n == format!("{pre}hc")),
                "the second name is kept, renamed"
            );
        }
    }

    #[test]
    fn post_reads_the_stream_and_writes_logits() {
        let (r, mut at) = (ds_r(), At::default());
        let ns = take(&r, &part("a", Segment::Post, None), "x", &mut at).unwrap();
        assert!(ns.iter().all(|n| n.segment == Segment::Post));
        let all = names(&ns);
        assert!(all.iter().any(|n| *n == "stream") && all.iter().any(|n| *n == "logits"));
        assert!(!all.iter().any(|n| *n == "x"));
    }

    #[test]
    fn weights_point_at_the_taken_source() {
        let (r, mut at) = (ds_r(), At::default());
        let ns = take(&r, &part("z", Segment::Layers, Some((0, 2))), "x", &mut at).unwrap();
        assert!(ns.iter().flat_map(|n| &n.weights).all(|w| w.src == "z"));
    }

    #[test]
    fn a_range_past_the_layer_count_is_refused() {
        let (r, mut at) = (ds_r(), At::default());
        for range in [(0, 3), (1, 0), (3, 4), (2, 1)] {
            fails(take(
                &r,
                &part("a", Segment::Layers, Some(range)),
                "x",
                &mut at,
            ));
        }
    }

    #[test]
    fn an_empty_range_at_the_end_takes_nothing() {
        let (r, mut at) = (ds_r(), At::default());
        let ns = take(&r, &part("a", Segment::Layers, Some((2, 2))), "x", &mut at).unwrap();
        assert!(ns.is_empty());
        assert_eq!((at.layer, at.states.len(), at.kinds.len()), (0, 0, 0));
    }

    #[test]
    fn layers_without_a_range_are_refused() {
        let (r, mut at) = (ds_r(), At::default());
        fails(take(&r, &part("a", Segment::Layers, None), "x", &mut at));
    }
}

mod adapt {
    use super::*;
    use konyok_mdf::compose::lower;
    use konyok_mdf::schema::{AdaptKind as K, NormKind, TensorSpec};

    fn glue() -> TensorSpec {
        serde_json::from_value(json!({"name": "a2c.weight", "src": "g"})).unwrap()
    }
    fn at() -> At {
        At::default()
    }
    fn as_f64(a: Option<&AttrVal>) -> Option<f64> {
        match a? {
            AttrVal::Val(v) => v.as_f64(),
            AttrVal::Lit(t) => t.parse().ok(),
        }
    }

    #[test]
    fn identity_is_an_id_node() {
        let ns = lower(K::Identity, None, None, None, 0, &at()).unwrap();
        assert_eq!(ns.len(), 1);
        assert_eq!((ns[0].op.as_str(), ns[0].id.as_str()), ("id", "adapt0"));
        assert_eq!(
            (&ns[0].ins, &ns[0].outs),
            (&strs(&["stream"]), &strs(&["stream"]))
        );
    }

    #[test]
    fn linear_takes_its_weight_from_any_source() {
        let ns = lower(K::Linear, Some(&glue()), Some(12), None, 1, &at()).unwrap();
        assert_eq!(
            (ns.len(), ns[0].op.as_str(), ns[0].id.as_str()),
            (1, "linear", "adapt1")
        );
        let w = &ns[0].weights;
        assert_eq!(
            (
                w.len(),
                w[0].slot.as_str(),
                w[0].name.as_str(),
                w[0].src.as_str()
            ),
            (1, "w", "a2c.weight", "g")
        );
        assert_eq!(as_f64(attr(&ns[0], "out")), Some(12.0));
    }

    #[test]
    fn a_norm_follows_as_a_plain_rms_norm() {
        let ns = lower(
            K::Linear,
            Some(&glue()),
            Some(12),
            Some(NormKind::Rms),
            2,
            &at(),
        )
        .unwrap();
        assert_eq!(ns.len(), 2);
        assert_eq!(
            (ns[1].op.as_str(), ns[1].id.as_str()),
            ("rms_norm", "adapt2_norm")
        );
        assert!(ns[1].weights.is_empty(), "no gain");
        assert!((as_f64(attr(&ns[1], "eps")).unwrap() - 1e-6).abs() < 1e-12);
        assert_eq!(
            (&ns[1].ins, &ns[1].outs),
            (&strs(&["stream"]), &strs(&["stream"]))
        );
    }

    #[test]
    fn pad_slice_and_lanes_are_adapt_nodes_without_a_weight() {
        for k in [K::Pad, K::Slice, K::Lanes] {
            let ns = lower(k, None, Some(16), None, 0, &at()).unwrap();
            assert_eq!((ns.len(), ns[0].op.as_str()), (1, "adapt"), "{k:?}");
            assert!(ns[0].weights.is_empty());
            assert_eq!(as_f64(attr(&ns[0], "to")), Some(16.0));
            assert!(attr(&ns[0], "kind").is_some());
        }
    }

    #[test]
    fn the_kind_is_not_lost() {
        let kinds: Vec<_> = [K::Pad, K::Slice, K::Lanes]
            .into_iter()
            .map(|k| {
                format!(
                    "{:?}",
                    attr(&lower(k, None, Some(4), None, 0, &at()).unwrap()[0], "kind")
                )
            })
            .collect();
        assert!(
            kinds[0] != kinds[1] && kinds[1] != kinds[2] && kinds[0] != kinds[2],
            "{kinds:?}"
        );
    }

    #[test]
    fn linear_needs_a_weight_with_a_source_and_a_target() {
        fails(lower(K::Linear, None, Some(12), None, 0, &at()));
        fails(lower(K::Linear, Some(&glue()), None, None, 0, &at()));
        let bare: TensorSpec = serde_json::from_value(json!("a2c.weight")).unwrap();
        fails(lower(K::Linear, Some(&bare), Some(12), None, 0, &at()));
    }

    #[test]
    fn pad_slice_and_lanes_need_a_target() {
        for k in [K::Pad, K::Slice, K::Lanes] {
            fails(lower(k, None, None, None, 0, &at()));
        }
    }

    #[test]
    fn a_target_that_is_not_positive_is_refused() {
        for to in [0, -8] {
            fails(lower(K::Pad, None, Some(to), None, 0, &at()));
            fails(lower(K::Linear, Some(&glue()), Some(to), None, 0, &at()));
        }
    }

    #[test]
    fn vocab_is_unsupported() {
        fails_with(
            lower(K::Vocab, None, None, None, 0, &at()),
            ErrorKind::Unsupported,
            "",
        );
    }
}

mod tok {
    use super::*;
    use konyok_mdf::compose::{check, vocab_hash};
    use konyok_mdf::resolved::{SourceIx, Sources};
    use std::collections::BTreeMap;

    fn srcs(words: &[(&str, Option<&[&str]>)]) -> Sources {
        Sources(
            words
                .iter()
                .map(|(id, w)| {
                    let m = match w {
                        Some(w) => meta(&[("tokenizer.ggml.tokens", vocab(w))]),
                        None => meta(&[]),
                    };
                    (
                        id.to_string(),
                        SourceIx {
                            meta: m,
                            ..Default::default()
                        },
                    )
                })
                .collect::<BTreeMap<_, _>>(),
        )
    }
    fn doc(tokenizer: Option<&str>, parts: serde_json::Value) -> konyok_mdf::Mdf {
        let mut v =
            json!({"mdf": 1, "opset": 1, "id": "t", "family": "causal_lm", "compose": parts});
        if let Some(t) = tokenizer {
            v["tokenizer"] = json!(t);
        }
        mdf(v)
    }
    const V: &[&str] = &["<s>", "a", "b"];
    const W: &[&str] = &["<s>", "a", "c"];

    #[test]
    fn the_hash_is_sha256_of_the_token_list() {
        let m = meta(&[("tokenizer.ggml.tokens", vocab(V))]);
        let want = konyok_loader::source::sha256_hex(
            serde_json::to_string(&json!(["<s>", "a", "b"]))
                .unwrap()
                .as_bytes(),
        );
        assert_eq!(vocab_hash(&m), Some(want));
    }

    #[test]
    fn the_hash_is_absent_without_a_token_array() {
        assert_eq!(vocab_hash(&meta(&[])), None);
        assert_eq!(
            vocab_hash(&meta(&[("tokenizer.ggml.tokens", s("x"))])),
            None
        );
    }

    #[test]
    fn equal_lists_hash_equal_and_order_matters() {
        let h = |w: &[&str]| vocab_hash(&meta(&[("tokenizer.ggml.tokens", vocab(w))])).unwrap();
        assert_eq!(h(V), h(V));
        assert_ne!(h(V), h(W));
        assert_ne!(h(V), h(&["a", "<s>", "b"]));
        assert_eq!(h(V).len(), 64);
    }

    #[test]
    fn pre_and_post_must_share_the_owners_vocabulary() {
        let s = srcs(&[("a", Some(V)), ("b", Some(V))]);
        let d = doc(
            Some("a"),
            json!([{"take": "a.pre"}, {"take": "b.layers", "range": [0, 1]}, {"take": "b.post"}]),
        );
        assert_eq!(check(&d, &s).unwrap(), "a");
    }

    #[test]
    fn a_post_from_another_vocabulary_is_refused_with_both_hashes() {
        let s = srcs(&[("a", Some(V)), ("b", Some(W))]);
        let d = doc(Some("a"), json!([{"take": "a.pre"}, {"take": "b.post"}]));
        let e = fails(check(&d, &s)).to_string();
        let h = |m: &Sources, id: &str| vocab_hash(&m.0[id].meta).unwrap();
        assert!(e.contains(&h(&s, "a")) && e.contains(&h(&s, "b")), "{e}");
    }

    #[test]
    fn a_pre_from_another_vocabulary_is_refused() {
        let s = srcs(&[("a", Some(V)), ("b", Some(W))]);
        let d = doc(Some("a"), json!([{"take": "b.pre"}, {"take": "a.post"}]));
        fails(check(&d, &s));
    }

    #[test]
    fn layers_alone_may_come_from_any_vocabulary() {
        let s = srcs(&[("a", Some(V)), ("b", Some(W))]);
        let d = doc(
            Some("a"),
            json!([{"take": "a.pre"}, {"take": "b.layers", "range": [0, 1]}, {"take": "a.post"}]),
        );
        assert_eq!(check(&d, &s).unwrap(), "a");
    }

    #[test]
    fn the_owner_need_not_be_the_first_source() {
        let s = srcs(&[("a", Some(V)), ("b", Some(V))]);
        let d = doc(Some("b"), json!([{"take": "a.pre"}, {"take": "a.post"}]));
        assert_eq!(check(&d, &s).unwrap(), "b");
    }

    #[test]
    fn the_owner_must_exist_and_have_a_vocabulary() {
        let s = srcs(&[("a", Some(V)), ("b", None)]);
        let parts = json!([{"take": "a.pre"}, {"take": "a.post"}]);
        fails(check(&doc(Some("b"), parts.clone()), &s));
        fails(check(&doc(Some("zz"), parts.clone()), &s));
        fails(check(&doc(None, parts), &s));
    }

    #[test]
    fn a_pre_from_a_source_without_a_vocabulary_is_refused() {
        let s = srcs(&[("a", Some(V)), ("b", None)]);
        fails(check(
            &doc(Some("a"), json!([{"take": "b.pre"}, {"take": "a.post"}])),
            &s,
        ));
    }
}

mod resolve {
    use super::*;
    use konyok_mdf::compose::{Composed, is_compose, resolve};
    use konyok_mdf::resolved::{SourceIx, Sources};

    fn go(doc: konyok_mdf::Node) -> konyok_core::Result<Composed> {
        resolve(doc, &srcs3(), &lookup, &[], &LIM)
    }
    fn parts_ok() -> serde_json::Value {
        json!([
            {"take": "a.pre"},
            {"take": "a.layers", "range": [0, 1]},
            {"adapt": "linear", "w": {"name": "a2c.weight", "src": "g"}, "to": "b.n_embd", "norm": "rms"},
            {"take": "b.layers", "range": [0, 1]},
            {"adapt": "linear", "w": {"name": "c2a.weight", "src": "g"}, "to": "a.n_embd"},
            {"take": "a.layers", "range": [1, 2]},
            {"take": "a.post"}
        ])
    }
    fn with(mut d: konyok_mdf::Node, k: &str, v: serde_json::Value) -> konyok_mdf::Node {
        let konyok_mdf::Node::Map(m) = &mut d else {
            panic!()
        };
        m.retain(|(x, _)| x != k);
        m.push((k.into(), node(v)));
        d
    }
    fn ds_srcs() -> Sources {
        let mut s = srcs3();
        s.0.insert("a".into(), ds_ix());
        s
    }
    fn ds_lookup(id: &str, _: &SourceIx, _: Option<&str>) -> konyok_core::Result<konyok_mdf::Node> {
        Ok(if id == "a" {
            node(ds_json())
        } else {
            toy_doc()
        })
    }

    #[test]
    fn example_c_in_small() {
        let c = go(compose_doc(parts_ok())).unwrap();
        assert_eq!((c.r.id.as_str(), c.tokenizer.as_str()), ("franken", "a"));
        assert_eq!(c.parts.keys().collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(c.r.hparams.get("a.n_embd"), Some(&Val::Int(8)));
        assert_eq!(c.r.hparams.get("b.n_embd"), Some(&Val::Int(12)));
        assert_eq!(c.r.kinds.len(), 3);
        assert!(c.r.nodes.last().unwrap().outs.iter().any(|o| o == "logits"));
        assert!(
            c.r.weights
                .iter()
                .any(|w| w.src == "g" && w.file.as_deref() == Some("a2c.weight"))
        );
        assert!(
            c.r.weights
                .iter()
                .any(|w| w.src == "g" && w.file.as_deref() == Some("c2a.weight"))
        );
        assert_eq!(c.r.sha256.len(), 64);
    }

    #[test]
    fn seams_sit_between_parts_and_carry_the_lowered_adapt_nodes() {
        let c = go(compose_doc(parts_ok())).unwrap();
        assert_eq!(c.seams.len(), 4);
        let s0 = &c.seams[0];
        assert_eq!(
            (s0.from.segment, s0.to.segment, s0.to.layers),
            (Segment::Pre, Segment::Layers, Some((0, 1)))
        );
        assert!(s0.adapt.is_empty());
        let s1 = &c.seams[1];
        assert_eq!((s1.from.src.as_str(), s1.to.src.as_str()), ("a", "b"));
        assert!(s1.adapt.len() >= 2, "linear + norm");
        assert!(c.r.nodes[s1.adapt.start].id.starts_with("adapt"));
        assert_eq!(c.r.nodes[s1.node].layer, Some(1));
        assert_eq!(c.seams[3].to.segment, Segment::Post);
    }

    #[test]
    fn composed_layers_are_numbered_in_order() {
        let c = go(compose_doc(parts_ok())).unwrap();
        let mut ls: Vec<u32> = c.r.nodes.iter().filter_map(|n| n.layer).collect();
        ls.dedup();
        assert_eq!(ls, [0, 1, 2]);
    }

    #[test]
    fn the_identity_law_at_the_header() {
        let parts = json!([{"take": "a.pre"}, {"take": "a.layers", "range": [0, 1]}, {"take": "a.layers", "range": [1, 2]}, {"take": "a.post"}]);
        let c = go(compose_doc(parts)).unwrap();
        let plain = toy_r();
        let ops = |r: &konyok_mdf::Resolved| {
            r.nodes
                .iter()
                .map(|n| (n.op.clone(), n.layer))
                .collect::<Vec<_>>()
        };
        assert_eq!(ops(&c.r), ops(&plain));
        let names =
            |r: &konyok_mdf::Resolved| r.weights.iter().map(|w| w.file.clone()).collect::<Vec<_>>();
        assert_eq!(names(&c.r), names(&plain));
        assert_eq!(c.seams.len(), 3);
    }

    #[test]
    fn the_hash_follows_the_document() {
        let a = go(compose_doc(parts_ok())).unwrap().r.sha256;
        assert_eq!(a, go(compose_doc(parts_ok())).unwrap().r.sha256);
        let mut p = parts_ok();
        p[5]["range"] = json!([0, 1]);
        assert_ne!(a, go(compose_doc(p)).unwrap().r.sha256);
    }

    #[test]
    fn quirks_in_a_compose_document_are_refused() {
        let d = with(
            compose_doc(parts_ok()),
            "quirks",
            json!([{"id": "q", "when": {"all": []}, "do": []}]),
        );
        fails(go(d));
    }

    #[test]
    fn graph_and_family_must_fit() {
        let g = with(
            compose_doc(parts_ok()),
            "graph",
            json!([{"op": "id", "in": "tokens", "out": "x"}]),
        );
        fails(go(g));
        let e = with(compose_doc(parts_ok()), "family", json!("encoder"));
        fails(go(e));
    }

    #[test]
    fn a_second_pre_is_refused() {
        let p = json!([{"take": "a.pre"}, {"take": "a.pre"}, {"take": "a.layers", "range": [0, 2]}, {"take": "a.post"}]);
        fails(go(compose_doc(p)));
    }

    #[test]
    fn pre_comes_first_and_post_comes_last() {
        for p in [
            json!([{"take": "a.layers", "range": [0, 2]}, {"take": "a.post"}]),
            json!([{"take": "a.pre"}, {"take": "a.layers", "range": [0, 2]}]),
            json!([{"take": "a.pre"}, {"take": "a.post"}, {"take": "a.layers", "range": [0, 2]}]),
            json!([{"take": "a.layers", "range": [0, 2]}, {"take": "a.pre"}, {"take": "a.post"}]),
        ] {
            fails(go(compose_doc(p)));
        }
    }

    #[test]
    fn a_stale_name_across_a_run_is_refused_and_listed() {
        let run = |p| resolve(compose_doc(p), &ds_srcs(), &ds_lookup, &[], &LIM);
        let split = json!([{"take": "a.pre"}, {"take": "a.layers", "range": [0, 1]}, {"adapt": "identity"},
            {"take": "a.layers", "range": [1, 2]}, {"take": "a.post"}]);
        let e = fails(run(split)).to_string();
        assert!(e.contains("hc"), "{e}");
        let one = json!([{"take": "a.pre"}, {"take": "a.layers", "range": [0, 1]},
            {"take": "a.layers", "range": [1, 2]}, {"take": "a.post"}]);
        run(one).unwrap();
        let skip =
            json!([{"take": "a.pre"}, {"take": "a.layers", "range": [1, 2]}, {"take": "a.post"}]);
        fails(run(skip));
    }

    #[test]
    fn another_vocabulary_on_the_post_is_refused() {
        let mut s = srcs3();
        s.0.insert("b".into(), toy_ix(12, &["<s>", "x", "y", "z"]));
        let p =
            json!([{"take": "a.pre"}, {"take": "b.layers", "range": [0, 1]}, {"take": "b.post"}]);
        fails(resolve(compose_doc(p), &s, &lookup, &[], &LIM));
    }

    #[test]
    fn a_range_past_the_layer_count_is_refused() {
        for r in [json!([1, 3]), json!([0, 5]), json!([2, 1]), json!([-1, 1])] {
            let p =
                json!([{"take": "a.pre"}, {"take": "a.layers", "range": r}, {"take": "a.post"}]);
            fails(go(compose_doc(p)));
        }
    }

    #[test]
    fn an_unknown_source_or_segment_is_refused() {
        for t in ["z.pre", "a.middle", "a"] {
            let p = json!([{"take": t}, {"take": "a.layers", "range": [0, 2]}, {"take": "a.post"}]);
            fails(go(compose_doc(p)));
        }
    }

    #[test]
    fn adapt_vocab_is_unsupported() {
        let p = json!([{"take": "a.pre"}, {"adapt": "vocab"}, {"take": "a.layers", "range": [0, 2]}, {"take": "a.post"}]);
        fails_with(go(compose_doc(p)), ErrorKind::Unsupported, "");
    }

    #[test]
    fn the_tokenizer_owner_is_required() {
        let d = with(compose_doc(parts_ok()), "tokenizer", json!("zz"));
        fails(go(d));
    }

    #[test]
    fn a_lookup_error_is_the_error() {
        let e = resolve(
            compose_doc(parts_ok()),
            &srcs3(),
            &|_, _, _| Err(konyok_core::Error::NotFound("no mdf".into())),
            &[],
            &LIM,
        );
        fails_with(e, ErrorKind::NotFound, "no mdf");
    }

    #[test]
    fn is_compose_means_a_non_empty_list() {
        assert!(is_compose(&compose_doc(parts_ok())));
        assert!(!is_compose(&toy_doc()));
        assert!(!is_compose(&node(json!({"compose": []}))));
    }
}
