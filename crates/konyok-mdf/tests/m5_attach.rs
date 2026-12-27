// SPDX-License-Identifier: Apache-2.0

//! 5T0: attachments resolved ( 2.3, D9; C6 header part). One mod per task:
//! `opts` (5A01), `taps` (5A02), `resolve` (5A03).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_mdf::node::Node;
use konyok_mdf::resolved::Val;
use konyok_mdf::schema::{Attach, AttachKind as K, OrdMap};
use m5::*;
use serde_json::json;

fn raw(pairs: serde_json::Value) -> OrdMap<Node> {
    OrdMap(
        pairs
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), node(v.clone())))
            .collect(),
    )
}
fn attach(v: serde_json::Value) -> Attach {
    serde_json::from_value(v).unwrap()
}
fn sib() -> serde_json::Value {
    json!({"sibling": "x-*.gguf"})
}
/// A drafter MDF: the toy llama, `family: drafter`, an hparam `block` of 5.
fn drafter_doc() -> Node {
    let mut v = toy_json();
    v["id"] = json!("dflash");
    v["family"] = json!("drafter");
    v["hparams"]["block"] = json!({"value": 5});
    node(v)
}
/// A vision MDF over no graph: `preprocess.max_tokens` 256.
fn vision_doc() -> Node {
    node(
        json!({"mdf": 1, "opset": 1, "id": "vis", "family": "vision", "graph": [],
        "preprocess": {"patch": 14, "merge": 2, "plan": "smart_resize", "min_pixels": 3136, "max_pixels": 1003520,
            "max_tokens": 256, "resize": {"filter": "bicubic"}, "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}}}),
    )
}
fn part_with(kind: K) -> konyok_mdf::Resolved {
    let ix = toy_ix(8, &WORDS);
    match kind {
        K::Vision => resolve_in(vision_doc(), &ix),
        _ => resolve_in(drafter_doc(), &ix),
    }
}

mod opts {
    use super::*;
    use konyok_mdf::attach::{decls, opts};

    fn go(
        kind: K,
        o: serde_json::Value,
        part: Option<&konyok_mdf::Resolved>,
    ) -> konyok_core::Result<std::collections::BTreeMap<String, Val>> {
        opts(kind, &raw(o), part, &LIM)
    }

    #[test]
    fn drafter_block_defaults_to_the_parts_hparam() {
        let p = part_with(K::Drafter);
        assert_eq!(
            go(K::Drafter, json!({}), Some(&p)).unwrap()["block"],
            Val::Int(5)
        );
    }

    #[test]
    fn an_explicit_value_wins_and_is_typed() {
        let p = part_with(K::Drafter);
        let o = go(K::Drafter, json!({"block": 3}), Some(&p)).unwrap();
        assert_eq!(o.len(), 1);
        assert_eq!(o["block"], Val::Int(3));
    }

    #[test]
    fn a_value_out_of_range_is_refused() {
        let p = part_with(K::Drafter);
        for b in [0, 17, -1, 1_i64 << 40] {
            fails(go(K::Drafter, json!({ "block": b }), Some(&p)));
        }
    }

    #[test]
    fn a_value_of_the_wrong_type_is_refused() {
        let p = part_with(K::Drafter);
        for b in [json!("4"), json!(2.5), json!([4]), json!(true), json!({})] {
            fails(go(K::Drafter, json!({ "block": b }), Some(&p)));
        }
    }

    #[test]
    fn an_unknown_key_is_refused_even_if_another_kind_has_it() {
        let p = part_with(K::Drafter);
        fails(go(K::Drafter, json!({"nope": 1}), Some(&p)));
        fails(go(K::Drafter, json!({"vocab": "full"}), Some(&p)));
        fails(go(K::Mtp, json!({"block": 2}), Some(&p)));
    }

    #[test]
    fn mtp_vocab_defaults_to_full_and_takes_a_word() {
        let p = part_with(K::Mtp);
        assert_eq!(
            go(K::Mtp, json!({}), Some(&p)).unwrap()["vocab"],
            Val::Str("full".into())
        );
        assert_eq!(
            go(K::Mtp, json!({"vocab": "sub"}), Some(&p)).unwrap()["vocab"],
            Val::Str("sub".into())
        );
        fails(go(K::Mtp, json!({"vocab": "half"}), Some(&p)));
        fails(go(K::Mtp, json!({"vocab": 1}), Some(&p)));
    }

    #[test]
    fn vision_max_tokens_defaults_to_the_preprocess_value_and_is_bounded() {
        let p = part_with(K::Vision);
        assert_eq!(
            go(K::Vision, json!({}), Some(&p)).unwrap()["max_tokens"],
            Val::Int(256)
        );
        assert_eq!(
            go(K::Vision, json!({"max_tokens": 64}), Some(&p)).unwrap()["max_tokens"],
            Val::Int(64)
        );
        let top = LIM.max_image_tokens as i64;
        assert!(go(K::Vision, json!({ "max_tokens": top }), Some(&p)).is_ok());
        for b in [0, top + 1] {
            fails(go(K::Vision, json!({ "max_tokens": b }), Some(&p)));
        }
    }

    /// Vision `begin` / `end` / `pad` (O amendment, 3v): the text before an image, after it, and the
    /// placeholder (V12-21 tokenizes them with special tokens into konyok_media `lead`, `tail`, `pad`);
    /// strings of at most 64 bytes, default "" (none: no text; pad = the inject token's id).
    #[test]
    fn vision_begin_end_pad_are_short_strings_default_empty() {
        let p = part_with(K::Vision);
        let o = go(K::Vision, json!({}), Some(&p)).unwrap();
        for k in ["begin", "end", "pad"] {
            assert_eq!(o[k], Val::Str(String::new()), "{k}");
        }
        let o = go(
            K::Vision,
            json!({"begin": "<|image>", "end": "<image|>", "pad": "<|image|>"}),
            Some(&p),
        )
        .unwrap();
        assert_eq!(o["begin"], Val::Str("<|image>".into()));
        assert_eq!(o["end"], Val::Str("<image|>".into()));
        assert_eq!(o["pad"], Val::Str("<|image|>".into()));
        assert_eq!(o["max_tokens"], Val::Int(256));
        for bad in [
            json!({"begin": 1}),
            json!({"pad": true}),
            json!({"end": "x".repeat(65)}),
        ] {
            fails(go(K::Vision, bad, Some(&p)));
        }
        assert!(go(K::Vision, json!({"end": "x".repeat(64)}), Some(&p)).is_ok());
    }

    #[test]
    fn lora_scale_is_a_bounded_finite_float() {
        assert_eq!(
            go(K::Lora, json!({"scale": 0.5}), None).unwrap()["scale"],
            Val::Float(0.5)
        );
        for b in [json!(17.0), json!(-0.5), json!("1")] {
            fails(go(K::Lora, json!({ "scale": b }), None));
        }
        let nan = OrdMap(vec![("scale".to_string(), Node::Float(f64::NAN))]);
        fails(opts(K::Lora, &nan, None, &LIM));
    }

    #[test]
    fn a_default_that_needs_a_part_fails_without_one() {
        fails(go(K::Drafter, json!({}), None));
        fails(go(K::Vision, json!({}), None));
        assert!(go(K::Drafter, json!({"block": 2}), None).is_ok());
    }

    #[test]
    fn decls_name_the_typed_opts() {
        let names = |k| decls(k).iter().map(|d| d.name).collect::<Vec<_>>();
        assert_eq!(
            (names(K::Drafter), names(K::Mtp)),
            (["block"].to_vec(), ["vocab"].to_vec())
        );
        assert_eq!(
            (names(K::Vision), names(K::Lora)),
            (
                ["max_tokens", "begin", "end", "pad"].to_vec(),
                ["scale"].to_vec()
            )
        );
    }
}

mod taps {
    use super::*;
    use konyok_mdf::attach::taps;

    fn go(kind: &str, t: serde_json::Value, l: usize) -> konyok_core::Result<Vec<u32>> {
        taps(
            &attach(json!({"kind": kind, "src": sib(), "taps": t})),
            &host(l),
            &LIM,
        )
    }

    #[test]
    fn literals_pass() {
        assert_eq!(
            go("drafter", json!([37, 38, 39]), 40).unwrap(),
            [37, 38, 39]
        );
        assert_eq!(go("drafter", json!(["1", "5"]), 40).unwrap(), [1, 5]);
    }

    #[test]
    fn expressions_read_the_hosts_hparams() {
        assert_eq!(
            go(
                "drafter",
                json!(["n_layer - 3", "n_layer-2", "n_layer / 2 + 19"]),
                40
            )
            .unwrap(),
            [37, 38, 39]
        );
    }

    #[test]
    fn a_tap_at_or_past_the_layer_count_is_refused() {
        fails(go("drafter", json!([40]), 40));
        fails(go("drafter", json!(["n_layer"]), 40));
        fails(go("drafter", json!([1, 2]), 2));
        assert!(go("drafter", json!([39]), 40).is_ok());
    }

    #[test]
    fn a_negative_tap_is_refused() {
        fails(go("drafter", json!([-1]), 40));
        fails(go("drafter", json!(["n_layer - 41"]), 40));
    }

    #[test]
    fn taps_must_rise_strictly() {
        fails(go("drafter", json!([3, 3]), 40));
        fails(go("drafter", json!([5, 4]), 40));
    }

    #[test]
    fn sixteen_taps_pass_and_seventeen_do_not() {
        let up = |n: u32| json!((0..n).collect::<Vec<_>>());
        assert_eq!(go("drafter", up(16), 40).unwrap().len(), 16);
        fails(go("drafter", up(17), 40));
    }

    #[test]
    fn only_a_drafter_has_taps() {
        for k in ["mtp", "vision", "lora"] {
            fails(go(k, json!([1]), 40));
            assert!(go(k, json!([]), 40).unwrap().is_empty());
        }
    }

    #[test]
    fn an_unknown_name_or_a_division_by_zero_is_refused() {
        fails(go("drafter", json!(["nope - 1"]), 40));
        fails(go("drafter", json!(["n_layer / 0"]), 40));
        fails(go("drafter", json!([2.5]), 40));
    }
}

mod resolve {
    use super::*;
    use konyok_mdf::attach::{AttachPlan, resolve};
    use konyok_mdf::resolved::{SourceIx, Sources};
    use std::cell::RefCell;

    fn mdf_with(attach: serde_json::Value) -> konyok_mdf::Mdf {
        mdf(
            json!({"mdf": 1, "opset": 1, "id": "host", "family": "causal_lm", "graph": [], "attach": attach}),
        )
    }
    fn srcs(ids: &[&str]) -> Sources {
        let mut s = Sources::main(meta(&[]), Default::default());
        for id in ids {
            s.0.insert(id.to_string(), toy_ix(8, &WORDS));
        }
        s
    }
    type Calls = RefCell<Vec<(String, Option<String>)>>;
    fn run(
        m: &konyok_mdf::Mdf,
        s: &Sources,
        l: usize,
        calls: &Calls,
    ) -> konyok_core::Result<Vec<AttachPlan>> {
        let look = |id: &str, _: &SourceIx, mdf: Option<&str>| {
            calls
                .borrow_mut()
                .push((id.to_string(), mdf.map(String::from)));
            Ok(if mdf == Some("vis") {
                vision_doc()
            } else if mdf == Some("plain") {
                toy_doc()
            } else {
                drafter_doc()
            })
        };
        resolve(&host(l), m, s, &look, &LIM)
    }

    #[test]
    fn a_drafter_with_taps_and_default_opts() {
        let m = mdf_with(
            json!({"draft": {"kind": "drafter", "src": sib(), "mdf": "dflash", "taps": ["n_layer-3", "n_layer-2", "n_layer-1"]}}),
        );
        let calls = Calls::default();
        let p = run(&m, &srcs(&["attach.draft"]), 40, &calls).unwrap();
        assert_eq!(p.len(), 1);
        let p = &p[0];
        assert_eq!(
            (p.id.as_str(), p.kind, p.src.as_str()),
            ("draft", K::Drafter, "attach.draft")
        );
        assert_eq!(p.part.as_ref().map(|r| r.id.as_str()), Some("dflash"));
        assert_eq!(
            (p.taps.as_slice(), &p.opts["block"]),
            (&[37, 38, 39][..], &Val::Int(5))
        );
        assert_eq!(
            *calls.borrow(),
            [("attach.draft".to_string(), Some("dflash".to_string()))]
        );
    }

    #[test]
    fn mtp_in_the_same_file_is_the_main_source() {
        let m = mdf_with(
            json!({"mtp": {"kind": "mtp", "src": {"self": true}, "opts": {"vocab": "sub"}}}),
        );
        let mut s = srcs(&[]);
        s.0.insert("main".into(), toy_ix(8, &WORDS));
        let p = run(&m, &s, 40, &Calls::default()).unwrap();
        assert_eq!(
            (p[0].src.as_str(), p[0].kind, p[0].taps.len()),
            ("main", K::Mtp, 0)
        );
        assert_eq!(p[0].opts["vocab"], Val::Str("sub".into()));
        assert!(p[0].part.is_some());
    }

    /// N08 re-spec: a drafter part reads the host's tensors as source `host`.
    #[test]
    fn a_drafter_reads_host_tensors() {
        let m = mdf_with(json!({"draft": {"kind": "drafter", "src": sib(), "mdf": "dflash"}}));
        let mut s = srcs(&["attach.draft"]);
        s.0.insert("main".into(), toy_ix(8, &WORDS));
        let look = |_: &str, _: &SourceIx, _: Option<&str>| {
            let mut v = toy_json();
            v["id"] = json!("dflash");
            v["family"] = json!("drafter");
            v["hparams"]["block"] = json!({"value": 5});
            v["graph"][0]["w"]["table"] = json!({"name": "token_embd.weight", "src": "host"});
            Ok(node(v))
        };
        let p = resolve(&host(40), &m, &s, &look, &LIM).unwrap();
        let r = p[0].part.as_ref().unwrap();
        let w = r.weights.iter().find(|w| w.slot == "table").unwrap();
        assert_eq!(
            (w.src.as_str(), w.file.as_deref()),
            ("host", Some("token_embd.weight"))
        );
        let mut bare = srcs(&["attach.draft"]);
        bare.0.remove("main");
        assert!(resolve(&host(40), &m, &bare, &look, &LIM).is_err());
    }

    #[test]
    fn vision_takes_its_default_from_the_preprocess() {
        let m = mdf_with(json!({"v": {"kind": "vision", "src": sib(), "mdf": "vis"}}));
        let p = run(&m, &srcs(&["attach.v"]), 40, &Calls::default()).unwrap();
        assert_eq!(p[0].part.as_ref().map(|r| r.id.as_str()), Some("vis"));
        assert_eq!(p[0].opts["max_tokens"], Val::Int(256));
    }

    #[test]
    fn lora_has_no_part_and_asks_for_no_mdf() {
        let m = mdf_with(json!({"l": {"kind": "lora", "src": sib(), "opts": {"scale": 0.5}}}));
        let calls = Calls::default();
        let p = run(&m, &srcs(&["attach.l"]), 40, &calls).unwrap();
        assert_eq!(
            (p[0].part.is_none(), &p[0].opts["scale"]),
            (true, &Val::Float(0.5))
        );
        assert!(calls.borrow().is_empty());
    }

    #[test]
    fn a_sibling_that_is_not_there_is_skipped() {
        let m = mdf_with(json!({"draft": {"kind": "drafter", "src": sib(), "mdf": "dflash"}}));
        assert!(
            run(&m, &srcs(&[]), 40, &Calls::default())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn plans_follow_the_order_of_the_document() {
        let m = mdf_with(json!({
            "v": {"kind": "vision", "src": sib(), "mdf": "vis"},
            "d": {"kind": "drafter", "src": sib(), "mdf": "dflash", "opts": {"block": 2}}
        }));
        let p = run(&m, &srcs(&["attach.v", "attach.d"]), 40, &Calls::default()).unwrap();
        assert_eq!(
            p.iter().map(|x| x.id.as_str()).collect::<Vec<_>>(),
            ["v", "d"]
        );
    }

    #[test]
    fn a_part_of_the_wrong_family_is_refused() {
        let d = mdf_with(json!({"d": {"kind": "drafter", "src": sib(), "mdf": "plain"}}));
        fails(run(&d, &srcs(&["attach.d"]), 40, &Calls::default()));
        let v = mdf_with(json!({"v": {"kind": "vision", "src": sib(), "mdf": "dflash"}}));
        fails(run(&v, &srcs(&["attach.v"]), 40, &Calls::default()));
        let t = mdf_with(json!({"t": {"kind": "mtp", "src": sib(), "mdf": "vis"}}));
        fails(run(&t, &srcs(&["attach.t"]), 40, &Calls::default()));
    }

    #[test]
    fn a_tap_past_the_hosts_layers_is_refused() {
        let m = mdf_with(
            json!({"d": {"kind": "drafter", "src": sib(), "mdf": "dflash", "taps": ["2"]}}),
        );
        fails(run(&m, &srcs(&["attach.d"]), 2, &Calls::default()));
        assert!(run(&m, &srcs(&["attach.d"]), 3, &Calls::default()).is_ok());
    }

    #[test]
    fn an_opt_the_kind_does_not_have_is_refused() {
        let m = mdf_with(
            json!({"d": {"kind": "drafter", "src": sib(), "mdf": "dflash", "opts": {"vocab": "sub"}}}),
        );
        fails(run(&m, &srcs(&["attach.d"]), 40, &Calls::default()));
    }

    #[test]
    fn the_lookup_error_is_the_error() {
        let m = mdf_with(json!({"d": {"kind": "drafter", "src": sib(), "mdf": "dflash"}}));
        let look = |_: &str, _: &SourceIx, _: Option<&str>| {
            Err(konyok_core::Error::NotFound("no such mdf".into()))
        };
        let e = resolve(&host(40), &m, &srcs(&["attach.d"]), &look, &LIM);
        fails_with(e, konyok_core::ErrorKind::NotFound, "no such mdf");
    }
}
