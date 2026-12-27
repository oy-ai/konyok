// SPDX-License-Identifier: Apache-2.0

//! 5T0: quirks.d, trust, attach sources, choosing the MDF ( 2.3). One mod
//! per task: `quirks_d` (5Q01), `trust` (5Q02), `attach_src` (5Q03), `choose` (5Q04), `document`
//! (5Q06). Accept: `cargo test -p konyok-mdf --test m5_quirks <mod>::`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_core::ErrorKind;
use m5::*;
use serde_json::json;

konyok_mdf::mdf_model!("toy", 2, "data/toy.mdf.yaml");

fn quirk(id: &str) -> String {
    format!(
        "  - {{id: {id}, when: {{all: []}}, do: [{{set: \"hparams.n_embd.default\", to: 8}}]}}\n"
    )
}
fn qfile(ids: &[&str]) -> String {
    format!(
        "mdf: 1\nquirks:\n{}",
        ids.iter().map(|i| quirk(i)).collect::<String>()
    )
}
fn ids(doc: &konyok_mdf::Node) -> Vec<String> {
    doc.get("quirks")
        .and_then(konyok_mdf::Node::as_seq)
        .unwrap_or_default()
        .iter()
        .map(|q| {
            q.get("id")
                .and_then(konyok_mdf::Node::as_str)
                .unwrap()
                .to_string()
        })
        .collect()
}

mod quirks_d {
    use super::*;
    use konyok_mdf::quirks_d::{append, read_dir};

    #[test]
    fn no_directory_is_empty() {
        let t = Tmp::new("qd-none");
        assert!(read_dir(&t.0.join("nope"), &LIM).unwrap().is_empty());
        assert!(read_dir(&t.0, &LIM).unwrap().is_empty());
    }

    #[test]
    fn yaml_files_come_sorted_by_name() {
        let t = Tmp::new("qd-sorted");
        t.file("b.yaml", "B")
            .file("a.yaml", "A")
            .file("c.yml", "C")
            .file("d.txt", "D");
        t.file("e.yaml.bak", "E");
        let got = read_dir(&t.0, &LIM).unwrap();
        assert_eq!(
            got,
            [
                ("a.yaml".to_string(), "A".to_string()),
                ("b.yaml".to_string(), "B".to_string())
            ]
        );
    }

    #[test]
    fn sixty_four_files_pass_and_sixty_five_do_not() {
        let t = Tmp::new("qd-count");
        for i in 0..64 {
            t.file(&format!("f{i:02}.yaml"), "x");
        }
        assert_eq!(read_dir(&t.0, &LIM).unwrap().len(), 64);
        t.file("f64.yaml", "x");
        fails(read_dir(&t.0, &LIM));
    }

    #[test]
    fn a_file_over_max_bytes_is_refused() {
        let t = Tmp::new("qd-big");
        t.file("a.yaml", &"x".repeat(101));
        let lim = konyok_mdf::Limits {
            max_bytes: 100,
            ..LIM
        };
        fails(read_dir(&t.0, &lim));
        t.file("a.yaml", &"x".repeat(100));
        assert_eq!(read_dir(&t.0, &lim).unwrap().len(), 1);
    }

    #[test]
    fn only_regular_files_count() {
        let t = Tmp::new("qd-regular");
        t.file("a.yaml", "A");
        std::fs::create_dir(t.0.join("dir.yaml")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(t.0.join("a.yaml"), t.0.join("link.yaml")).unwrap();
        let names: Vec<String> = read_dir(&t.0, &LIM)
            .unwrap()
            .into_iter()
            .map(|f| f.0)
            .collect();
        assert_eq!(names, ["a.yaml"]);
    }

    #[test]
    fn append_adds_after_the_documents_own_quirks() {
        let mut d =
            node(json!({"mdf": 1, "quirks": [{"id": "own", "when": {"all": []}, "do": []}]}));
        let files = [
            ("a.yaml".to_string(), qfile(&["x", "y"])),
            ("b.yaml".to_string(), qfile(&["z"])),
        ];
        assert_eq!(append(&mut d, &files, "toy", &LIM).unwrap(), 3);
        assert_eq!(ids(&d), ["own", "x", "y", "z"]);
    }

    #[test]
    fn append_creates_the_list() {
        let mut d = node(json!({"mdf": 1}));
        assert_eq!(
            append(&mut d, &[("a.yaml".into(), qfile(&["x"]))], "toy", &LIM).unwrap(),
            1
        );
        assert_eq!(ids(&d), ["x"]);
    }

    #[test]
    fn for_selects_the_mdf() {
        let one = format!("mdf: 1\nfor: other\nquirks:\n{}", quirk("p"));
        let many = format!("mdf: 1\nfor: [other, toy]\nquirks:\n{}", quirk("q"));
        let none = format!("mdf: 1\nfor: [other]\nquirks:\n{}", quirk("r"));
        let mut d = node(json!({"mdf": 1}));
        let files = [
            ("1.yaml".to_string(), one),
            ("2.yaml".to_string(), many),
            ("3.yaml".to_string(), none),
        ];
        assert_eq!(append(&mut d, &files, "toy", &LIM).unwrap(), 1);
        assert_eq!(ids(&d), ["q"]);
    }

    #[test]
    fn a_duplicate_quirk_id_names_the_file() {
        let mut d =
            node(json!({"mdf": 1, "quirks": [{"id": "own", "when": {"all": []}, "do": []}]}));
        let e = fails(append(
            &mut d,
            &[("dup.yaml".into(), qfile(&["own"]))],
            "toy",
            &LIM,
        ));
        assert!(e.to_string().contains("dup.yaml"), "{e}");
        let mut d = node(json!({"mdf": 1}));
        let files = [
            ("a.yaml".to_string(), qfile(&["x"])),
            ("b.yaml".to_string(), qfile(&["x"])),
        ];
        let e = fails(append(&mut d, &files, "toy", &LIM));
        assert!(e.to_string().contains("b.yaml"), "{e}");
    }

    #[test]
    fn a_hostile_file_is_refused() {
        let mut d = node(json!({"mdf": 1}));
        for bad in [
            "mdf: 2\nquirks: []\n",
            "mdf: 1\nextra: 1\nquirks: []\n",
            "mdf: 1\nquirks: [",
            "mdf: 1\nquirks: {id: x}\n",
            "mdf: 1\nquirks:\n  - {id: x, when: {all: []}}\n",
        ] {
            fails(append(
                &mut d,
                &[("bad.yaml".into(), bad.into())],
                "toy",
                &LIM,
            ));
        }
    }
}

mod trust {
    use super::*;
    use konyok_mdf::trust::{check, glob_ok};

    fn doc(extra: serde_json::Value) -> konyok_mdf::Mdf {
        let mut v = json!({"mdf": 1, "opset": 1, "id": "t", "family": "causal_lm", "graph": []});
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        mdf(v)
    }

    #[test]
    fn a_trusted_document_may_name_a_path_and_compose() {
        let d = doc(json!({"sources": {"a": {"path": "/x/a.gguf"}, "r": {"ref": "org/m"}}}));
        check(&d, true).unwrap();
        let c = doc(json!({"compose": [{"take": "a.pre"}], "sources": {"a": {"path": "a.gguf"}}}));
        check(&c, true).unwrap();
    }

    #[test]
    fn an_untrusted_document_may_name_shards_self_and_sibling() {
        let d = doc(
            json!({"sources": {"a": {"shards": true}, "b": {"self": true}, "c": {"sibling": "dspark-*.gguf"}}}),
        );
        check(&d, false).unwrap();
    }

    #[test]
    fn an_untrusted_path_source_is_refused() {
        fails(check(
            &doc(json!({"sources": {"a": {"path": "/etc/passwd"}}})),
            false,
        ));
    }

    #[test]
    fn an_untrusted_ref_source_is_refused() {
        fails(check(
            &doc(json!({"sources": {"a": {"ref": "org/model"}}})),
            false,
        ));
    }

    #[test]
    fn an_untrusted_compose_is_refused() {
        let d = doc(json!({"compose": [{"take": "a.pre"}], "sources": {"a": {"self": true}}}));
        fails(check(&d, false));
    }

    #[test]
    fn untrusted_attach_sources_follow_the_same_rule() {
        let ok = json!({"attach": {"d": {"kind": "drafter", "src": {"sibling": "d*.gguf"}}, "m": {"kind": "mtp", "src": {"self": true}}}});
        check(&doc(ok), false).unwrap();
        for src in [json!({"path": "/x.gguf"}), json!({"ref": "org/m"})] {
            fails(check(
                &doc(json!({"attach": {"d": {"kind": "drafter", "src": src}}})),
                false,
            ));
        }
    }

    #[test]
    fn a_hostile_sibling_glob_is_refused() {
        for g in ["../x.gguf", "..", "a/b.gguf", "a\\b.gguf", "/etc/*", "x..y"] {
            fails(check(
                &doc(json!({"sources": {"a": {"sibling": g}}})),
                false,
            ));
            let a = json!({"attach": {"d": {"kind": "drafter", "src": {"sibling": g}}}});
            fails(check(&doc(a), false));
        }
    }

    #[test]
    fn glob_ok_is_a_bare_file_name_pattern() {
        for g in ["*.gguf", "dspark-*.gguf", "mmproj-?.gguf", "a.b"] {
            assert!(glob_ok(g), "{g}");
        }
        for g in ["../a", "a/b", "a\\b", "..", "a..", "/abs"] {
            assert!(!glob_ok(g), "{g}");
        }
    }

    #[test]
    fn a_document_without_host_names_passes_either_way() {
        let d = doc(json!({}));
        check(&d, true).unwrap();
        check(&d, false).unwrap();
    }
}

mod attach_src {
    use super::*;
    use konyok_mdf::quirk::apply_all;

    fn doc(q: serde_json::Value) -> konyok_mdf::Node {
        let mut v = toy_json();
        v["attach"] = json!({"drafter": {"kind": "drafter", "src": {"sibling": "d*.gguf"}, "taps": ["1"], "opts": {"block": 4}}});
        v["quirks"] = json!([{"id": "q", "when": {"all": []}, "do": q}]);
        node(v)
    }
    fn run(q: serde_json::Value) -> konyok_core::Result<(konyok_mdf::Node, Vec<String>)> {
        let mut d = doc(q);
        let (m, t) = toy_header();
        apply_all(&mut d, &m, &t).map(|a| (d, a))
    }

    #[test]
    fn opts_and_taps_may_be_edited() {
        let (d, a) = run(json!([{"set": "attach.drafter.opts.block", "to": 8}, {"set": "attach.drafter.taps", "to": ["0"]}])).unwrap();
        assert_eq!(a, ["q"]);
        let at = d.get("attach").unwrap().get("drafter").unwrap();
        assert_eq!(
            at.get("opts").unwrap().get("block"),
            Some(&konyok_mdf::Node::Int(8))
        );
    }

    #[test]
    fn the_source_may_not_be_edited() {
        let e = fails(run(
            json!([{"set": "attach.drafter.src.sibling", "to": "evil*.gguf"}]),
        ));
        assert!(e.to_string().contains('q'), "names the quirk: {e}");
        fails(run(
            json!([{"set": "attach.drafter.src", "to": {"path": "/etc/passwd"}}]),
        ));
    }

    /// N08 re-spec: a quirk may point the attachment at the model's own file or at a sibling,
    /// the sources an untrusted document may name itself (D7); nothing else.
    #[test]
    fn the_source_may_be_set_to_self_or_a_sibling() {
        let (d, _) = run(json!([{"set": "attach.drafter.src", "to": {"self": true}}])).unwrap();
        let at = d.get("attach").unwrap().get("drafter").unwrap();
        assert_eq!(
            at.get("src").unwrap().get("self"),
            Some(&konyok_mdf::Node::Bool(true))
        );
        run(json!([{"set": "attach.drafter.src", "to": {"sibling": "mtp-*.gguf"}}])).unwrap();
        for to in [
            json!({"sibling": "../x*.gguf"}),
            json!({"sibling": "a/b.gguf"}),
            json!({"self": false}),
            json!({"shards": true}),
            json!({"ref": "x"}),
            json!({"self": true, "sibling": "a*.gguf"}),
        ] {
            fails(run(json!([{"set": "attach.drafter.src", "to": to}])));
        }
        fails(run(json!([{"remove": "attach.drafter.src"}])));
    }

    #[test]
    fn the_kind_and_the_mdf_may_not_be_edited() {
        fails(run(json!([{"set": "attach.drafter.kind", "to": "lora"}])));
        fails(run(json!([{"set": "attach.drafter.mdf", "to": "other"}])));
    }

    #[test]
    fn a_whole_attachment_may_not_be_replaced_or_removed() {
        fails(run(json!([{"remove": "attach.drafter"}])));
        fails(run(
            json!([{"set": "attach.drafter", "to": {"kind": "lora", "src": {"path": "/x"}}}]),
        ));
        fails(run(json!([{"set": "attach", "to": {}}])));
    }

    #[test]
    fn a_new_attachment_may_not_be_inserted_either() {
        fails(run(
            json!([{"insert_after": "attach.drafter", "value": {"kind": "lora"}}]),
        ));
    }

    #[test]
    fn quirks_and_sources_stay_forbidden() {
        fails(run(json!([{"set": "quirks", "to": []}])));
        fails(run(json!([{"set": "sources", "to": {}}])));
    }

    #[test]
    fn a_refused_patch_applies_nothing() {
        let mut v = toy_json();
        v["attach"] =
            json!({"drafter": {"kind": "drafter", "src": {"self": true}, "opts": {"block": 4}}});
        v["quirks"] = json!([
            {"id": "good", "when": {"all": []}, "do": [{"set": "attach.drafter.opts.block", "to": 9}]},
            {"id": "bad", "when": {"all": []}, "do": [{"set": "attach.drafter.src.self", "to": false}]}
        ]);
        let mut d = node(v.clone());
        let (m, t) = toy_header();
        fails(apply_all(&mut d, &m, &t));
        assert_eq!(d, node(v), "nothing applied");
    }

    #[test]
    fn tensor_renames_still_pass() {
        let (_, a) = run(json!([{"rename_tensor": {"from": "blk.{i}.ffn_up.weight", "to": "blk.{i}.up.weight"}}])).unwrap();
        assert_eq!(a, ["q"]);
    }
}

mod choose {
    use super::*;
    use konyok_mdf::embed;
    use konyok_mdf::layering::choose;
    use konyok_mdf::resolved::{EmbeddedPolicy as Pol, Origin};

    fn toy_meta() -> konyok_loader::Metadata {
        meta(&[("general.architecture", s("toy"))])
    }
    fn with_embedded(rev: u32) -> konyok_loader::Metadata {
        let mut m = toy_meta();
        embed::put(&mut m, TOY_YAML, rev).unwrap();
        m
    }

    #[test]
    fn a_sidecar_wins() {
        let c = choose(
            &with_embedded(9),
            Some("sidecar text"),
            None,
            Pol::PreferRev,
            &LIM,
        )
        .unwrap();
        assert_eq!(
            (c.yaml.as_str(), c.origin, c.trusted),
            ("sidecar text", Origin::Sidecar, true)
        );
    }

    #[test]
    fn the_builtin_whose_match_accepts_the_model() {
        let c = choose(&toy_meta(), None, None, Pol::PreferRev, &LIM).unwrap();
        assert_eq!((c.origin, c.trusted), (Origin::Builtin, true));
        assert!(c.yaml.contains("id: toy"));
    }

    #[test]
    fn a_higher_embedded_rev_wins_and_is_untrusted() {
        let c = choose(&with_embedded(3), None, None, Pol::PreferRev, &LIM).unwrap();
        assert_eq!(
            (c.origin, c.trusted, c.yaml.as_str()),
            (Origin::Embedded, false, TOY_YAML)
        );
    }

    #[test]
    fn a_lower_or_equal_embedded_rev_loses_to_the_builtin() {
        for rev in [1, 2] {
            let c = choose(&with_embedded(rev), None, None, Pol::PreferRev, &LIM).unwrap();
            assert_eq!(c.origin, Origin::Builtin, "rev {rev}");
        }
    }

    #[test]
    fn deny_refuses_the_embedded_one() {
        let c = choose(&with_embedded(9), None, None, Pol::Deny, &LIM).unwrap();
        assert_eq!(c.origin, Origin::Builtin);
        let m = meta(&[("general.architecture", s("other"))]);
        let mut m = m;
        embed::put(&mut m, TOY_YAML, 9).unwrap();
        fails_with(
            choose(&m, None, None, Pol::Deny, &LIM),
            ErrorKind::NotFound,
            "",
        );
    }

    #[test]
    fn no_mdf_at_all_is_not_found() {
        let m = meta(&[("general.architecture", s("nothing"))]);
        fails_with(
            choose(&m, None, None, Pol::PreferRev, &LIM),
            ErrorKind::NotFound,
            "",
        );
    }

    #[test]
    fn by_id_picks_that_builtin_whatever_the_header_says() {
        let m = meta(&[("general.architecture", s("other"))]);
        let c = choose(&m, None, Some("toy"), Pol::PreferRev, &LIM).unwrap();
        assert_eq!((c.origin, c.trusted), (Origin::Builtin, true));
        fails_with(
            choose(&m, None, Some("nope"), Pol::PreferRev, &LIM),
            ErrorKind::NotFound,
            "nope",
        );
    }

    #[test]
    fn a_corrupt_embedded_mdf_is_refused() {
        let mut m = with_embedded(3);
        m.0.insert(embed::KEY_SHA256.into(), s("00"));
        fails(choose(&m, None, None, Pol::PreferRev, &LIM));
    }

    #[test]
    fn a_match_with_no_conditions_accepts_nothing() {
        let m = meta(&[]);
        fails_with(
            choose(&m, None, None, Pol::PreferRev, &LIM),
            ErrorKind::NotFound,
            "",
        );
    }
}

mod document {
    use super::*;
    use konyok_mdf::resolve::{document, resolve};
    use konyok_mdf::resolved::Sources;
    use konyok_mdf::schema::Patch;

    fn set(path: &str, to: i64) -> Patch {
        Patch::Set {
            path: path.into(),
            to: konyok_mdf::Node::Int(to),
        }
    }
    fn n_embd(d: &konyok_mdf::Node) -> Option<&konyok_mdf::Node> {
        d.get("hparams")?.get("n_embd")?.get("default")
    }
    fn with_quirks(q: serde_json::Value) -> konyok_mdf::Node {
        let mut v = toy_json();
        v["quirks"] = q;
        node(v)
    }

    #[test]
    fn nothing_to_do_returns_the_document() {
        let ix = toy_ix(8, &WORDS);
        let (d, applied) = document(toy_doc(), &ix, &[]).unwrap();
        assert_eq!((d, applied), (toy_doc(), Vec::<String>::new()));
    }

    #[test]
    fn overrides_apply() {
        let ix = toy_ix(8, &WORDS);
        let (d, _) = document(toy_doc(), &ix, &[set("hparams.n_embd.default", 5)]).unwrap();
        assert_eq!(n_embd(&d), Some(&konyok_mdf::Node::Int(5)));
    }

    #[test]
    fn quirks_apply_and_are_listed() {
        let ix = toy_ix(8, &WORDS);
        let q = json!([
            {"id": "a", "when": {"meta_eq": {"{a}.block_count": 2}}, "do": [{"set": "hparams.n_embd.default", "to": 6}]},
            {"id": "b", "when": {"has_tensor": "nope"}, "do": [{"set": "hparams.n_embd.default", "to": 7}]}
        ]);
        let (d, applied) = document(with_quirks(q), &ix, &[]).unwrap();
        assert_eq!(
            (applied, n_embd(&d)),
            (vec!["a".to_string()], Some(&konyok_mdf::Node::Int(6)))
        );
    }

    #[test]
    fn overrides_come_before_quirks() {
        let ix = toy_ix(8, &WORDS);
        let q = json!([{"id": "a", "when": {"all": []}, "do": [{"set": "hparams.n_embd.default", "to": 6}]}]);
        let (d, _) = document(with_quirks(q), &ix, &[set("hparams.n_embd.default", 5)]).unwrap();
        assert_eq!(n_embd(&d), Some(&konyok_mdf::Node::Int(6)));
    }

    #[test]
    fn it_does_not_parse_or_resolve_the_document() {
        let ix = toy_ix(8, &WORDS);
        let d = node(json!({"anything": [1, 2]}));
        assert_eq!(document(d.clone(), &ix, &[]).unwrap().0, d);
        let c = compose_doc(json!([{"take": "a.pre"}]));
        assert_eq!(document(c.clone(), &ix, &[]).unwrap().0, c);
    }

    #[test]
    fn a_duplicate_quirk_id_is_refused() {
        let ix = toy_ix(8, &WORDS);
        let q = json!([{"id": "a", "when": {"all": []}, "do": []}, {"id": "a", "when": {"all": []}, "do": []}]);
        fails(document(with_quirks(q), &ix, &[]));
    }

    #[test]
    fn a_quirk_may_not_edit_sources() {
        let ix = toy_ix(8, &WORDS);
        let q = json!([{"id": "a", "when": {"all": []}, "do": [{"set": "sources", "to": {}}]}]);
        fails(document(with_quirks(q), &ix, &[]));
    }

    #[test]
    fn a_bad_override_path_is_refused() {
        let ix = toy_ix(8, &WORDS);
        fails(document(toy_doc(), &ix, &[set("no.such.path", 1)]));
    }

    #[test]
    fn resolve_still_refuses_compose_and_points_at_compose_resolve() {
        let ix = toy_ix(8, &WORDS);
        let srcs = Sources::main(ix.meta, ix.ti);
        let c = compose_doc(json!([{"take": "a.pre"}]));
        fails_with(
            resolve(c, &srcs, &[], &LIM),
            ErrorKind::Unsupported,
            "compose::resolve",
        );
    }
}
