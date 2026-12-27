// SPDX-License-Identifier: Apache-2.0

//! M5 on the eager executor (konyok-m5m6 §2.3, written by 5T1). One module per task:
//! * `sources::` = 5E04 (`MdfSources`), `open::` = 5E06 (`open::resolve`), `law::` = 5E05
//!   (`Loader::raw` through `layout::realize`; with `--test load`);
//! * `identity::`, `state::`, `franken::` = 5E07 (`GraphArch` through `open::resolve`: C5 the
//!   identity law, C4 state and memory, example (c) on tiny models).
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_core::{Error, GgmlType};
use konyok_loader::source::WeightSource;
use konyok_ops::NumericsProfile;
use m5::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const PROFILES: [NumericsProfile; 2] = [NumericsProfile::F32, NumericsProfile::GgmlCpu];

/// A fresh directory holding copies of `files` as `(name, source path)`.
fn dir_with(tag: &str, files: &[(&str, &Path)]) -> PathBuf {
    let d = konyok_testkit::tiny::scratch_dir(&format!("m5-exec-{tag}"));
    for (name, src) in files {
        std::fs::copy(src, d.join(name)).unwrap();
    }
    d
}

fn gguf(p: &Path) -> Arc<dyn WeightSource> {
    Arc::from(konyok_loader::open_weights(p).unwrap())
}

mod sources {
    use super::*;
    use konyok_exec::sources::MdfSources;

    /// `a` = tiny toyllama f32, `b` = the same at q8, `g` = glue; compose over `a`.
    fn three() -> (PathBuf, PathBuf) {
        let d = dir_with(
            "src3",
            &[
                ("a.gguf", &tiny("toyllama", false)),
                ("b.gguf", &tiny("toyllama", true)),
            ],
        );
        glue(&d.join("g.safetensors"), 64, 96, 3);
        let f = compose_file(
            &d,
            "franken.mdf.yaml",
            &[
                ("a", "{path: a.gguf}"),
                ("b", "{path: b.gguf}"),
                ("g", "{path: g.safetensors}"),
            ],
            "a",
            &identity_parts(1, 2),
        );
        (d, f)
    }

    #[test]
    fn open_names_every_member_tensor() {
        let (d, f) = three();
        let s = MdfSources::open(&f, &no_refs, &LIM).unwrap();
        assert_eq!(s.format(), "mdf");
        assert_eq!(s.path(), f.as_path());
        let names = s.tensor_names();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted, "sorted");
        let (a, b) = (gguf(&d.join("a.gguf")), gguf(&d.join("b.gguf")));
        let n = a.tensor_names().len() + b.tensor_names().len() + 2;
        assert_eq!(names.len(), n);
        for want in [
            "a/token_embd.weight",
            "b/blk.0.attn_q.weight",
            "g/a2c.weight",
            "g/c2a.weight",
        ] {
            assert!(names.iter().any(|x| x == want), "{want}");
        }
        let t = s.tensor("b/blk.0.attn_q.weight").unwrap();
        let o = b.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(t.name, "b/blk.0.attn_q.weight");
        assert_eq!(
            (t.shape.clone(), t.ggml_type),
            (o.shape.clone(), o.ggml_type)
        );
        assert_eq!(t.bytes.as_ref(), o.bytes.as_ref());
        assert_eq!(s.tensor("g/a2c.weight").unwrap().shape, vec![96, 64]);
        assert_eq!(s.by_id.keys().collect::<Vec<_>>(), ["a", "b", "g"]);
    }

    #[test]
    fn open_metadata_is_the_mdf_and_the_owners_tokenizer() {
        let (d, f) = three();
        let s = MdfSources::open(&f, &no_refs, &LIM).unwrap();
        let text = std::fs::read_to_string(&f).unwrap();
        let mut want = konyok_loader::Metadata::default();
        konyok_mdf::embed::put(&mut want, &text, 0).unwrap();
        for (k, v) in &want.0 {
            assert_eq!(s.metadata().get(k), Some(v), "{k}");
        }
        let emb = konyok_mdf::embed::read(s.metadata(), &LIM)
            .unwrap()
            .unwrap();
        assert_eq!(emb.yaml, text);
        assert_eq!(
            s.metadata().get("general.architecture"),
            Some(&konyok_loader::MetaValue::Str("franken".into()))
        );
        let a = gguf(&d.join("a.gguf"));
        for (k, v) in a
            .metadata()
            .0
            .iter()
            .filter(|(k, _)| k.starts_with("tokenizer."))
        {
            assert_eq!(s.metadata().get(k), Some(v), "{k}");
        }
    }

    #[test]
    fn unknown_names_are_not_found() {
        let (_d, f) = three();
        let s = MdfSources::open(&f, &no_refs, &LIM).unwrap();
        for bad in [
            "a/nope.weight",
            "zz/token_embd.weight",
            "token_embd.weight",
            "",
            "/",
            "a/",
        ] {
            let e = fails(s.tensor(bad));
            assert!(matches!(e, Error::NotFound(_)), "{bad:?}: {e:?}");
        }
    }

    #[test]
    fn index_holds_each_members_header() {
        let (d, f) = three();
        let s = MdfSources::open(&f, &no_refs, &LIM).unwrap();
        let ix = s.index().unwrap();
        assert_eq!(ix.0.keys().collect::<Vec<_>>(), ["a", "b", "g"]);
        let b = gguf(&d.join("b.gguf"));
        assert_eq!(
            ix.0["b"].ti,
            konyok_mdf::tensors::index(b.as_ref()).unwrap()
        );
        assert_eq!(&ix.0["b"].meta, b.metadata());
        assert_eq!(ix.0["g"].ti.0.len(), 2);
    }

    /// T02-sha (): the model identity of a source set is the `main`
    /// member's own sha, also with attachments (the dump header `model_sha256` = the plugin's);
    /// a set without `main` (a compose file) keeps the 5E04 composite. Accept: `cargo test -p
    /// konyok-exec --test m5_exec -- sources::`.
    #[test]
    fn identity_is_the_main_files_sha() {
        let p = tiny("toyllama", false);
        let main = gguf(&p);
        let file = main.weights_sha256().unwrap();
        let b = gguf(&tiny("toyllama", true));
        let set = |ids: &[(&str, &Arc<dyn WeightSource>)]| MdfSources {
            path: p.clone(),
            meta: main.metadata().clone(),
            by_id: ids
                .iter()
                .map(|(id, s)| (id.to_string(), Arc::clone(s)))
                .collect(),
        };
        let one = set(&[("main", &main)]);
        assert_eq!(one.identity_sha256().unwrap(), file, "main only");
        let two = set(&[("main", &main), ("attach.x", &b)]);
        assert_eq!(two.identity_sha256().unwrap(), file, "main + attachment");
        assert_eq!(
            two.weights_sha256().unwrap(),
            file,
            "weights_sha256 = the identity"
        );
        let comp = set(&[("a", &main), ("b", &b)]);
        let lines = format!("a  {file}\nb  {}\n", b.weights_sha256().unwrap());
        let composite = konyok_loader::source::sha256_hex(lines.as_bytes());
        assert_eq!(
            comp.identity_sha256().unwrap(),
            composite,
            "compose: the composite"
        );
        assert_eq!(comp.weights_sha256().unwrap(), composite);
    }

    /// T02-sha: the attachment lines of a model (`konyok dump` writes them as
    /// `attach.<id>.sha256 <hex>`): the tiny qwen35 beside a sibling `*mmproj*.gguf` (its
    /// `attach.vision`) lists exactly that file's sha; the plain tiny qwen35 lists none.
    #[test]
    fn attach_lines_list_each_attachment() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/vision/tiny/qwen35v.gguf");
        let q = tiny("qwen35", false);
        let d = dir_with(
            "attach-sha",
            &[("m.gguf", &q), ("tiny-mmproj.gguf", &fixture)],
        );
        let mmproj = gguf(&d.join("tiny-mmproj.gguf")).weights_sha256().unwrap();
        let got = konyok_exec::sources::attach_sha256s(gguf(&d.join("m.gguf"))).unwrap();
        assert_eq!(got, [("attach.vision".to_string(), mmproj)]);
        let plain = dir_with("attach-sha-plain", &[("m.gguf", &q)]);
        let got = konyok_exec::sources::attach_sha256s(gguf(&plain.join("m.gguf"))).unwrap();
        assert!(got.is_empty(), "{got:?}");
    }

    #[test]
    fn a_given_sha256_is_checked() {
        let (d, _) = three();
        let a = gguf(&d.join("a.gguf"));
        let good = a.weights_sha256().unwrap();
        let bad = "0".repeat(64);
        let parts = identity_parts(1, 2);
        let ok = compose_file(
            &d,
            "good.mdf.yaml",
            &[("a", &format!("{{path: a.gguf, sha256: {good}}}"))],
            "a",
            &parts,
        );
        MdfSources::open(&ok, &no_refs, &LIM).unwrap();
        let no = compose_file(
            &d,
            "bad.mdf.yaml",
            &[("a", &format!("{{path: a.gguf, sha256: \"{bad}\"}}"))],
            "a",
            &parts,
        );
        let e = fails(MdfSources::open(&no, &no_refs, &LIM));
        assert!(
            e.to_string().contains(&bad)
                || e.to_string().contains("`a`")
                || e.to_string().contains("a:"),
            "{e}"
        );
    }

    #[test]
    fn a_ref_source_goes_through_refs() {
        let (d, _) = three();
        let f = compose_file(
            &d,
            "refd.mdf.yaml",
            &[("a", "{ref: \"tiny/toyllama:F32\"}")],
            "a",
            &identity_parts(1, 2),
        );
        let a = d.join("a.gguf");
        let refs = |r: &str| -> konyok_core::Result<PathBuf> {
            assert_eq!(r, "tiny/toyllama:F32");
            Ok(a.clone())
        };
        let s = MdfSources::open(&f, &refs, &LIM).unwrap();
        assert!(s.tensor("a/token_embd.weight").is_ok());
        fails(MdfSources::open(&f, &no_refs, &LIM));
    }

    #[test]
    fn a_missing_file_or_a_bad_document_is_an_error() {
        let (d, _) = three();
        let f = compose_file(
            &d,
            "gone.mdf.yaml",
            &[("a", "{path: nope.gguf}")],
            "a",
            &identity_parts(1, 2),
        );
        fails(MdfSources::open(&f, &no_refs, &LIM));
        let g = write(&d, "junk.mdf.yaml", "mdf: 1\nopset: [\n");
        fails(MdfSources::open(&g, &no_refs, &LIM));
        fails(MdfSources::open(&d.join("absent.mdf.yaml"), &no_refs, &LIM));
    }

    #[test]
    fn weights_sha256_is_hex_and_stable() {
        let (_d, f) = three();
        let x = MdfSources::open(&f, &no_refs, &LIM)
            .unwrap()
            .weights_sha256()
            .unwrap();
        let y = MdfSources::open(&f, &no_refs, &LIM)
            .unwrap()
            .weights_sha256()
            .unwrap();
        assert_eq!(x, y);
        assert_eq!(x.len(), 64);
        assert!(
            x.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
    }

    #[test]
    fn transforms_are_planned_per_member() {
        let q = tiny("qwen35", false);
        let d = dir_with("prism", &[("a.gguf", &q)]);
        let f = compose_file(
            &d,
            "p.mdf.yaml",
            &[("a", "{path: a.gguf}")],
            "a",
            &identity_parts(2, 4),
        );
        let s = MdfSources::open(&f, &no_refs, &LIM).unwrap();
        let got = s.transforms().unwrap();
        let want = konyok_loader::transform::plan_all(gguf(&d.join("a.gguf")).as_ref()).unwrap();
        assert!(!want.is_empty(), "tiny qwen35 carries Prism");
        assert_eq!(
            got.keys().cloned().collect::<Vec<_>>(),
            want.keys().map(|k| format!("a/{k}")).collect::<Vec<_>>()
        );
    }

    /// `main` plus an attached drafter found by `sibling`; `self` is `main`.
    #[test]
    fn around_adds_the_attached_sources() {
        let t = tiny("toyllama", false);
        let d = dir_with("around", &[("m.gguf", &t), ("d-1.gguf", &t)]);
        let yaml = format!(
            "{}\nattach:\n  drafter: {{kind: drafter, src: {{sibling: \"d-*.gguf\"}}}}\n  mtp: {{kind: mtp, src: {{self: true}}}}\n  vision: {{kind: vision, src: {{sibling: \"mmproj-*.gguf\"}}}}\n",
            toy_yaml()
        );
        let m =
            konyok_mdf::schema::from_node(&konyok_mdf::yaml::parse(&yaml, &LIM).unwrap()).unwrap();
        let main = gguf(&d.join("m.gguf"));
        let s = MdfSources::around(main.clone(), &m, true, &no_refs).unwrap();
        assert_eq!(
            s.by_id.keys().collect::<Vec<_>>(),
            ["attach.drafter", "main"]
        );
        assert_eq!(s.metadata(), main.metadata());
        assert!(s.tensor("attach.drafter/token_embd.weight").is_ok());
        assert!(s.tensor("main/token_embd.weight").is_ok());
    }

    #[test]
    fn around_untrusted_refuses_a_path() {
        let t = tiny("toyllama", false);
        let d = dir_with("around-path", &[("m.gguf", &t), ("x.gguf", &t)]);
        let yaml = format!(
            "{}\nattach:\n  lora: {{kind: lora, src: {{path: x.gguf}}}}\n",
            toy_yaml()
        );
        let m =
            konyok_mdf::schema::from_node(&konyok_mdf::yaml::parse(&yaml, &LIM).unwrap()).unwrap();
        let main = gguf(&d.join("m.gguf"));
        fails(MdfSources::around(main.clone(), &m, false, &no_refs));
        assert!(MdfSources::around(main, &m, true, &no_refs).is_ok());
    }

    pub(super) fn toy_yaml() -> String {
        std::hint::black_box(konyok_models::__konyok_plugin_anchor());
        konyok_mdf::MdfRegistry::require("toyllama")
            .unwrap()
            .def()
            .yaml
            .to_string()
    }
}

mod open {
    use super::*;
    use konyok_exec::open::{Dirs, resolve};
    use konyok_mdf::resolved::Origin;

    fn quirk_file(id: &str) -> String {
        format!(
            "mdf: 1\nfor: toyllama\nquirks:\n  - {{id: {id}, when: {{has_tensor: token_embd.weight}}, do: [{{set: derive.{id}_mark, to: \"1\"}}]}}\n"
        )
    }

    #[test]
    fn a_built_in_resolves_as_before() {
        let t = tiny("toyllama", false);
        let src = gguf(&t);
        let (o, s) = resolve(src.clone(), &Dirs::default(), &[], &no_refs, &LIM).unwrap();
        assert_eq!((o.origin, o.trusted), (Origin::Builtin, true));
        assert!(o.composed.is_none() && o.attach.is_empty());
        assert_eq!(o.copy_bytes, 0);
        assert_eq!(o.r, resolved("toyllama", &t).1);
        assert!(Arc::ptr_eq(&s, &src), "no other sources: the same source");
    }

    #[test]
    fn a_sidecar_wins() {
        let t = tiny("toyllama", false);
        let d = dir_with("sidecar", &[("m.gguf", &t)]);
        let side = write(
            &d,
            "x.mdf.yaml",
            &sources::toy_yaml().replace("rev: 1", "rev: 7"),
        );
        let dirs = Dirs {
            sidecar: Some(side),
            ..Dirs::default()
        };
        let (o, _) = resolve(gguf(&d.join("m.gguf")), &dirs, &[], &no_refs, &LIM).unwrap();
        assert_eq!((o.origin, o.trusted, o.r.rev), (Origin::Sidecar, true, 7));
    }

    #[test]
    fn overrides_apply_and_copies_are_counted() {
        let over = [konyok_mdf::patch::parse_set(
            "blocks.block.body[ffn_up].w.w={name: \"blk.{i}.ffn_up.weight\", via: [{dequant: f32}]}",
            &LIM,
        )
        .unwrap()];
        let q = tiny("toyllama", true);
        let src = gguf(&q);
        let (o, _) = resolve(src.clone(), &Dirs::default(), &over, &no_refs, &LIM).unwrap();
        let mut want = 0u64;
        for i in 0..2 {
            let t = src.tensor(&format!("blk.{i}.ffn_up.weight")).unwrap();
            want += 4 * t.shape.iter().product::<usize>() as u64;
        }
        assert_eq!(o.copy_bytes, want);
        let (o, _) = resolve(
            gguf(&tiny("toyllama", false)),
            &Dirs::default(),
            &over,
            &no_refs,
            &LIM,
        )
        .unwrap();
        assert_eq!(o.copy_bytes, 0);
    }

    #[test]
    fn an_mdf_source_is_a_trusted_sidecar_and_composes() {
        let t = tiny("toyllama", false);
        let d = dir_with("mdfsrc", &[("a.gguf", &t)]);
        let f = compose_file(
            &d,
            "id.mdf.yaml",
            &[("a", "{path: a.gguf}")],
            "a",
            &identity_parts(1, 2),
        );
        let src = open_mdf(&f);
        let (o, s) = resolve(src, &Dirs::default(), &[], &no_refs, &LIM).unwrap();
        assert_eq!((o.origin, o.trusted), (Origin::Sidecar, true));
        let c = o.composed.as_ref().expect("a compose document");
        assert_eq!(c.r, o.r);
        assert_eq!(c.seams.len(), 3);
        assert_eq!(s.format(), "mdf");
        assert!(o.r.weights.iter().all(|w| w.src == "a"));
    }

    #[test]
    fn quirks_d_from_the_model_dir_then_the_mdf_dir() {
        let t = tiny("toyllama", false);
        let d = dir_with("quirksd", &[("m.gguf", &t)]);
        std::fs::create_dir_all(d.join("quirks.d")).unwrap();
        write(&d.join("quirks.d"), "10-a.yaml", &quirk_file("qa"));
        let md = konyok_testkit::tiny::scratch_dir("m5-mdfdir");
        std::fs::create_dir_all(md.join("quirks.d")).unwrap();
        write(&md.join("quirks.d"), "20-b.yaml", &quirk_file("qb"));
        let dirs = Dirs {
            mdf_dir: Some(md),
            ..Dirs::default()
        };
        let (o, _) = resolve(gguf(&d.join("m.gguf")), &dirs, &[], &no_refs, &LIM).unwrap();
        let pos = |id: &str| o.r.applied.iter().position(|x| x == id);
        let (a, b) = (
            pos("qa").expect("qa applied"),
            pos("qb").expect("qb applied"),
        );
        assert!(a < b, "{:?}", o.r.applied);
    }

    #[test]
    fn a_compose_document_runs_quirks_d_per_source() {
        let t = tiny("toyllama", false);
        let d = dir_with("compose-q", &[("a.gguf", &t)]);
        std::fs::create_dir_all(d.join("quirks.d")).unwrap();
        write(&d.join("quirks.d"), "10-a.yaml", &quirk_file("qa"));
        let f = compose_file(
            &d,
            "id.mdf.yaml",
            &[("a", "{path: a.gguf}")],
            "a",
            &identity_parts(1, 2),
        );
        let (o, _) = resolve(open_mdf(&f), &Dirs::default(), &[], &no_refs, &LIM).unwrap();
        let c = o.composed.unwrap();
        assert!(
            c.parts["a"].applied.iter().any(|x| x == "qa"),
            "{:?}",
            c.parts["a"].applied
        );
    }

    #[test]
    fn an_embedded_document_may_not_name_a_path() {
        let t = tiny("toyllama", false);
        let d = dir_with("emb", &[("m.gguf", &t), ("x.gguf", &t)]);
        let yaml = format!(
            "{}\nattach:\n  lora: {{kind: lora, src: {{path: x.gguf}}}}\n",
            sources::toy_yaml().replace("rev: 1", "rev: 9")
        );
        let e = embedded(&d.join("m.gguf"), &yaml, 9);
        let (src, dirs) = (gguf(&e), Dirs::default());
        let err = fails(resolve(src, &dirs, &[], &no_refs, &LIM));
        assert!(
            err.to_string().contains("path") || err.to_string().contains("trust"),
            "{err}"
        );
        let side = write(&d, "s.mdf.yaml", &yaml);
        let dirs = Dirs {
            sidecar: Some(side),
            ..Dirs::default()
        };
        let (o, _) = resolve(gguf(&d.join("m.gguf")), &dirs, &[], &no_refs, &LIM).unwrap();
        assert_eq!(o.attach.len(), 1);
    }

    #[test]
    fn embedded_deny_skips_the_embedded_document() {
        let t = tiny("toyllama", false);
        let d = dir_with("deny", &[("m.gguf", &t)]);
        let yaml = sources::toy_yaml().replace("rev: 1", "rev: 9");
        let e = embedded(&d.join("m.gguf"), &yaml, 9);
        let (o, _) = resolve(gguf(&e), &Dirs::default(), &[], &no_refs, &LIM).unwrap();
        assert_eq!((o.origin, o.trusted), (Origin::Embedded, false));
        let dirs = Dirs {
            embedded: konyok_mdf::resolved::EmbeddedPolicy::Deny,
            ..Dirs::default()
        };
        let (o, _) = resolve(gguf(&e), &dirs, &[], &no_refs, &LIM).unwrap();
        assert_eq!(o.origin, Origin::Builtin);
    }
}

mod law {
    use super::*;

    fn split_set(id: &str, take: u32) -> String {
        format!(
            "blocks.block.body[{id}].w.w={{name: \"blk.{{i}}.attn_qkv.weight\", via: [{{split: {{axis: 0, sizes: [\"n_head*head_dim\", \"n_head_kv*head_dim\", \"n_head_kv*head_dim\"], take: {take}}}}}]}}"
        )
    }

    fn fused(q8: bool) -> PathBuf {
        let mut p = tiny("toyllama", q8);
        for i in 0..2 {
            let parts = ["attn_q", "attn_k", "attn_v"].map(|k| format!("blk.{i}.{k}.weight"));
            let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
            p = fuse(&p, &parts, &format!("blk.{i}.attn_qkv.weight"));
        }
        p
    }

    fn same_models(what: &str, a: (&Path, &[&str]), b: (&Path, &[&str])) {
        for p in PROFILES {
            let (sa, ra) = resolve_with("toyllama", a.0, a.1);
            let (sb, rb) = resolve_with("toyllama", b.0, b.1);
            let (ma, mb) = (load_r(sa, ra, p), load_r(sb, rb, p));
            same_steps(
                &format!("{what} {p:?}"),
                &steps(ma.as_causal_lm().unwrap(), 9, 4),
                &steps(mb.as_causal_lm().unwrap(), 9, 4),
            );
        }
    }

    /// A fused file with `split` overrides = the unfused file, bit-equal (row views, no copy).
    #[test]
    fn split() {
        let sets = [split_set("wq", 0), split_set("wk", 1), split_set("wv", 2)];
        let sets: Vec<&str> = sets.iter().map(String::as_str).collect();
        for q8 in [false, true] {
            same_models(
                &format!("split q8={q8}"),
                (&tiny("toyllama", q8), &[]),
                (&fused(q8), &sets),
            );
        }
    }

    fn dq(to: &str) -> String {
        format!(
            "blocks.block.body[ffn_up].w.w={{name: \"blk.{{i}}.ffn_up.weight\", via: [{{dequant: {to}}}]}}"
        )
    }

    /// Q8_0 decoded to F32 in the file, re-encoded by `dequant: q8_0` = the Q8_0 file (layer 1
    /// stays Q8_0: same type, no copy).
    #[test]
    fn dequant_q8() {
        let q = tiny("toyllama", true);
        let f = requant(&q, "blk.0.ffn_up.weight", GgmlType::F32);
        same_models("dequant q8_0", (&q, &[]), (&f, &[dq("q8_0").as_str()]));
    }

    /// `dequant: f32` of a Q8_0 tensor at load = the file that stores the decoded values.
    #[test]
    fn dequant_f32() {
        let q = tiny("toyllama", true);
        let mut f = q.clone();
        for i in 0..2 {
            f = requant(&f, &format!("blk.{i}.ffn_up.weight"), GgmlType::F32);
        }
        same_models("dequant f32", (&f, &[]), (&q, &[dq("f32").as_str()]));
    }
}

mod identity {
    use super::*;

    /// C5: `pre`, `layers [0, k)`, `layers [k, L)`, `post` of a tiny checkpoint = the plain graph
    /// model, logits bit-equal at every step, k ∈ {0, 1, L/2, L}.
    fn law(arch: &'static str, q8: bool) {
        let t = tiny(arch, q8);
        let l = n_layers(arch, &t);
        let mut ks = vec![0, 1, l / 2, l];
        ks.dedup();
        for p in PROFILES {
            let plain = load_graph(arch, &t, &opts(p));
            let want = steps(plain.as_causal_lm().unwrap(), 11, 5);
            for &k in &ks {
                let m = load_composed(arch, &identity_file(&t, k, l), p);
                let got = steps(m.as_causal_lm().unwrap(), 11, 5);
                same_steps(&format!("{arch} q8={q8} {p:?} k={k}"), &want, &got);
            }
        }
    }

    #[test]
    fn toyllama() {
        law("toyllama", false);
        law("toyllama", true);
    }

    #[test]
    fn qwen3() {
        law("qwen3", false);
    }

    /// The tiny qwen35 carries Prism transforms: they are planned per member (`a/<name>`).
    #[test]
    fn qwen35() {
        law("qwen35", false);
    }

    #[test]
    fn qwen35moe() {
        law("qwen35moe", false);
    }
}

mod state {
    use super::*;
    use konyok_graph::{LayerCacheKind, ScheduleRegistry};

    fn layout(m: &dyn konyok_graph::CausalLm) -> Vec<LayerCacheKind> {
        let s = ScheduleRegistry::require("sequential").unwrap();
        m.cache_layout(s).unwrap().layers
    }

    /// The composed graph of `file` on the host: logits of the last row of `tokens`.
    fn reference(file: &Path, tokens: &[u32]) -> Vec<f32> {
        let (o, src) = konyok_exec::open::resolve(
            open_mdf(file),
            &konyok_exec::open::Dirs::default(),
            &[],
            &no_refs,
            &LIM,
        )
        .unwrap();
        let mut g = konyok_ir::build::types(&o.r).unwrap();
        konyok_ir::build::weights(&mut g, &o.r).unwrap();
        konyok_ir::build::states(&mut g).unwrap();
        let v = konyok_exec::reference::eval_graph(&g, &o.r, src.as_ref(), tokens).unwrap();
        v[v.len() - VOCAB..].to_vec()
    }

    /// C4: a layer taken twice has two states: `[0, 2)` + `[1, 3)` of qwen35 is four cache slots,
    /// and the composed model equals the host reference (which keeps one state per slot).
    #[test]
    fn twice() {
        let t = tiny_e("qwen35", 128);
        let d = dir_with("twice", &[("a.gguf", &t)]);
        let parts: Vec<String> = [
            "{take: a.pre}",
            "{take: a.layers, range: [0, 2]}",
            "{take: a.layers, range: [1, 3]}",
            "{take: a.post}",
        ]
        .map(String::from)
        .to_vec();
        let f = compose_file(
            &d,
            "twice.mdf.yaml",
            &[("a", "{path: a.gguf}")],
            "a",
            &parts,
        );
        let m = load_composed("qwen35", &f, NumericsProfile::F32);
        let lm = m.as_causal_lm().unwrap();
        let plain = layout(
            load_graph("qwen35", &t, &opts(NumericsProfile::F32))
                .as_causal_lm()
                .unwrap(),
        );
        let got = layout(lm);
        assert_eq!(got.len(), 4);
        assert_eq!(
            got,
            vec![
                plain[0].clone(),
                plain[1].clone(),
                plain[1].clone(),
                plain[2].clone()
            ]
        );
        let ids = prompt(9, VOCAB);
        let mut c = new_cache(lm);
        let out = forward(lm, &[(&ids, false)], &mut [&mut c]);
        let want = reference(&f, &ids);
        let got = &out[0][out[0].len() - VOCAB..];
        for (i, (x, y)) in got.iter().zip(&want).enumerate() {
            assert!((x - y).abs() <= 1e-4 * y.abs().max(1.0), "[{i}] {x} vs {y}");
        }
    }

    /// C4: only taken layers get a cache slot; only taken tensors count in `estimate_bytes`.
    #[test]
    fn only_taken() {
        let t = tiny("qwen35", false);
        let d = dir_with("taken", &[("a.gguf", &t)]);
        let parts: Vec<String> = [
            "{take: a.pre}",
            "{take: a.layers, range: [3, 4]}",
            "{take: a.post}",
        ]
        .map(String::from)
        .to_vec();
        let f = compose_file(&d, "one.mdf.yaml", &[("a", "{path: a.gguf}")], "a", &parts);
        let m = load_composed("qwen35", &f, NumericsProfile::F32);
        assert_eq!(layout(m.as_causal_lm().unwrap()).len(), 1);

        let src = open_mdf(&f);
        let g = konyok_exec::arch::GraphArch { id: "qwen35" };
        use konyok_graph::ModelArch;
        let ra = g.resolve(src.as_ref()).unwrap();
        let o = opts(NumericsProfile::F32);
        let est = g
            .estimate_bytes(&konyok_graph::EstimateRequest {
                path: &f,
                source: src.as_ref(),
                resolved: &ra,
                options: &o,
            })
            .unwrap();
        let (op, _) = konyok_exec::open::resolve(
            src.clone(),
            &konyok_exec::open::Dirs::default(),
            &[],
            &no_refs,
            &LIM,
        )
        .unwrap();
        let mut seen = std::collections::BTreeSet::new();
        let mut want = op.copy_bytes;
        for w in &op.r.weights {
            if let Some(file) = &w.file
                && seen.insert((w.src.clone(), file.clone()))
            {
                want += src
                    .tensor(&format!("{}/{file}", w.src))
                    .unwrap()
                    .bytes
                    .len() as u64;
            }
        }
        assert_eq!(est.0, want);
        let whole = konyok_graph::stored_bytes(gguf(&t).as_ref()).unwrap();
        assert!(est.0 < whole.0, "{} vs {}", est.0, whole.0);
    }
}

mod franken {
    use super::*;

    /// Example (c) on tiny models: qwen35 (E 32) → qwen35moe (E 48) → qwen35, seeded glue.
    fn file() -> PathBuf {
        let a = tiny_e("qwen35", 32);
        let c = tiny_e("qwen35moe", 48);
        let d = dir_with("franken", &[("a.gguf", &a), ("c.gguf", &c)]);
        glue(&d.join("g.safetensors"), 32, 48, 5);
        let parts: Vec<String> = [
            "{take: a.pre}",
            "{take: a.layers, range: [0, 2]}",
            "{adapt: linear, w: {name: a2c.weight, src: g}, to: c.n_embd, norm: rms}",
            "{take: c.layers, range: [1, 3]}",
            "{adapt: linear, w: {name: c2a.weight, src: g}, to: a.n_embd}",
            "{take: a.layers, range: [2, 4]}",
            "{take: a.post}",
        ]
        .map(String::from)
        .to_vec();
        compose_file(
            &d,
            "franken.mdf.yaml",
            &[
                ("a", "{path: a.gguf}"),
                ("c", "{path: c.gguf}"),
                ("g", "{path: g.safetensors}"),
            ],
            "a",
            &parts,
        )
    }

    /// 16 greedy tokens; each step's logits.
    fn generate(f: &Path) -> (Vec<u32>, Vec<Vec<f32>>) {
        let m = load_composed("qwen35", f, NumericsProfile::F32);
        let lm = m.as_causal_lm().unwrap();
        let mut c = new_cache(lm);
        let mut toks = prompt(7, VOCAB);
        let mut out = forward(lm, &[(&toks, false)], &mut [&mut c]);
        let mut logits = vec![out[0].clone()];
        for _ in 0..16 {
            let last = out.last().unwrap();
            let next = argmax(&last[last.len() - VOCAB..]);
            toks.push(next);
            out = forward(lm, &[(&[next], false)], &mut [&mut c]);
            logits.push(out[0].clone());
        }
        (toks, logits)
    }

    #[test]
    fn generates() {
        let f = file();
        let (toks, logits) = generate(&f);
        let (o, src) = konyok_exec::open::resolve(
            open_mdf(&f),
            &konyok_exec::open::Dirs::default(),
            &[],
            &no_refs,
            &LIM,
        )
        .unwrap();
        assert_eq!(o.composed.as_ref().unwrap().seams.len(), 4);
        let mut g = konyok_ir::build::types(&o.r).unwrap();
        konyok_ir::build::weights(&mut g, &o.r).unwrap();
        konyok_ir::build::states(&mut g).unwrap();
        for (j, got) in logits.iter().enumerate() {
            let n = 7 + j;
            let want =
                konyok_exec::reference::eval_graph(&g, &o.r, src.as_ref(), &toks[..n]).unwrap();
            let want = &want[want.len() - VOCAB..];
            let got = &got[got.len() - VOCAB..];
            for (i, (x, y)) in got.iter().zip(want).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-4 * y.abs().max(1.0),
                    "step {j} [{i}] {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn is_deterministic() {
        let f = file();
        let (a, la) = generate(&f);
        let (b, lb) = generate(&f);
        assert_eq!(a, b);
        same_steps("franken A/A", &la, &lb);
    }

    /// The composed model's seams are typed (C1, `konyok_ir::seam::check`).
    #[test]
    fn seams_are_typed() {
        let f = file();
        let (o, _) = konyok_exec::open::resolve(
            open_mdf(&f),
            &konyok_exec::open::Dirs::default(),
            &[],
            &no_refs,
            &LIM,
        )
        .unwrap();
        let c = o.composed.unwrap();
        let gs = c
            .parts
            .iter()
            .map(|(k, r)| (k.clone(), konyok_ir::build::types(r).unwrap()))
            .collect();
        let tys = konyok_ir::seam::check(&c, &gs).unwrap();
        let w: Vec<String> = tys
            .iter()
            .map(|t| konyok_ir::print::show_ty(&t.have))
            .collect();
        assert_eq!(w, ["act[T,32]", "act[T,48]", "act[T,32]", "act[T,32]"]);
        assert!(tys.iter().all(|t| t.have == t.want));
    }
}
