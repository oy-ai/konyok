// SPDX-License-Identifier: Apache-2.0

//! M5 seams (konyok-m5m6 §2.3, written by 5T1). `check::` = 5E01 (C1: the stream type at every
//! seam, no implicit adaptation), accept `cargo test -p konyok-ir --test m5_seam check::`. `text::` =
//! the identity law C5 on headers (gate 5G01): `print::text` of an identity composition equals
//! the plain graph's, on the toy and on every header fixture with a built-in causal MDF.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod m5;
use konyok_core::Error;
use konyok_ir::seam::{SeamTy, check};
use konyok_ir::{Dim, VKind, VTy};
use m5::*;

fn act(w: u32) -> VTy {
    VTy::new(VKind::Act, &[Dim::T, Dim::C(w)])
}

fn both(w: u32) -> SeamTy {
    SeamTy {
        have: act(w),
        want: act(w),
    }
}

mod check {
    use super::*;

    #[test]
    fn example_c_in_small_types_every_seam() {
        let c = composed(&EXAMPLE_C);
        let got = check(&c, &graphs(&c)).unwrap();
        assert_eq!(got, vec![both(8), both(12), both(8), both(8)]);
    }

    #[test]
    fn the_identity_composition_has_equal_types() {
        let c = composed(&[
            "{take: a.pre}",
            "{take: a.layers, range: [0, 1]}",
            "{take: a.layers, range: [1, 2]}",
            "{take: a.post}",
        ]);
        assert_eq!(
            check(&c, &graphs(&c)).unwrap(),
            vec![both(8), both(8), both(8)]
        );
    }

    #[test]
    fn an_identity_adapter_keeps_the_type() {
        let c = composed(&[
            "{take: a.pre}",
            "{take: a.layers, range: [0, 1]}",
            "{adapt: identity}",
            "{take: a.layers, range: [1, 2]}",
            "{take: a.post}",
        ]);
        assert_eq!(
            check(&c, &graphs(&c)).unwrap(),
            vec![both(8), both(8), both(8)]
        );
    }

    #[test]
    fn equal_widths_of_two_sources_need_no_adapter() {
        let c = composed(&[
            "{take: a.pre}",
            "{adapt: linear, w: {name: a2c.weight, src: g}, to: b.n_embd}",
            "{take: b.layers, range: [0, 2]}",
            "{adapt: linear, w: {name: c2a.weight, src: g}, to: a.n_embd}",
            "{take: a.post}",
        ]);
        assert_eq!(check(&c, &graphs(&c)).unwrap(), vec![both(12), both(8)]);
    }

    #[test]
    fn a_missing_adapter_is_refused_with_both_parts_and_types() {
        let c = composed(&[
            "{take: a.pre}",
            "{take: a.layers, range: [0, 1]}",
            "{take: b.layers, range: [1, 2]}",
            "{take: a.post}",
        ]);
        let e = fails(check(&c, &graphs(&c)));
        assert!(matches!(e, Error::Format(_)), "{e:?}");
        let t = e.to_string();
        for want in ["act[T,8]", "act[T,12]", "a.layers", "b.layers"] {
            assert!(t.contains(want), "{want:?} missing in {t}");
        }
    }

    #[test]
    fn an_adapter_to_the_wrong_width_is_refused() {
        let c = composed(&[
            "{take: a.pre}",
            "{take: a.layers, range: [0, 1]}",
            "{adapt: linear, w: {name: c2a.weight, src: g}, to: a.n_embd}",
            "{take: b.layers, range: [0, 1]}",
            "{adapt: linear, w: {name: c2a.weight, src: g}, to: a.n_embd}",
            "{take: a.post}",
        ]);
        let e = fails(check(&c, &graphs(&c)));
        assert!(matches!(e, Error::Format(_)), "{e:?}");
        let t = e.to_string();
        assert!(t.contains("act[T,8]") && t.contains("act[T,12]"), "{t}");
    }

    #[test]
    fn the_post_of_another_width_is_refused() {
        let c = composed(&[
            "{take: a.pre}",
            "{adapt: linear, w: {name: a2c.weight, src: g}, to: b.n_embd}",
            "{take: b.layers, range: [0, 2]}",
            "{take: a.post}",
        ]);
        let e = fails(check(&c, &graphs(&c)));
        assert!(matches!(e, Error::Format(_)), "{e:?}");
        assert!(e.to_string().contains("a.post"), "{e}");
    }

    #[test]
    fn pad_and_slice_adapters_are_typed_through_the_adapt_brick() {
        let c = composed(&[
            "{take: a.pre}",
            "{take: a.layers, range: [0, 1]}",
            "{adapt: pad, to: b.n_embd}",
            "{take: b.layers, range: [0, 1]}",
            "{adapt: slice, to: a.n_embd, norm: rms}",
            "{take: a.layers, range: [1, 2]}",
            "{take: a.post}",
        ]);
        assert_eq!(
            check(&c, &graphs(&c)).unwrap(),
            vec![both(8), both(12), both(8), both(8)]
        );
    }

    #[test]
    fn a_pad_to_the_wrong_width_is_refused() {
        let c = composed(&[
            "{take: a.pre}",
            "{adapt: pad, to: 10}",
            "{take: b.layers, range: [0, 2]}",
            "{adapt: slice, to: a.n_embd}",
            "{take: a.post}",
        ]);
        let e = fails(check(&c, &graphs(&c)));
        assert!(e.to_string().contains("act[T,10]"), "{e}");
    }

    #[test]
    fn a_graph_missing_for_a_source_is_an_error() {
        let c = composed(&EXAMPLE_C);
        let mut gs = graphs(&c);
        gs.remove("b");
        let e = fails(check(&c, &gs));
        assert!(matches!(e, Error::Format(_)), "{e:?}");
    }

    #[test]
    fn an_adapt_range_outside_the_nodes_is_an_error() {
        let mut c = composed(&EXAMPLE_C);
        let n = c.r.nodes.len();
        c.seams[1].adapt = n..n + 2;
        let e = fails(check(&c, &graphs(&c)));
        assert!(matches!(e, Error::Format(_)), "{e:?}");
    }

    #[test]
    fn no_seams_no_types() {
        let mut c = composed(&EXAMPLE_C);
        c.seams.clear();
        assert_eq!(check(&c, &graphs(&c)).unwrap(), vec![]);
    }
}

mod text {
    use super::*;
    use konyok_loader::{MetaValue, WeightSource};
    use konyok_mdf::resolved::{EmbeddedPolicy, SourceIx, Sources};
    use konyok_mdf::schema::Family;
    use std::collections::BTreeMap;
    use std::path::Path;

    /// The identity composition `pre`, `layers [0, k)`, `layers [k, L)`, `post` of the source
    /// `ix` whose document is `doc`, printed.
    fn identity_text(doc: &konyok_mdf::Node, ix: &SourceIx, k: u32, l: u32) -> String {
        try_identity_text(doc, ix, k, l).unwrap_or_else(|e| panic!("{e}"))
    }

    fn try_identity_text(
        doc: &konyok_mdf::Node,
        ix: &SourceIx,
        k: u32,
        l: u32,
    ) -> Result<String, String> {
        let text = format!(
            "mdf: 1\nopset: 1\nid: ident\nfamily: causal_lm\ntokenizer: a\nsources: {{a: {{path: a.gguf}}}}\ncompose:\n  - {{take: a.pre}}\n  - {{take: a.layers, range: [0, {k}]}}\n  - {{take: a.layers, range: [{k}, {l}]}}\n  - {{take: a.post}}\n"
        );
        let comp = konyok_mdf::yaml::parse(&text, &LIM).unwrap();
        let srcs = Sources(BTreeMap::from([("a".to_string(), ix.clone())]));
        let look = |_: &str, _: &SourceIx, _: Option<&str>| Ok(doc.clone());
        let c = konyok_mdf::compose::resolve(comp, &srcs, &look, &[], &LIM)
            .map_err(|e| format!("compose k={k}: {e}"))?;
        let g = konyok_ir::build::types(&c.r).map_err(|e| format!("types k={k}: {e}"))?;
        Ok(konyok_ir::print::text(&g))
    }

    fn plain_text(doc: &konyok_mdf::Node, ix: &SourceIx) -> Option<(String, u32)> {
        let srcs = Sources::main(ix.meta.clone(), ix.ti.clone());
        let r = konyok_mdf::resolve::resolve(doc.clone(), &srcs, &[], &LIM).ok()?;
        let g = konyok_ir::build::types(&r).ok()?;
        Some((konyok_ir::print::text(&g), r.kinds.len() as u32))
    }

    #[test]
    fn on_the_toy() {
        link();
        let doc = toy_doc();
        let ix = toy_ix(8);
        let (plain, l) = plain_text(&doc, &ix).unwrap();
        assert_eq!(l, 2);
        assert_eq!(identity_text(&doc, &ix, 1, l), plain);
    }

    /// Looped rows (5M01c): a split must not fall inside the loop, so
    /// these split at k in {0, n_input (end of the input block), n_input + n_recurrent (end of
    /// the loops), L} instead of L/2, and L/2 (inside the loop) is refused naming the loop.
    const LOOPED: [&str; 3] = ["dory-metal", "dory-cuda", "dory-flex"];

    /// Every header fixture whose built-in MDF (`layering::choose`) is a causal LM that resolves
    /// and types on its own header. Header fixtures keep only a digest of the tokenizer arrays, so
    /// the vocabulary C2 compares is a stand-in of one word, the same on both sides.
    #[test]
    fn on_every_header_fixture_with_a_built_in_mdf() {
        link();
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/headers");
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .collect();
        files.sort();
        let (mut compared, mut bad) = (Vec::new(), Vec::new());
        for f in files {
            let name = f.file_stem().unwrap().to_string_lossy().to_string();
            let h =
                konyok_loader::header::from_json(&std::fs::read_to_string(&f).unwrap()).unwrap();
            let mut meta = h.metadata().clone();
            let Ok(chosen) =
                konyok_mdf::layering::choose(&meta, None, None, EmbeddedPolicy::PreferRev, &LIM)
            else {
                continue;
            };
            let doc = konyok_mdf::yaml::parse(&chosen.yaml, &LIM).unwrap();
            if konyok_mdf::schema::from_node(&doc).unwrap().family != Family::CausalLm {
                continue;
            }
            meta.0
                .entry("tokenizer.ggml.tokens".into())
                .or_insert_with(|| MetaValue::Array(vec![MetaValue::Str(format!("<{name}>"))]));
            let ix = SourceIx {
                ti: konyok_mdf::tensors::index(&h).unwrap(),
                meta,
            };
            let Some((plain, l)) = plain_text(&doc, &ix) else {
                continue;
            };
            if l < 2 {
                continue;
            }
            let ks = if LOOPED.contains(&name.as_str()) {
                let hp = |k: &str| {
                    let a = ix
                        .meta
                        .get("general.architecture")
                        .unwrap()
                        .as_str()
                        .unwrap();
                    ix.meta.get(&format!("{a}.{k}")).unwrap().as_u64().unwrap() as u32
                };
                let (n_in, n_rec) = (hp("input_layer_count"), hp("recurrent_layer_count"));
                match try_identity_text(&doc, &ix, l / 2, l) {
                    Err(e) if e.contains("inside the loop") => {}
                    other => bad.push(format!("{name}: k = L/2 not refused: {other:?}")),
                }
                vec![0, n_in, n_in + n_rec, l]
            } else {
                vec![l / 2]
            };
            for k in ks {
                match try_identity_text(&doc, &ix, k, l) {
                    Ok(t) if t == plain => {}
                    Ok(t) => {
                        let at = t.lines().zip(plain.lines()).position(|(a, b)| a != b);
                        bad.push(format!("{name} k={k}: text differs at line {at:?}"));
                    }
                    Err(e) => bad.push(format!("{name} k={k}: {}", &e[..e.len().min(300)])),
                }
            }
            compared.push(name);
        }
        assert!(
            bad.is_empty(),
            "C5 on headers fails for:\n{}",
            bad.join("\n")
        );
        assert!(compared.len() >= 3, "compared only {compared:?}");
    }
}
