// SPDX-License-Identifier: Apache-2.0

//! Weight readers, weight transforms, arch specs, tokenizer factories, chat templates (task
//! storage).
//!
//! Model-free tests run on the tiny models of `konyok_testkit::tiny`; tests marked `[models]` need the
//! real checkpoints (`KONYOK_MOUNT_MODELS=1 scripts/ci.sh`) and print "skipped" otherwise.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::{DType, GgmlType};
use konyok_loader::source::{MetaValue, WeightSource};
use konyok_loader::transform::{InputTransform, TransformRegistry, plan_all};
use konyok_loader::{FormatRegistry, ResolvedArch, open_weights};
use konyok_testkit::{golden_dir, models, tiny};
use konyok_tokenizer::chat::{ChatMessage, ChatOptions, ChatTemplate};
use konyok_tokenizer::stream::Detokenizer;
use konyok_tokenizer::{TokenizerRegistry, tokenizer_with_factory};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

struct Tiny {
    gguf: PathBuf,
    laya: PathBuf,
}

fn tiny_models() -> &'static Tiny {
    static T: OnceLock<Tiny> = OnceLock::new();
    T.get_or_init(|| {
        let _ = super::linked();
        let dir = tiny::scratch_dir("storage");
        Tiny {
            gguf: tiny::qwen35::write(&dir, 7).unwrap(),
            laya: tiny::laya::write(&dir, 11).unwrap(),
        }
    })
}

/// Expected row-major shape of every tensor a qwen35 spec names, from the resolved hparams.
fn qwen35_expected(r: &ResolvedArch, n_vocab: usize) -> BTreeMap<String, Vec<usize>> {
    let h = |k: &str| r.hp_u64(k).unwrap() as usize;
    let (e, ff, nh, nkv) = (h("n_embd"), h("n_ff"), h("n_head"), h("n_head_kv"));
    let (hk, hv) = (h("head_dim_k"), h("head_dim_v"));
    let (ds, ng, nv, di, dc) = (
        h("ssm_d_state"),
        h("ssm_n_group"),
        h("ssm_dt_rank"),
        h("ssm_d_inner"),
        h("ssm_d_conv"),
    );
    let qkv = 2 * ng * ds + di;
    let mut m = BTreeMap::new();
    let mut put = |site: &str, s: Vec<usize>| {
        m.insert(site.to_string(), s);
    };
    put("tok_embd", vec![n_vocab, e]);
    put("output_norm", vec![e]);
    put("output", vec![n_vocab, e]);
    for l in &r.layers {
        let p = |s: &str| format!("layers.{}.{s}", l.index);
        put(&p("attn_norm"), vec![e]);
        put(&p("post_attn_norm"), vec![e]);
        put(&p("ffn_gate"), vec![ff, e]);
        put(&p("ffn_up"), vec![ff, e]);
        put(&p("ffn_down"), vec![e, ff]);
        if l.kind == "attention" {
            put(&p("wq"), vec![2 * nh * hk, e]);
            put(&p("wk"), vec![nkv * hk, e]);
            put(&p("wv"), vec![nkv * hv, e]);
            put(&p("wo"), vec![e, nh * hv]);
            put(&p("q_norm"), vec![hk]);
            put(&p("k_norm"), vec![hk]);
        } else {
            put(&p("wqkv"), vec![qkv, e]);
            put(&p("wqkv_gate"), vec![di, e]);
            put(&p("conv1d"), vec![qkv, dc]);
            put(&p("dt_bias"), vec![nv]);
            put(&p("a"), vec![nv]);
            put(&p("beta"), vec![nv, e]);
            put(&p("alpha"), vec![nv, e]);
            put(&p("ssm_norm"), vec![di / nv]);
            put(&p("ssm_out"), vec![e, di]);
        }
    }
    m
}

/// Expected row-major shape of every tensor the laya spec names.
fn laya_expected(r: &ResolvedArch, act_hidden: usize) -> BTreeMap<String, Vec<usize>> {
    let h = |k: &str| r.hp_u64(k).unwrap() as usize;
    let (d, ff, v) = (h("d_model"), h("d_ff"), h("vocab"));
    let mut m = BTreeMap::new();
    let mut put = |site: &str, s: Vec<usize>| {
        m.insert(site.to_string(), s);
    };
    put("tok_embeddings", vec![v, d]);
    put("emb_norm", vec![d]);
    put("final_norm", vec![d]);
    put("type_emb", vec![3, d]);
    put("temperature", vec![3]);
    for i in 0..2 {
        let p = |s: &str| format!("head{i}_{s}");
        put(&p("in_proj_w"), vec![3 * d, d]);
        put(&p("in_proj_b"), vec![3 * d]);
        put(&p("out_proj_w"), vec![d, d]);
        put(&p("out_proj_b"), vec![d]);
        put(&p("linear1_w"), vec![4 * d, d]);
        put(&p("linear1_b"), vec![4 * d]);
        put(&p("linear2_w"), vec![d, 4 * d]);
        put(&p("linear2_b"), vec![d]);
        for n in ["norm1", "norm2"] {
            put(&p(&format!("{n}_w")), vec![d]);
            put(&p(&format!("{n}_b")), vec![d]);
        }
    }
    put("scorer_norm_w", vec![d]);
    put("scorer_norm_b", vec![d]);
    put("scorer_fc1_w", vec![d, d]);
    put("scorer_fc1_b", vec![d]);
    put("scorer_fc2_w", vec![1, d]);
    put("scorer_fc2_b", vec![1]);
    put("act_fc1_w", vec![act_hidden, d + 4]);
    put("act_fc1_b", vec![act_hidden]);
    put("act_fc2_w", vec![2, act_hidden]);
    put("act_fc2_b", vec![2]);
    for l in &r.layers {
        let p = |s: &str| format!("layers.{}.{s}", l.index);
        put(&p("attn_norm"), vec![d]);
        put(&p("wqkv"), vec![3 * d, d]);
        put(&p("wo"), vec![d, d]);
        put(&p("mlp_norm"), vec![d]);
        put(&p("wi"), vec![2 * ff, d]);
        put(&p("wo_mlp"), vec![d, ff]);
    }
    m
}

/// Every spec tensor exists (or is an absent optional) and has the expected shape.
fn assert_spec_tensors(
    r: &ResolvedArch,
    src: &dyn WeightSource,
    expected: &BTreeMap<String, Vec<usize>>,
) {
    r.check_tensors(src).unwrap();
    let names: BTreeSet<String> = src.tensor_names().into_iter().collect();
    let mut checked = 0;
    for (site, t) in r.all_tensors() {
        let Some(name) = t.locate(&names).unwrap() else {
            assert!(t.optional, "{site}");
            continue;
        };
        let want = expected
            .get(&site)
            .unwrap_or_else(|| panic!("no expectation for {site}"));
        let got = src.tensor(name).unwrap().shape;
        assert_eq!(&got, want, "{site} = {name}");
        checked += 1;
    }
    assert!(checked > 0);
}

fn resolve(src: &dyn WeightSource) -> (&'static str, ResolvedArch) {
    let arch = konyok_graph::detect_arch(src.metadata()).unwrap();
    let r = arch.spec().unwrap().resolve(src.metadata()).unwrap();
    (konyok_core::Plugin::id(arch), r)
}

fn kinds(r: &ResolvedArch, kind: &str) -> Vec<usize> {
    r.layers
        .iter()
        .filter(|l| l.kind == kind)
        .map(|l| l.index)
        .collect()
}

#[test]
fn readers_sniff_and_open_their_own_formats() {
    let t = tiny_models();
    let laya_file = t.laya.join("model.safetensors");
    let ids = FormatRegistry::ids();
    assert!(
        ids.contains(&"gguf") && ids.contains(&"safetensors"),
        "{ids:?}"
    );
    for r in FormatRegistry::all() {
        let id = konyok_core::Plugin::id(r);
        for (p, owner) in [
            (&t.gguf, "gguf"),
            (&t.laya, "safetensors"),
            (&laya_file, "safetensors"),
        ] {
            assert_eq!(r.can_open(p), id == owner, "{id} on {}", p.display());
            if id == owner {
                let s = r.open(p).unwrap();
                assert_eq!(s.format(), owner);
                assert!(!s.tensor_names().is_empty());
            }
        }
        assert!(!r.can_open(Path::new("/definitely/not/here")));
    }
    assert_eq!(open_weights(&t.gguf).unwrap().format(), "gguf");
    assert_eq!(open_weights(&t.laya).unwrap().format(), "safetensors");
    assert!(open_weights(&t.gguf.with_extension("nope")).is_err());
}

#[test]
fn tiny_gguf_reads_back_what_was_written() {
    let t = tiny_models();
    let src = open_weights(&t.gguf).unwrap();
    let d = tiny::qwen35::Qwen35Dims::default();
    let written = tiny::qwen35::tensors(&d, 7);
    assert_eq!(src.tensor_names().len(), written.len());
    for (name, shape, ty, bytes) in written {
        let r = src.tensor(&name).unwrap();
        assert_eq!(r.shape, shape, "{name}");
        assert_eq!(r.ggml_type, Some(ty), "{name}");
        assert_eq!(r.bytes.as_slice(), &bytes[..], "{name}");
        let want = match ty {
            GgmlType::F32 => DType::F32,
            GgmlType::BF16 => DType::BF16,
            _ => DType::quant("q2_0").unwrap(),
        };
        assert_eq!(r.dtype, want, "{name}");
    }
    let m = src.metadata();
    assert_eq!(m.str("general.architecture").unwrap(), "qwen35");
    assert_eq!(m.u64("qwen35.block_count").unwrap(), 4);
}

#[test]
fn tiny_safetensors_reads_back_what_was_written() {
    let t = tiny_models();
    let src = open_weights(&t.laya).unwrap();
    let written = tiny::laya::tensors(&tiny::laya::LayaDims::default(), 11);
    assert_eq!(src.tensor_names().len(), written.len());
    for (name, st) in written {
        let r = src.tensor(&name).unwrap();
        assert_eq!(r.shape, st.shape, "{name}");
        assert_eq!(r.bytes.as_slice(), &st.data[..], "{name}");
        assert_eq!(
            r.dtype,
            if name == "temperature" {
                DType::F32
            } else {
                DType::F16
            }
        );
    }
    let m = src.metadata();
    assert_eq!(m.str("hf.encoder.config.model_type").unwrap(), "modernbert");
    assert_eq!(m.u64("hf.rl_agent_config.head_layers").unwrap(), 2);
    assert!(
        m.get("hf.multilingual.rl_agent_config.head_layers")
            .is_none()
    );
    assert!(m.get("hf.tokenizer.tokenizer_config.cls_token").is_some());
}

/// Positions to corrupt: every header byte plus a deterministic sample of data bytes.
fn positions(len: usize, header: usize) -> Vec<usize> {
    let mut rng = tiny::Rng::new(99);
    let mut v: Vec<usize> = (0..header.min(len)).collect();
    v.extend((0..400).map(|_| (rng.next_u64() as usize) % len));
    v
}

fn no_panic<T>(what: &str, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => panic!("{what}: the reader panicked"),
    }
}

#[test]
fn gguf_reader_rejects_corruption_without_panicking() {
    let t = tiny_models();
    let img = std::fs::read(&t.gguf).unwrap();
    let ok = konyok_loader::gguf::GgufFile::from_bytes(
        Path::new("x"),
        konyok_core::SharedBytes::from_vec(img.clone()),
    )
    .unwrap();
    let header = ok.data_offset();
    let parse = |b: Vec<u8>| {
        konyok_loader::gguf::GgufFile::from_bytes(
            Path::new("x"),
            konyok_core::SharedBytes::from_vec(b),
        )
    };
    let last_end = ok
        .tensor_infos()
        .values()
        .map(|i| header as u64 + i.offset + i.n_bytes.unwrap())
        .max()
        .unwrap() as usize;
    for n in positions(last_end, header) {
        let r = no_panic("gguf truncation", || parse(img[..n].to_vec()));
        assert!(r.is_err(), "truncated to {n} bytes still parsed");
    }
    let mut accepted = 0;
    for i in positions(img.len(), header) {
        for mask in [0x01u8, 0x80, 0xff] {
            let mut c = img.clone();
            c[i] ^= mask;
            if let Ok(g) = no_panic("gguf flip", || parse(c)) {
                accepted += 1;
                for n in g.tensor_names() {
                    let _ = no_panic("gguf tensor()", || g.tensor(&n));
                }
            }
        }
    }
    assert!(accepted > 0, "flips of data bytes must still parse");
    let dir = tiny::scratch_dir("gguf-flip");
    for (k, i) in [4usize, 9, 17, 25, header - 3].into_iter().enumerate() {
        let mut c = img.clone();
        c[i] ^= 0xff;
        let p = dir.join(format!("f{k}.gguf"));
        std::fs::write(&p, c).unwrap();
        let _ = no_panic("open_weights", || open_weights(&p));
    }
    tiny::cleanup(&dir);
}

#[test]
fn safetensors_reader_rejects_corruption_without_panicking() {
    let t = tiny_models();
    let img = std::fs::read(t.laya.join("model.safetensors")).unwrap();
    let header = 8 + u64::from_le_bytes(img[..8].try_into().unwrap()) as usize;
    let parse = |b: Vec<u8>| {
        konyok_loader::safetensors::SafetensorsSource::from_images(
            Path::new("x"),
            vec![(
                "m.safetensors".into(),
                konyok_core::SharedBytes::from_vec(b),
            )],
            BTreeMap::new(),
        )
    };
    for n in positions(img.len(), header) {
        let r = no_panic("safetensors truncation", || parse(img[..n].to_vec()));
        assert!(r.is_err(), "truncated to {n} bytes still parsed");
    }
    for i in positions(img.len(), header) {
        for mask in [0x01u8, 0x20, 0xff] {
            let mut c = img.clone();
            c[i] ^= mask;
            if let Ok(s) = no_panic("safetensors flip", || parse(c)) {
                for n in s.tensor_names() {
                    let _ = no_panic("safetensors tensor()", || s.tensor(&n));
                }
            }
        }
    }
}

#[test]
fn weights_sha256_is_stable_and_is_the_file_hash() {
    let t = tiny_models();
    for p in [&t.gguf, &t.laya] {
        let a = open_weights(p).unwrap().weights_sha256().unwrap();
        let b = open_weights(p).unwrap().weights_sha256().unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
        let file = if p.is_dir() {
            p.join("model.safetensors")
        } else {
            (*p).clone()
        };
        assert_eq!(
            a,
            konyok_loader::source::sha256_hex(&std::fs::read(file).unwrap())
        );
    }
    let ml = open_weights(&t.laya.join("multilingual")).unwrap();
    assert_ne!(
        ml.weights_sha256().unwrap(),
        open_weights(&t.laya).unwrap().weights_sha256().unwrap()
    );
}

#[test]
fn every_arch_spec_parses_and_matches_only_its_models() {
    let _ = super::linked();
    let t = tiny_models();
    let srcs = [
        (open_weights(&t.gguf).unwrap(), "qwen35"),
        (open_weights(&t.laya).unwrap(), "laya"),
        (open_weights(&t.laya.join("multilingual")).unwrap(), "laya"),
    ];
    for a in konyok_graph::ArchRegistry::all() {
        let spec = a.spec().unwrap();
        assert_eq!(spec.id, konyok_core::Plugin::id(a));
        for (s, owner) in &srcs {
            assert_eq!(spec.matches(s.metadata()), spec.id == *owner, "{}", spec.id);
        }
    }
}

#[test]
fn tiny_qwen35_resolves_with_the_qwen35_spec() {
    let t = tiny_models();
    let src = open_weights(&t.gguf).unwrap();
    let (id, r) = resolve(src.as_ref());
    assert_eq!(id, "qwen35");
    assert_eq!(r.layers.len(), 4);
    assert_eq!(kinds(&r, "attention"), [3]);
    assert_eq!(kinds(&r, "gdn"), [0, 1, 2]);
    let n_vocab = tiny::qwen35::vocab().0.len();
    assert_spec_tensors(&r, src.as_ref(), &qwen35_expected(&r, n_vocab));
}

#[test]
fn tiny_laya_resolves_both_checkpoints() {
    let t = tiny_models();
    for (p, n, d) in [
        (t.laya.clone(), 3, 32),
        (t.laya.join("multilingual"), 2, 16),
    ] {
        let src = open_weights(&p).unwrap();
        let (id, r) = resolve(src.as_ref());
        assert_eq!(id, "laya");
        assert_eq!(r.layers.len(), n);
        assert_eq!(r.hp_u64("d_model").unwrap(), d);
        assert_eq!(kinds(&r, "global"), [0]);
        assert!(!r.layers[0].tensors["attn_norm"].name.is_empty());
        assert_spec_tensors(&r, src.as_ref(), &laya_expected(&r, 256));
    }
}

#[test]
fn prism_plan_on_the_tiny_model() {
    let t = tiny_models();
    let src = open_weights(&t.gguf).unwrap();
    assert!(TransformRegistry::ids().contains(&"prism_hadamard"));
    let plan = plan_all(src.as_ref()).unwrap();
    let d = tiny::qwen35::Qwen35Dims::default();
    let folded = tiny::qwen35::folded_weights(&d);
    assert_eq!(plan.len(), folded.len() + 1);
    for name in &folded {
        let width = *src.tensor(name).unwrap().shape.last().unwrap();
        match &plan[name] {
            InputTransform::Hadamard {
                block,
                signs,
                grouped_perm,
            } => {
                assert_eq!(*block, d.hadamard_block);
                assert_eq!(signs.as_ref().unwrap().len(), width, "{name}");
                let want = name.contains("ssm_out").then_some((16, 2, 2));
                assert_eq!(*grouped_perm, want, "{name}");
            }
            other => panic!("{name}: {other:?}"),
        }
    }
    assert!(matches!(
        plan["token_embd.weight"],
        InputTransform::InverseHadamardAfterLookup { block: 64, signs: Some(ref s) } if s.len() == d.n_embd
    ));
    assert!(
        plan_all(open_weights(&t.laya).unwrap().as_ref())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn every_tokenizer_factory_round_trips_on_the_tiny_models() {
    let t = tiny_models();
    assert_eq!(TokenizerRegistry::ids(), ["gguf_bpe", "hf_json"]);
    let cases: [(PathBuf, &str, Vec<&str>); 3] = [
        (t.gguf.clone(), "gguf_bpe", tiny::qwen35::sample_texts()),
        (t.laya.clone(), "hf_json", tiny::laya::sample_texts()),
        (
            t.laya.join("multilingual"),
            "hf_json",
            tiny::laya::sample_texts(),
        ),
    ];
    for (p, factory, texts) in cases {
        let src = open_weights(&p).unwrap();
        for f in TokenizerRegistry::all() {
            assert_eq!(
                f.can_build(src.as_ref()),
                konyok_core::Plugin::id(f) == factory,
                "{}",
                p.display()
            );
        }
        let (id, tok) = tokenizer_with_factory(src.as_ref()).unwrap();
        assert_eq!(id, factory);
        assert!(tok.vocab_size() > 256);
        for text in texts {
            let ids = tok.encode(text, false).unwrap();
            assert!(ids.iter().all(|&i| (i as usize) < tok.vocab_size()));
            let has_special = text.contains('[') || text.contains('<');
            let dec = tok.decode(&ids, false).unwrap();
            let bytes: Vec<u8> = ids
                .iter()
                .flat_map(|&i| tok.token_bytes(i).unwrap())
                .collect();
            if factory == "gguf_bpe" || !has_special {
                assert_eq!(dec, text, "{factory} round trip");
                assert_eq!(
                    String::from_utf8(bytes.clone()).unwrap(),
                    text,
                    "{factory} bytes"
                );
            }
            let mut d = Detokenizer::new();
            let mut s = String::new();
            for &i in &ids {
                s += &d.push(i, &tok.token_bytes(i).unwrap());
            }
            s += &d.finish();
            assert_eq!(s, String::from_utf8_lossy(&bytes));
        }
        assert!(tok.decode(&[u32::MAX], false).is_err());
        assert!(tok.token_bytes(u32::MAX).is_err());
    }
}

#[test]
fn gguf_bpe_follows_llama_cpp_on_the_tiny_vocab() {
    let t = tiny_models();
    let src = open_weights(&t.gguf).unwrap();
    let (_, tok) = tokenizer_with_factory(src.as_ref()).unwrap();
    let id = |s: &str| tiny::qwen35::token_id(s).unwrap();
    assert_eq!(tok.encode(" the", false).unwrap(), [id("Ġthe")]);
    assert_eq!(tok.encode("hell", false).unwrap(), [id("hell")]);
    let ids = tok.encode("<|im_start|>x<|im_end|>", false).unwrap();
    assert_eq!(ids, [id("<|im_start|>"), id("x"), id("<|im_end|>")]);
    assert!(tok.encode("<|im_sta", false).unwrap().len() > 1);
    assert_eq!(tok.decode(&ids, true).unwrap(), "x");
    assert_eq!(
        tok.decode(&[id("<think>"), id("x")], true).unwrap(),
        "<think>x"
    );
    assert_eq!(tok.decode(&[id("<|unused_0|>")], false).unwrap(), "");
    let sp = tok.special();
    assert_eq!(sp.eos, Some(id("<|im_end|>")));
    assert_eq!(sp.bos, Some(id("<|endoftext|>")));
    assert_eq!(
        sp.eot,
        [id("<|endoftext|>"), id("<|im_end|>"), id("<|fim_pad|>")]
    );
    assert!(tok.chat_template().unwrap().contains("<|im_start|>"));
    assert_eq!(tok.encode("", true).unwrap(), Vec::<u32>::new());
}

#[test]
fn tiny_chat_template_renders_tool_calls() {
    let t = tiny_models();
    let src = open_weights(&t.gguf).unwrap();
    let (_, tok) = tokenizer_with_factory(src.as_ref()).unwrap();
    let tpl = ChatTemplate::new(tok.chat_template().unwrap()).unwrap();
    assert!(tpl.caps().object_arguments);
    let msgs = vec![
        ChatMessage::new("user", " hi "),
        ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(serde_json::json!([{"type": "function",
                "function": {"name": "f", "arguments": "{\"b\": 2.5, \"a\": \"x\"}"}}])),
            ..ChatMessage::default()
        },
        ChatMessage::new("tool", "ok"),
    ];
    let opts = ChatOptions {
        add_generation_prompt: true,
        ..ChatOptions::default()
    };
    let out = tpl.render(&msgs, &opts).unwrap();
    assert_eq!(
        out,
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<tool_call>\n<function=f>\n<parameter=b>\n2.5\n</parameter>\n<parameter=a>\nx\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    let ids = tok.encode(&out, false).unwrap();
    let im_start = tiny::qwen35::token_id("<|im_start|>").unwrap();
    assert_eq!(ids.iter().filter(|&&i| i == im_start).count(), 4);
}

fn bonsai() -> Option<Box<dyn WeightSource>> {
    let _ = super::linked();
    match models::bonsai_gguf() {
        Some(p) => Some(open_weights(&p).unwrap()),
        None => None,
    }
}

#[test]
fn models_bonsai_inspect_facts() {
    let Some(src) = bonsai() else {
        return models::skip("models_bonsai_inspect_facts", "bonsai");
    };
    let (id, r) = resolve(src.as_ref());
    assert_eq!(id, "qwen35");
    assert_eq!(r.layers.len(), 64);
    let attn: Vec<usize> = (3..64).step_by(4).collect();
    assert_eq!(kinds(&r, "attention"), attn);
    assert_eq!(kinds(&r, "gdn").len(), 48);
    let u = |k: &str| r.hp_u64(k).unwrap();
    for (k, v) in [
        ("n_layer", 64),
        ("n_ctx_train", 262_144),
        ("n_embd", 5120),
        ("n_ff", 17408),
        ("n_head", 24),
        ("n_head_kv", 4),
        ("head_dim_k", 256),
        ("head_dim_v", 256),
        ("rope_dims", 64),
        ("ssm_d_conv", 4),
        ("ssm_d_state", 128),
        ("ssm_n_group", 16),
        ("ssm_dt_rank", 48),
        ("ssm_d_inner", 6144),
        ("full_attention_interval", 4),
        ("n_layer_nextn", 0),
    ] {
        assert_eq!(u(k), v, "{k}");
    }
    assert_eq!(r.hp_f64("rope_theta").unwrap(), 1e7);
    assert!((r.hp_f64("rms_eps").unwrap() - 1e-6).abs() < 1e-12);
    assert_eq!(
        r.hparams["rope_sections"],
        MetaValue::Array([11, 11, 10, 0].map(MetaValue::Int).to_vec())
    );
    let m = src.metadata();
    assert_eq!(m.str("tokenizer.ggml.pre").unwrap(), "qwen35");
    assert_eq!(
        m.require("tokenizer.ggml.tokens")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        248_320
    );
    assert_eq!(m.u64("tokenizer.ggml.eos_token_id").unwrap(), 248_046);
    let names = src.tensor_names();
    assert_eq!(names.len(), 851);
    let mut by_type: BTreeMap<u32, usize> = BTreeMap::new();
    for n in &names {
        *by_type
            .entry(src.tensor(n).unwrap().ggml_type.unwrap().0)
            .or_default() += 1;
    }
    assert_eq!(by_type, BTreeMap::from([(0, 353), (30, 96), (142, 402)]));
    assert_spec_tensors(&r, src.as_ref(), &qwen35_expected(&r, 248_320));
}

#[test]
fn models_bonsai_prism_plan() {
    let Some(src) = bonsai() else {
        return models::skip("models_bonsai_prism_plan", "bonsai");
    };
    let plan = plan_all(src.as_ref()).unwrap();
    let folded = src
        .metadata()
        .require("prism.hadamard.weight_names")
        .unwrap()
        .as_array()
        .unwrap()
        .len();
    assert_eq!(folded, 401);
    assert_eq!(plan.len(), 402);
    let mut widths = BTreeSet::new();
    let mut grouped = 0;
    for (name, tr) in &plan {
        match tr {
            InputTransform::Hadamard {
                block,
                signs,
                grouped_perm,
            } => {
                assert_eq!(*block, 1024);
                let s = signs.as_ref().unwrap();
                assert_eq!(s.len(), *src.tensor(name).unwrap().shape.last().unwrap());
                widths.insert(s.len());
                if name.contains(".ssm_out.") {
                    assert_eq!(*grouped_perm, Some((128, 16, 3)), "{name}");
                    grouped += 1;
                } else {
                    assert_eq!(*grouped_perm, None, "{name}");
                }
            }
            InputTransform::InverseHadamardAfterLookup { block, signs } => {
                assert_eq!(name, "token_embd.weight");
                assert_eq!((*block, signs.as_ref().unwrap().len()), (1024, 5120));
            }
        }
    }
    assert_eq!(widths, BTreeSet::from([5120, 6144, 17408]));
    assert_eq!(grouped, 48);
}

fn read_jsonl(p: &Path) -> (serde_json::Value, Vec<serde_json::Value>) {
    let text = std::fs::read_to_string(p).unwrap();
    let mut lines = text.split('\n').filter(|l| !l.is_empty());
    let header = serde_json::from_str(lines.next().unwrap()).unwrap();
    (
        header,
        lines.map(|l| serde_json::from_str(l).unwrap()).collect(),
    )
}

fn corpus() -> Vec<String> {
    let (first, rest) = read_jsonl(&golden_dir().join("tokenizer/corpus.jsonl"));
    std::iter::once(first)
        .chain(rest)
        .map(|v| v["text"].as_str().unwrap().to_string())
        .collect()
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn tokenizer_corpus_is_large_and_varied() {
    let c = corpus();
    assert!(c.len() >= 1000, "{}", c.len());
    let any = |f: &dyn Fn(&str) -> bool| c.iter().filter(|s| f(s)).count();
    assert!(
        any(&|s| s.chars().any(|c| ('а'..='я').contains(&c))) > 50,
        "RU"
    );
    assert!(any(&|s| s.contains('ř') || s.contains('ů')) > 20, "CS");
    assert!(
        any(&|s| s.chars().any(|c| c as u32 >= 0x1F300)) > 20,
        "emoji"
    );
    assert!(
        any(&|s| s.contains("<|im_start|>") || s.contains("[MASK]")) > 10,
        "specials"
    );
    assert!(
        any(&|s| s.contains("   ") || s.contains("\t\t")) > 10,
        "whitespace runs"
    );
    assert!(any(&|s| s.contains('{') && s.contains("\":")) > 10, "JSON");
}

#[test]
fn models_bonsai_tokenizer_matches_llama_tokenize() {
    let Some(src) = bonsai() else {
        return models::skip("models_bonsai_tokenizer_matches_llama_tokenize", "bonsai");
    };
    let (factory, tok) = tokenizer_with_factory(src.as_ref()).unwrap();
    assert_eq!(factory, "gguf_bpe");
    let texts = corpus();
    let (header, rows) = read_jsonl(&golden_dir().join("tokenizer/bonsai.jsonl"));
    assert_eq!(rows.len(), texts.len(), "{header}");
    let mut bad = Vec::new();
    for r in &rows {
        let i = r["i"].as_u64().unwrap() as usize;
        let want = ids(&r["ids"]);
        let got = tok.encode(&texts[i], false).unwrap();
        if got != want {
            bad.push(format!("#{i} {:?}: want {want:?} got {got:?}", texts[i]));
            continue;
        }
        assert_eq!(tok.decode(&got, false).unwrap(), texts[i], "#{i} decode");
        let bytes: Vec<u8> = got
            .iter()
            .flat_map(|&t| tok.token_bytes(t).unwrap())
            .collect();
        assert_eq!(bytes, texts[i].as_bytes(), "#{i} bytes");
        let mut d = Detokenizer::new();
        let mut s = String::new();
        for chunk in bytes.chunks(1) {
            s += &d.push(0, chunk);
        }
        s += &d.finish();
        assert_eq!(s, texts[i]);
    }
    assert!(
        bad.is_empty(),
        "{} of {} differ:\n{}",
        bad.len(),
        rows.len(),
        bad.join("\n")
    );
}

#[test]
fn models_bonsai_chat_template_matches_apply_template() {
    let Some(src) = bonsai() else {
        return models::skip(
            "models_bonsai_chat_template_matches_apply_template",
            "bonsai",
        );
    };
    let (_, tok) = tokenizer_with_factory(src.as_ref()).unwrap();
    let tpl = ChatTemplate::new(tok.chat_template().unwrap()).unwrap();
    let caps = tpl.caps();
    assert!(caps.system_role && caps.object_arguments, "{caps:?}");
    let piece =
        |id: Option<u32>| id.map(|i| String::from_utf8(tok.token_bytes(i).unwrap()).unwrap());
    let (_, rows) = read_jsonl(&golden_dir().join("chat/bonsai.jsonl"));
    assert!(rows.len() >= 20);
    let mut bad = Vec::new();
    for r in &rows {
        let name = r["name"].as_str().unwrap();
        let req = &r["request"];
        let msgs: Vec<ChatMessage> = serde_json::from_value(req["messages"].clone()).unwrap();
        let mut opts = ChatOptions {
            add_generation_prompt: req
                .get("add_generation_prompt")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            tools: req.get("tools").cloned(),
            bos_token: piece(tok.special().bos),
            eos_token: piece(tok.special().eos),
            ..ChatOptions::default()
        };
        if let Some(k) = req.get("chat_template_kwargs").and_then(|k| k.as_object()) {
            opts.kwargs = k.clone();
        }
        match (
            tpl.render(&msgs, &opts),
            r.get("prompt").and_then(|p| p.as_str()),
        ) {
            (Ok(got), Some(want)) if got == want => {}
            (Err(_), None) => {}
            (got, want) => bad.push(format!("{name}: want {want:?}\n  got {got:?}")),
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn models_laya_inspect_facts() {
    let _ = super::linked();
    let Some(root) = models::laya_snapshot() else {
        return models::skip("models_laya_inspect_facts", "laya");
    };
    let cases = [
        (
            root.clone(),
            28usize,
            1024u64,
            16u64,
            2624u64,
            50_368u64,
            10_000.0,
        ),
        (
            root.join("multilingual"),
            22,
            768,
            12,
            1152,
            256_000,
            160_000.0,
        ),
    ];
    for (p, n, d, heads, ff, vocab, theta_local) in cases {
        let src = open_weights(&p).unwrap();
        let (id, r) = resolve(src.as_ref());
        assert_eq!(id, "laya", "{}", p.display());
        assert_eq!(r.layers.len(), n);
        let globals: Vec<usize> = (0..n).step_by(3).collect();
        assert_eq!(kinds(&r, "global"), globals);
        for (k, v) in [
            ("d_model", d),
            ("n_head", heads),
            ("d_ff", ff),
            ("vocab", vocab),
        ] {
            assert_eq!(r.hp_u64(k).unwrap(), v, "{k}");
        }
        assert_eq!(r.hp_u64("local_window").unwrap(), 128);
        assert_eq!(r.hp_u64("head_layers").unwrap(), 2);
        assert_eq!(r.hp_f64("rope_theta_global").unwrap(), 160_000.0);
        assert_eq!(r.hp_f64("rope_theta_local").unwrap(), theta_local);
        assert_eq!(r.hp_f64("norm_eps").unwrap(), 1e-5);
        assert_spec_tensors(&r, src.as_ref(), &laya_expected(&r, 256));
        for name in src.tensor_names() {
            let t = src.tensor(&name).unwrap();
            let want = if name == "temperature" {
                DType::F32
            } else {
                DType::F16
            };
            assert_eq!(t.dtype, want, "{name}");
        }
        assert_eq!(src.weights_sha256().unwrap().len(), 64);
    }
}

#[test]
fn models_laya_tokenizers_match_python_tokenizers() {
    let _ = super::linked();
    let Some(root) = models::laya_snapshot() else {
        return models::skip("models_laya_tokenizers_match_python_tokenizers", "laya");
    };
    let texts = corpus();
    for (ckpt, p) in [
        ("english", root.clone()),
        ("multilingual", root.join("multilingual")),
    ] {
        let src = open_weights(&p).unwrap();
        let (factory, tok) = tokenizer_with_factory(src.as_ref()).unwrap();
        assert_eq!(factory, "hf_json");
        let (header, rows) = read_jsonl(&golden_dir().join(format!("tokenizer/laya-{ckpt}.jsonl")));
        assert_eq!(header["tokenizers"], "0.23.3");
        assert_eq!(rows.len(), texts.len());
        let mut bad = Vec::new();
        for r in &rows {
            let i = r["i"].as_u64().unwrap() as usize;
            let t = &texts[i];
            let got = tok.encode(t, false).unwrap();
            let got_sp = tok.encode(t, true).unwrap();
            let want = ids(&r["ids"]);
            if got != want || got_sp != ids(&r["ids_special"]) {
                bad.push(format!("#{i} {t:?}: want {want:?} got {got:?}"));
                continue;
            }
            if let Some(h) = r.get("hf_ids") {
                bad.push(format!("#{i}: transformers ids {h} differ from tokenizers"));
            }
            let dec = tok.decode(&got, false).unwrap();
            if dec != r["decoded"].as_str().unwrap() {
                bad.push(format!("#{i} decode: want {:?} got {dec:?}", r["decoded"]));
            }
        }
        assert!(
            bad.is_empty(),
            "{ckpt}: {} of {} differ:\n{}",
            bad.len(),
            rows.len(),
            bad.join("\n")
        );
    }
}
