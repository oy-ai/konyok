// SPDX-License-Identifier: Apache-2.0

//! NV4 (konyok-m3v.md §4): a language model with an image span, on `tests/data/toy_media.mdf.yaml` (two
//! attention layers, `inject` with `pos: mrope`, `rope` `imrope` reading `pos`; its tiny file from
//! `konyok_mdf::tiny::tiny_gguf` with toyllama's dims) and stub encoder rows.
//! * `reference`: `reference::eval_vals` with `tokens`, `media`, `media_pos` and two sequences in one call
//!   (one with a 2×2 image between text, one text only) = each sequence alone; the image changes the
//!   logits of its sequence (the rows are injected). → V12-10.
//! * `eager` (V12-20) and `qwen35` (V12-22: the tiny qwen35 with `hparams.img.value = 9`): `GraphModel`
//!   on single-brick kernels = `eval_vals`.
//! * `gemma4_*` (V14-09): the built-in gemma4 MDF with an image span seen whole (`span: bidir`),
//!   reference and `GraphModel` with and without the lifts.
//! * `qwen35_lifts` (V12-17, 18): the `qwen35` case with the lifts on; the attention lifts take
//!   `rope(q|k, pos)` (`f_attn_nrk` prepared, T02-q35-wire) and rotate at the rows of `pos`.
//!
//! The other eager cases of the NV4 row (`lifts`, `attach`) need the NV4 arms of
//! `model.rs` and `eager/batch.rs` (deferred until M2b EB1 / E06 land); they are added with those arms.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::ty::{Graph, HostVal, SeqRows};
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use std::path::PathBuf;
use std::sync::Arc;

const IMG: u32 = 9;

/// The tiny toymedia checkpoint, resolved, and its graph.
fn toy() -> (Arc<dyn WeightSource>, Resolved, Graph) {
    link();
    let yaml = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/toy_media.mdf.yaml"),
    )
    .unwrap();
    let dims: Vec<(String, konyok_loader::MetaValue)> = konyok_mdf::tiny::tiny_dims("toyllama")
        .unwrap()
        .into_iter()
        .map(|(k, v)| match k.strip_prefix("toyllama.") {
            Some(rest) => (format!("toymedia.{rest}"), v),
            None if k == "general.architecture" => {
                (k, konyok_loader::MetaValue::Str("toymedia".into()))
            }
            None => (k, v),
        })
        .collect();
    tiny_lm(&yaml, dims, "toymedia")
}

/// V14-09: the built-in gemma4 MDF (inject span bidir, attend span on lim) on its tiny dims, the
/// image placeholder `img` moved into the tiny vocabulary (`IMG`); `span` = the inject's span
/// (`bidir` as shipped, or `causal` for the comparison).
fn gemma4(span: &str) -> (Arc<dyn WeightSource>, Resolved, Graph) {
    link();
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let yaml = konyok_mdf::MdfRegistry::require("gemma4")
        .unwrap()
        .def()
        .yaml;
    assert!(yaml.contains("img: {value: 258880}") && yaml.contains("span: bidir"));
    let yaml = yaml
        .replace("img: {value: 258880}", &format!("img: {{value: {IMG}}}"))
        .replace("span: bidir", &format!("span: {span}"));
    tiny_lm(
        &yaml,
        konyok_mdf::tiny::tiny_dims("gemma4").unwrap(),
        "gemma4",
    )
}

/// [`tiny_of_yaml`] with its typed graph.
fn tiny_lm(
    yaml: &str,
    dims: Vec<(String, konyok_loader::MetaValue)>,
    name: &str,
) -> (Arc<dyn WeightSource>, Resolved, Graph) {
    let (src, r) = tiny_of_yaml(yaml, dims, name);
    let g = typed(&r);
    (src, r, g)
}

/// One sequence: its tokens, and the encoder rows of its images with their grid positions.
struct Seq {
    tokens: Vec<u32>,
    media: Vec<f32>,
    media_pos: Vec<u32>,
}

/// `eval_vals` over `seqs` in one call (each at position 0); the logits, one row per sequence.
fn logits(
    src: &dyn WeightSource,
    r: &Resolved,
    g: &Graph,
    seqs: &[&Seq],
    e: usize,
) -> Vec<Vec<f32>> {
    let (mut tokens, mut media, mut media_pos, mut rows) = (vec![], vec![], vec![], vec![]);
    for (slot, s) in seqs.iter().enumerate() {
        let r0 = tokens.len();
        tokens.extend(&s.tokens);
        media.extend(&s.media);
        media_pos.extend(&s.media_pos);
        rows.push(SeqRows {
            rows: r0..tokens.len(),
            pos0: 0,
            slot,
            shift: 0,
        });
    }
    let n_media = media.len() / e;
    let inputs = [
        (
            "tokens",
            HostVal::U32 {
                shape: vec![tokens.len()],
                data: tokens,
            },
        ),
        (
            "media",
            HostVal::F32 {
                shape: vec![n_media, e],
                data: media,
            },
        ),
        (
            "media_pos",
            HostVal::U32 {
                shape: vec![n_media, 4],
                data: media_pos,
            },
        ),
    ];
    let vals = konyok_exec::reference::eval_vals(g, r, src, &inputs, &rows).unwrap();
    let out = g.logits.expect("logits");
    match vals[out as usize].clone().expect("logits written") {
        HostVal::F32 { shape, data } => {
            assert_eq!(shape[0], seqs.len(), "one logits row per sequence");
            data.chunks(shape[1]).map(<[f32]>::to_vec).collect()
        }
        v => panic!("logits: {v:?}"),
    }
}

fn close(what: &str, a: &[f32], b: &[f32], tol: f32) {
    let worst = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(a.len() == b.len() && worst <= tol, "{what}: |Δ| {worst}");
}

#[test]
fn reference() {
    let (src, r, g) = toy();
    reference_case(src.as_ref(), &r, &g);
}

/// Batched = alone for an image sequence and a text sequence; other encoder rows move the logits.
fn reference_case(src: &dyn WeightSource, r: &Resolved, g: &Graph) {
    let e = match r.hparams.get("n_embd") {
        Some(konyok_mdf::resolved::Val::Int(v)) => *v as usize,
        v => panic!("n_embd: {v:?}"),
    };
    let img = Seq {
        tokens: vec![1, 2, 3, IMG, IMG, IMG, IMG, 4, 5],
        media: seeded(4 * e, 41, 0.5),
        media_pos: vec![0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0],
    };
    let text = Seq {
        tokens: vec![6, 7, 8],
        media: vec![],
        media_pos: vec![],
    };
    let both = logits(src, r, g, &[&img, &text], e);
    let one = logits(src, r, g, &[&img], e);
    let two = logits(src, r, g, &[&text], e);
    close("image sequence, alone vs batched", &both[0], &one[0], 1e-5);
    close("text sequence, alone vs batched", &both[1], &two[0], 1e-5);
    let other = Seq {
        media: seeded(4 * e, 42, 0.5),
        ..img
    };
    let moved = logits(src, r, g, &[&other], e);
    let diff = moved[0]
        .iter()
        .zip(&one[0])
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(diff > 1e-4, "the injected rows reach the logits ({diff})");
}

/// A stub vision encoder: per image key, the rows given to it (grid `[gh, gw]`).
struct Stub(Vec<(u64, [u32; 2], Vec<f32>)>, usize);

impl konyok_media::VisionEncoder for Stub {
    fn prepare(&self, _bytes: &[u8]) -> konyok_core::Result<konyok_media::Media> {
        Err(konyok_core::Error::Unsupported("stub".into()))
    }
    fn encode(&self, m: &konyok_media::Media) -> konyok_core::Result<konyok_media::Rows> {
        let (_, grid, data) = self.0.iter().find(|(k, _, _)| *k == m.key).unwrap();
        Ok(konyok_media::Rows {
            n: data.len() / self.1,
            dim: self.1,
            data: data.clone(),
            grid: *grid,
        })
    }
}

fn span(at: usize, key: u64, grid: [u32; 2]) -> konyok_graph::MediaSpan {
    konyok_graph::MediaSpan {
        at,
        media: Arc::new(konyok_media::Media {
            key,
            n_tokens: (grid[0] * grid[1]) as usize,
            pre: konyok_media::Pre {
                entries: Vec::new(),
                tiles: [1, 1],
                overview: None,
            },
            lead: Vec::new(),
            tail: Vec::new(),
            pad: IMG,
            grid,
        }),
    }
}

/// V12-20: `GraphModel` binds `media` (the encoder rows of the spans inside the call) and
/// `media_pos` (`(0, y, x, 0)` per grid row): two sequences in one forward, on single-brick
/// kernels, equal `eval_vals` (the `reference` case); the image is prefilled in a chunk of its own
/// and then decoded after.
#[test]
fn eager() {
    let (src, r, g) = toy();
    eager_case(src, r, g, None);
}

/// V12-22: the tiny qwen35 (`models/qwen35.mdf.yaml` with `inject` and `pos` into the attention
/// block's ropes) with `hparams.img.value = 9`, resolved, and its graph.
fn qwen35_tiny() -> (Arc<dyn WeightSource>, Resolved, Graph) {
    let path = tiny("qwen35", false);
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&path).unwrap());
    let lim = konyok_mdf::Limits::DEFAULT;
    let doc = konyok_mdf::yaml::parse(
        konyok_mdf::MdfRegistry::require("qwen35")
            .unwrap()
            .def()
            .yaml,
        &lim,
    )
    .unwrap();
    let srcs = konyok_mdf::resolved::Sources::main(
        src.metadata().clone(),
        konyok_mdf::tensors::index(src.as_ref()).unwrap(),
    );
    let over = [konyok_mdf::patch::parse_set(&format!("hparams.img.value={IMG}"), &lim).unwrap()];
    let r = konyok_mdf::resolve::resolve(doc, &srcs, &over, &lim).unwrap();
    assert!(
        r.inputs().iter().any(|(n, _)| *n == "media"),
        "qwen35 reads `media`"
    );
    let mut g = konyok_ir::build::types(&r).unwrap();
    konyok_ir::build::weights(&mut g, &r).unwrap();
    konyok_ir::build::states(&mut g).unwrap();
    (src, r, g)
}

/// V12-22: the `reference` case on the tiny qwen35.
#[test]
fn qwen35_reference() {
    let (src, r, g) = qwen35_tiny();
    reference_case(src.as_ref(), &r, &g);
}

/// V12-22: the `eager` case on the tiny qwen35 (lifts off; its file carries the Prism Hadamard
/// transform, which `eval_vals` and the loader both apply).
#[test]
fn qwen35() {
    let (src, r, g) = qwen35_tiny();
    eager_case(src, r, g, None);
}

/// V12-17, 18: the `qwen35` case with the lifts on: the attention lift matches `rope(q|k, pos)` and
/// is prepared (not declined to the single bricks), and the image rows rotate at their M-RoPE
/// positions (= `eval_vals`). T02-q35-wire: the merged `f_attn_nrk` takes the whole block (the
/// split `f_attn_gated` + `f_attn_kv` where its guard declines); its composed path rotates at
/// the rows of `pos` as they do.
#[test]
fn qwen35_lifts() {
    let (src, r, g) = qwen35_tiny();
    eager_case(src, r, g, Some(&["f_attn_nrk"]));
}

/// `GraphModel` (single-brick kernels, a stub encoder) = `eval_vals`: an image sequence and a text
/// sequence in one call, the image sequence in chunks, a decode step after the image. `lifts`:
/// `None` = every lift off, else the lifts on and these among the prepared kernels.
fn eager_case(src: Arc<dyn WeightSource>, r: Resolved, g: Graph, lifts: Option<&[&str]>) {
    use konyok_graph::{CausalLm, ForwardBatch, ForwardCtx, LoadOptions, SeqChunk, SequenceCache};
    let e = match r.hparams.get("n_embd") {
        Some(konyok_mdf::resolved::Val::Int(v)) => *v as usize,
        v => panic!("n_embd: {v:?}"),
    };
    let rows = seeded(4 * e, 41, 0.5);
    let img = Seq {
        tokens: vec![1, 2, 3, IMG, IMG, IMG, IMG, 4, 5],
        media: rows.clone(),
        media_pos: vec![0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0],
    };
    let text = Seq {
        tokens: vec![6, 7, 8],
        media: vec![],
        media_pos: vec![],
    };
    let want = logits(src.as_ref(), &r, &g, &[&img, &text], e);
    let opts = LoadOptions {
        n_ctx: 64,
        ..LoadOptions::default()
    };
    let mut m = graph_model(&src, &r, lifts.is_some(), opts).unwrap();
    for want in lifts.unwrap_or_default() {
        let preps = m.preps.lock().unwrap();
        assert!(
            preps.keys().any(|(id, _)| id == want),
            "{want} is not prepared (declined?)"
        );
    }
    m.vision = Some(Arc::new(Stub(vec![(77, [2, 2], rows)], e)));
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let layout = m.cache_layout(s).unwrap();
    let mut c0 = konyok_cache::contiguous::ContiguousSequenceCache::new(&layout, 64);
    let mut c1 = konyok_cache::contiguous::ContiguousSequenceCache::new(&layout, 64);
    let chunk = |t: &[u32], pos0: usize, media: Vec<konyok_graph::MediaSpan>| SeqChunk {
        tokens: t.to_vec(),
        pos0,
        all_logits: false,
        adapter: None,
        media,
    };
    let sp = || vec![span(3, 77, [2, 2])];
    let fwd = |b: ForwardBatch, cs: &mut [&mut dyn SequenceCache]| -> Vec<Vec<f32>> {
        let mut ctx = ForwardCtx {
            schedule: s,
            tap: None,
        };
        m.forward(&b, cs, &mut ctx)
            .unwrap()
            .logits
            .into_iter()
            .map(|t| t.into_data().try_to_vec::<f32>().unwrap())
            .collect()
    };
    let got = fwd(
        ForwardBatch {
            seqs: vec![chunk(&img.tokens, 0, sp()), chunk(&text.tokens, 0, vec![])],
        },
        &mut [&mut c0, &mut c1],
    );
    close(
        "image sequence, eager vs reference",
        &got[0],
        &want[0],
        1e-4,
    );
    close("text sequence, eager vs reference", &got[1], &want[1], 1e-4);
    let mut c2 = konyok_cache::contiguous::ContiguousSequenceCache::new(&layout, 64);
    fwd(
        ForwardBatch {
            seqs: vec![chunk(&img.tokens[..3], 0, vec![])],
        },
        &mut [&mut c2],
    );
    fwd(
        ForwardBatch {
            seqs: vec![chunk(&img.tokens[3..7], 3, sp())],
        },
        &mut [&mut c2],
    );
    let last = fwd(
        ForwardBatch {
            seqs: vec![chunk(&img.tokens[7..], 7, sp())],
        },
        &mut [&mut c2],
    );
    close("image sequence in chunks", &last[0], &want[0], 1e-4);
    let step = fwd(
        ForwardBatch {
            seqs: vec![chunk(&[10], 9, sp())],
        },
        &mut [&mut c2],
    );
    let mut longer = img.tokens.clone();
    longer.push(10);
    let want2 = logits(
        src.as_ref(),
        &r,
        &g,
        &[&Seq {
            tokens: longer,
            media: img.media.clone(),
            media_pos: img.media_pos.clone(),
        }],
        e,
    );
    close("decode after the image", &step[0], &want2[0], 1e-4);
}

/// The width of the model's rows (`n_embd`).
fn n_embd(r: &Resolved) -> usize {
    match r.hparams.get("n_embd") {
        Some(konyok_mdf::resolved::Val::Int(v)) => *v as usize,
        v => panic!("n_embd: {v:?}"),
    }
}

/// V14-09 (konyok-m3v §5.3): gemma4 with an image, its rows seen whole (`inject span: bidir`,
/// `attend span: true`; llama.cpp's non-causal gemma4v image chunk): batched = alone, and the
/// logits differ from the same graph with `span: causal` (the image rows see each other).
#[test]
fn gemma4_image_rows_see_each_other() {
    let (src, r, g) = gemma4("bidir");
    let e = n_embd(&r);
    let img = Seq {
        tokens: vec![1, 2, IMG, IMG, IMG, IMG, 3, 4],
        media: seeded(4 * e, 43, 0.5),
        media_pos: vec![0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0],
    };
    let text = Seq {
        tokens: vec![5, 6, 7],
        media: vec![],
        media_pos: vec![],
    };
    let both = logits(src.as_ref(), &r, &g, &[&img, &text], e);
    let one = logits(src.as_ref(), &r, &g, &[&img], e);
    close(
        "gemma4 image sequence, alone vs batched",
        &both[0],
        &one[0],
        1e-5,
    );
    let (cs, cr, cg) = gemma4("causal");
    let causal = logits(cs.as_ref(), &cr, &cg, &[&img], e);
    let diff = causal[0]
        .iter()
        .zip(&one[0])
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(
        diff > 1e-4,
        "bidir image rows differ from causal ones ({diff})"
    );
    let t_b = logits(src.as_ref(), &r, &g, &[&text], e);
    let t_c = logits(cs.as_ref(), &cr, &cg, &[&text], e);
    close("gemma4 text, bidir vs causal", &t_b[0], &t_c[0], 0.0);
}

/// V14-09: `GraphModel` runs gemma4 with an image (the stub encoder's rows) equal to `eval_vals`,
/// with the lifts on (f_qkn_attn takes `attend(q, lim)`) and off (k_inject, k_attend_span).
#[test]
fn gemma4_eager_with_and_without_lifts() {
    use konyok_graph::{CausalLm, ForwardBatch, ForwardCtx, LoadOptions, SeqChunk, SequenceCache};
    let (src, r, g) = gemma4("bidir");
    let e = n_embd(&r);
    let rows = seeded(4 * e, 44, 0.5);
    let img = Seq {
        tokens: vec![1, 2, IMG, IMG, IMG, IMG, 3, 4],
        media: rows.clone(),
        media_pos: vec![0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0],
    };
    let text = Seq {
        tokens: vec![5, 6, 7],
        media: vec![],
        media_pos: vec![],
    };
    let want = logits(src.as_ref(), &r, &g, &[&img, &text], e);
    let lifts: Vec<&str> = konyok_ir::KernelRegistry::all()
        .into_iter()
        .filter(|k| k.decl().lifted)
        .map(|k| k.id())
        .collect();
    for off in [false, true] {
        let (device, caps) = dev();
        let mut opts = LoadOptions {
            n_ctx: 64,
            ..LoadOptions::default()
        };
        if off {
            opts.kernel_force = [("fusion.disable".to_string(), lifts.join(","))].into();
        }
        let path = std::path::PathBuf::from("gemma4.gguf");
        let req = konyok_graph::LoadRequest {
            path: &path,
            source: src.clone(),
            resolved: konyok_mdf::compat::to_resolved_arch(&r).unwrap(),
            transforms: Default::default(),
            device,
            caps,
            options: &opts,
        };
        let mut m = konyok_exec::model::GraphModel::load(req, r.clone()).unwrap();
        m.vision = Some(Arc::new(Stub(vec![(78, [2, 2], rows.clone())], e)));
        let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
        let layout = m.cache_layout(s).unwrap();
        let mut c0 = konyok_cache::contiguous::ContiguousSequenceCache::new(&layout, 64);
        let mut c1 = konyok_cache::contiguous::ContiguousSequenceCache::new(&layout, 64);
        let chunk = |t: &[u32], media: Vec<konyok_graph::MediaSpan>| SeqChunk {
            tokens: t.to_vec(),
            pos0: 0,
            all_logits: false,
            adapter: None,
            media,
        };
        let b = ForwardBatch {
            seqs: vec![
                chunk(&img.tokens, vec![span(2, 78, [2, 2])]),
                chunk(&text.tokens, vec![]),
            ],
        };
        let mut ctx = ForwardCtx {
            schedule: s,
            tap: None,
        };
        let cs: &mut [&mut dyn SequenceCache] = &mut [&mut c0, &mut c1];
        let got: Vec<Vec<f32>> = m
            .forward(&b, cs, &mut ctx)
            .unwrap()
            .logits
            .into_iter()
            .map(|t| t.into_data().try_to_vec::<f32>().unwrap())
            .collect();
        let what = if off { "lifts off" } else { "lifts on" };
        close(&format!("gemma4 image, {what}"), &got[0], &want[0], 1e-4);
        close(&format!("gemma4 text, {what}"), &got[1], &want[1], 1e-4);
    }
}

/// V12-21: the language-model side of the vision attachment from its opts (`begin`, `end`, `pad`
/// tokenized with special tokens; `pad` one token equal to the `inject` token, an empty `pad` is
/// that token). Encoder loading itself (`as_vision()` some) waits for V12-19.
#[test]
fn attach() {
    use konyok_exec::arch::vision_lm_side;
    use konyok_mdf::resolved::Val;
    use std::collections::BTreeMap;
    let (src, _, _) = toy();
    let tok = konyok_tokenizer::tokenizer_for(src.as_ref()).unwrap();
    let id = |t: &str| konyok_testkit::tiny::qwen35::token_id(t).unwrap();
    let opts = |b: &str, e: &str, p: &str| -> BTreeMap<String, Val> {
        [("begin", b), ("end", e), ("pad", p)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), Val::Str(v.to_string())))
            .collect()
    };
    let img = id("<tool_call>");
    let lm = vision_lm_side(
        tok.as_ref(),
        "vision",
        &opts("<|im_start|>", "<|im_end|>", "<tool_call>"),
        Some(img),
        true,
    )
    .unwrap();
    assert_eq!(
        (lm.lead, lm.tail, lm.pad, lm.mrope),
        (vec![id("<|im_start|>")], vec![id("<|im_end|>")], img, true)
    );
    let lm = vision_lm_side(tok.as_ref(), "vision", &opts("", "", ""), Some(img), false).unwrap();
    assert_eq!((lm.lead.len(), lm.tail.len(), lm.pad), (0, 0, img));
    for p in ["<think>", "<tool_call><tool_call>"] {
        let e =
            vision_lm_side(tok.as_ref(), "vision", &opts("", "", p), Some(img), false).unwrap_err();
        assert_eq!(e.kind(), konyok_core::ErrorKind::Format, "{p}: {e}");
    }
    assert!(vision_lm_side(tok.as_ref(), "vision", &opts("", "", ""), None, false).is_err());
}

/// The tiny qwen35 next to the tiny qwen35v mmproj, loaded by `GraphArch` with the vision opts set
/// to the tiny vocabulary's special tokens (`begin` / `end` / `pad`) and `img` = `pad`'s id;
/// `mmproj`: `None` = the sidecar sibling (`*mmproj*.gguf` beside the model), `Some(path)` = the
/// registry's `mmproj =` key (6S01: `attach.vision.src = { path }`).
fn qwen35_with_mmproj(sibling: bool) -> (konyok_exec::model::GraphModel, u32) {
    use konyok_graph::{LoadOptions, ModelArch};
    let tok = |t: &str| konyok_testkit::tiny::qwen35::token_id(t).unwrap();
    let pad = tok("<tool_call>");
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "konyok-vision-e2e-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    ));
    let (mdir, pdir) = (dir.join("model"), dir.join("proj"));
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::create_dir_all(&pdir).unwrap();
    let model = mdir.join("tiny-qwen35.gguf");
    std::fs::copy(tiny("qwen35", false), &model).unwrap();
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/vision/tiny/qwen35v.gguf");
    let proj = if sibling {
        mdir.join("tiny-mmproj.gguf")
    } else {
        pdir.join("encoder.gguf")
    };
    std::fs::copy(&fixture, &proj).unwrap();
    let mut set = serde_json::json!({
        "hparams.img.value": pad,
        "attach.vision.opts.begin": "<|im_start|>",
        "attach.vision.opts.end": "<|im_end|>",
        "attach.vision.opts.pad": "<tool_call>",
    });
    if !sibling {
        set["attach.vision.src"] = serde_json::json!({ "path": proj.display().to_string() });
    }
    let opts = LoadOptions {
        n_ctx: 256,
        extra: serde_json::json!({ "mdf": { "set": set } }),
        ..LoadOptions::default()
    };
    let (device, caps) = dev();
    let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&model).unwrap());
    let arch = konyok_exec::arch::GraphArch { id: "qwen35" };
    let req = konyok_graph::LoadRequest {
        path: &model,
        source: src.clone(),
        resolved: arch.resolve(src.as_ref()).unwrap(),
        transforms: konyok_loader::transform::plan_all(src.as_ref()).unwrap(),
        device,
        caps,
        options: &opts,
    };
    (arch.load_graph(req).unwrap(), pad)
}

/// End to end (V12-19 + V12-21 + V12-22 + V12-20): the encoder comes up from the mmproj (sibling
/// and registry key), prepares and encodes a real image, and the model's forward with the image
/// span equals `eval_vals` fed the same encoder rows.
#[test]
fn qwen35_vision_e2e() {
    use konyok_graph::{CausalLm, ForwardBatch, ForwardCtx, Model, SeqChunk};
    let (_, pad) = qwen35_with_mmproj(false);
    let (m, _) = qwen35_with_mmproj(true);
    assert!(
        qwen35_with_mmproj(false).0.as_vision().is_some(),
        "registry `mmproj =`"
    );
    let v = m.as_vision().expect("sidecar sibling mmproj");
    let png = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/vision/icon.png"),
    )
    .unwrap();
    let media = v.prepare(&png).unwrap();
    assert_eq!(media.pad, pad);
    let rows = v.encode(&media).unwrap();
    let [gh, gw] = rows.grid;
    assert_eq!(rows.n, (gh * gw) as usize);
    let mut tokens = vec![1, 2];
    tokens.extend(&media.lead);
    let at = tokens.len();
    tokens.extend(std::iter::repeat_n(pad, rows.n));
    tokens.extend(&media.tail);
    tokens.extend([3, 4]);
    let mut media_pos = Vec::new();
    for y in 0..gh {
        for x in 0..gw {
            media_pos.extend([0, y, x, 0]);
        }
    }
    let src: Arc<dyn WeightSource> =
        Arc::from(konyok_loader::open_weights(&tiny("qwen35", false)).unwrap());
    let want = logits(
        src.as_ref(),
        &m.r,
        &m.g,
        &[&Seq {
            tokens: tokens.clone(),
            media: rows.data.clone(),
            media_pos,
        }],
        rows.dim,
    );
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let layout = m.cache_layout(s).unwrap();
    let mut c = konyok_cache::contiguous::ContiguousSequenceCache::new(&layout, 256);
    let mut ctx = ForwardCtx {
        schedule: s,
        tap: None,
    };
    let out = m
        .forward(
            &ForwardBatch {
                seqs: vec![SeqChunk {
                    tokens,
                    pos0: 0,
                    all_logits: false,
                    adapter: None,
                    media: vec![konyok_graph::MediaSpan {
                        at,
                        media: Arc::new(media),
                    }],
                }],
            },
            &mut [&mut c],
            &mut ctx,
        )
        .unwrap();
    let got = out.logits[0]
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    close(
        "qwen35 + mmproj, forward vs eval_vals",
        &got,
        &want[0],
        1e-3,
    );
}
