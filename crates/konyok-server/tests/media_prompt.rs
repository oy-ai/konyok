// SPDX-License-Identifier: Apache-2.0

//! 3v NV5: the media path of the server. `media_prompt` (V12-15) lays an image out as its `lead`
//! tokens, `n_tokens` × `pad` (the span's `at`) and its `tail` tokens, from the model's vision
//! encoder (`Model::as_vision`); a job with media goes to the scheduler when the model has a
//! vision encoder (V12-14; its chunks list the span once V12-12 is in), else `Unsupported`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use burn::tensor::{Tensor, TensorData};
use konyok_cache::{SelectOutcome, SlotId, TokenSelector};
use konyok_core::{Bytes, ErrorKind, MemoryUsage, Plugin, Result, register};
use konyok_decode::testing::ByteTokenizer;
use konyok_graph::{
    ArchRegistry, CacheLayout, CausalLm, EstimateRequest, ForwardBatch, ForwardCtx, ForwardOutput,
    LayerCacheKind, LayerSchedule, LoadRequest, MediaSpan, Model, ModelArch, ModelInfo,
    SequenceCache,
};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{GgufValue, GgufWriter};
use konyok_media::{Media, Pre, Rows, VisionEncoder};
use konyok_runtime::{MemoryManager, ModelRegistry, RegistryConfig};
use konyok_server::config::ServerOptions;
use konyok_server::engine::{Engine, Event, Job};
use konyok_server::generate::media_prompt;
use konyok_tokenizer::{TokenId, Tokenizer};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const LEAD: u32 = 1;
const TAIL: u32 = 2;
const PAD: u32 = 3;

/// A vision encoder that prepares any image as `bytes.len()` rows (key = the first byte).
struct Enc;

impl VisionEncoder for Enc {
    fn prepare(&self, bytes: &[u8]) -> Result<Media> {
        Ok(Media {
            key: u64::from(bytes[0]),
            n_tokens: bytes.len(),
            pre: Pre {
                entries: Vec::new(),
                tiles: [1, 1],
                overview: None,
            },
            lead: vec![LEAD],
            tail: vec![TAIL],
            pad: PAD,
            grid: [1, bytes.len() as u32],
        })
    }
    fn encode(&self, m: &Media) -> Result<Rows> {
        Ok(Rows {
            n: m.n_tokens,
            dim: 1,
            data: vec![0.0; m.n_tokens],
            grid: m.grid,
        })
    }
}

/// The chunk spans the media model's forward saw: `(at, n_tokens)` per chunk.
static SPANS: Mutex<Vec<Vec<(usize, usize)>>> = Mutex::new(Vec::new());

struct MediaModel {
    info: ModelInfo,
    tok: ByteTokenizer,
    vision: bool,
}

impl std::fmt::Debug for MediaModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MediaModel")
    }
}

impl Model for MediaModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn memory(&self) -> MemoryUsage {
        MemoryUsage::default()
    }
    fn as_causal_lm(&self) -> Option<&dyn CausalLm> {
        Some(self)
    }
    fn as_vision(&self) -> Option<&dyn VisionEncoder> {
        self.vision.then_some(&Enc as &dyn VisionEncoder)
    }
}

impl CausalLm for MediaModel {
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        CacheLayout::for_schedule(&[LayerCacheKind::None], schedule)
    }
    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tok
    }
    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        _ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        let d = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let v = self.tok.vocab_size();
        let mut logits = Vec::new();
        for (c, cache) in batch.seqs.iter().zip(caches.iter_mut()) {
            SPANS
                .lock()
                .unwrap()
                .push(c.media.iter().map(|m| (m.at, m.media.n_tokens)).collect());
            cache.advance(c.tokens.len())?;
            let mut l = vec![0.0f32; v];
            l[usize::from(b'a')] = 1.0;
            logits.push(Tensor::from_data(TensorData::new(l, [1, v]), &d));
        }
        Ok(ForwardOutput { logits })
    }
}

const SPEC: &str = r#"
id = "srvmedia"
description = "konyok-server media-path test"
family = "causal_lm"
[match]
gguf_architecture = ["srvmedia"]
[layers]
count = 1
kinds = { uniform = { kind = "x" } }
[tensors]
x = "x"
[blocks.x]
"#;

#[derive(Debug)]
struct MediaArch;

impl Plugin for MediaArch {
    fn id(&self) -> &'static str {
        "srvmedia"
    }
}

impl ModelArch for MediaArch {
    fn spec(&self) -> Result<&ArchSpec> {
        static S: OnceLock<ArchSpec> = OnceLock::new();
        if let Some(s) = S.get() {
            return Ok(s);
        }
        let s = ArchSpec::from_toml(SPEC)?;
        Ok(S.get_or_init(|| s))
    }
    fn load(&self, req: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        let vision = req
            .source
            .metadata()
            .get("srvmedia.vision")
            .and_then(|v| v.as_u64())
            .unwrap()
            == 1;
        Ok(Box::new(MediaModel {
            info: ModelInfo {
                arch: "srvmedia".into(),
                family: konyok_loader::arch::ModelFamily::CausalLm,
                n_layers: 1,
                vocab_size: Some(ByteTokenizer::default().vocab_size()),
                n_ctx_train: None,
                weights_sha256: None,
                numerics: req.options.numerics,
            },
            tok: ByteTokenizer::default(),
            vision,
        }))
    }
    fn estimate_bytes(&self, _req: &EstimateRequest<'_>) -> Result<Bytes> {
        Ok(Bytes(1 << 20))
    }
}

register!(ArchRegistry, MediaArch);

/// Picks the largest logit.
struct Argmax;

impl TokenSelector for Argmax {
    fn select(&mut self, _: SlotId, logits: Tensor<2>) -> Result<SelectOutcome> {
        let l = logits.into_data().try_into_vec::<f32>().unwrap();
        let id = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
        Ok(SelectOutcome::Last {
            id: id as TokenId,
            logprob: None,
        })
    }
}

fn model(vision: bool) -> MediaModel {
    MediaModel {
        info: ModelInfo {
            arch: "srvmedia".into(),
            family: konyok_loader::arch::ModelFamily::CausalLm,
            n_layers: 1,
            vocab_size: None,
            n_ctx_train: None,
            weights_sha256: None,
            numerics: konyok_graph::LoadOptions::default().numerics,
        },
        tok: ByteTokenizer::default(),
        vision,
    }
}

fn m() -> &'static str {
    konyok_server::media::marker()
}

#[test]
fn layout() {
    let (lm, tok) = (model(true), ByteTokenizer::default());
    let mut media = Vec::new();
    let text = format!("ab{}cd", m());
    let p = media_prompt(&lm, &tok, &text, &[vec![7u8; 9]], &mut media).unwrap();
    let head = tok.encode("ab", true).unwrap();
    let want: Vec<TokenId> = [
        head.clone(),
        vec![LEAD],
        vec![PAD; 9],
        vec![TAIL],
        tok.encode("cd", false).unwrap(),
    ]
    .concat();
    assert_eq!(p, want);
    assert_eq!(media.len(), 1);
    assert_eq!(media[0].at, head.len() + 1, "at = the first placeholder");
    assert_eq!((media[0].media.key, media[0].media.n_tokens), (7, 9));
}

#[test]
fn two_images() {
    let (lm, tok) = (model(true), ByteTokenizer::default());
    let mut media = Vec::new();
    let text = format!("x{0}{0}y", m());
    let p = media_prompt(&lm, &tok, &text, &[vec![1u8; 2], vec![2u8; 3]], &mut media).unwrap();
    let head = tok.encode("x", true).unwrap();
    let want: Vec<TokenId> = [
        head.clone(),
        vec![LEAD, PAD, PAD, TAIL],
        vec![LEAD, PAD, PAD, PAD, TAIL],
        tok.encode("y", false).unwrap(),
    ]
    .concat();
    assert_eq!(p, want);
    let at: Vec<(usize, u64)> = media.iter().map(|s| (s.at, s.media.key)).collect();
    assert_eq!(at, [(head.len() + 1, 1), (head.len() + 5, 2)]);
}

#[test]
fn marker_count_mismatch() {
    let (lm, tok) = (model(true), ByteTokenizer::default());
    let mut media = Vec::new();
    let text = format!("a{0}b{0}", m());
    let e = media_prompt(&lm, &tok, &text, &[vec![1u8; 2]], &mut media).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}");
    let e = media_prompt(&model(false), &tok, &text, &[vec![1u8; 2]], &mut media).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Unsupported, "{e}");
}

/// V12-15b: a placeholder id the user typed (here PAD = byte 3 of the byte tokenizer) is refused
/// at prompt build (InvalidInput = 400, naming the placeholder and where it sits), not at the
/// forward's `inject`. Accept: `cargo test -p konyok-server --test media_prompt -- typed_placeholder`.
#[test]
fn typed_placeholder_is_refused_at_prompt_build() {
    let (lm, tok) = (model(true), ByteTokenizer::default());
    let typed = char::from(PAD as u8);
    for (text, images, at) in [
        (format!("a{typed}b{}c", m()), vec![vec![7u8; 4]], 1),
        (
            format!("ab{}c{typed}", m()),
            vec![vec![7u8; 4]],
            2 + 1 + 4 + 1 + 1,
        ),
        (
            format!("x{0}{typed}{0}y", m()),
            vec![vec![1u8; 2], vec![2u8; 3]],
            1 + 4,
        ),
    ] {
        let mut media = Vec::new();
        let e = media_prompt(&lm, &tok, &text, &images, &mut media).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidInput, "{text:?}: {e}");
        let msg = e.to_string();
        assert!(msg.contains("image placeholder"), "{text:?}: {msg}");
        assert!(msg.contains(&format!("(token {PAD})")), "{text:?}: {msg}");
        assert!(
            msg.contains(&format!("at prompt position {at}")),
            "{text:?}: {msg}"
        );
    }
    let mut media = Vec::new();
    let p = media_prompt(
        &lm,
        &tok,
        &format!("ab{}c", m()),
        &[vec![7u8; 4]],
        &mut media,
    );
    assert_eq!(p.unwrap().iter().filter(|&&t| t == PAD).count(), 4);
}

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An engine over two media models: `plain` (no vision encoder) and `vis`.
fn server() -> (Arc<Engine>, Arc<ModelRegistry>, Dir) {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let d = Dir(std::env::temp_dir().join(format!(
        "konyok-server-media-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    )));
    std::fs::create_dir_all(&d.0).unwrap();
    let mut toml = String::from("[budgets_mib]\nhost = 1024\n[reserve_mib]\nhost = 0\n");
    for (id, vision) in [("plain", 0u64), ("vis", 1)] {
        let mut w = GgufWriter::new();
        w.kv("general.architecture", GgufValue::Str("srvmedia".into()))
            .kv("srvmedia.vision", GgufValue::U64(vision));
        w.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
        let path = d.0.join(format!("{id}.gguf"));
        w.write(&path).unwrap();
        toml.push_str(&format!(
            "[[model]]\nid = \"{id}\"\npath = \"{}\"\ndevice = \"flex\"\n",
            path.display()
        ));
    }
    let reg = Arc::new(
        ModelRegistry::new(
            RegistryConfig::from_toml(&toml).unwrap(),
            MemoryManager::new(),
        )
        .unwrap(),
    );
    let e = Engine::new(reg.clone(), ServerOptions::default()).unwrap();
    (e, reg, d)
}

/// Run one job with one image span on model `id`; the events it got.
fn job(e: &Arc<Engine>, reg: &ModelRegistry, id: &str) -> Vec<Event> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut prompt = vec![b'x' as TokenId, LEAD];
    prompt.extend([PAD; 4]);
    prompt.extend([TAIL, b'y' as TokenId]);
    e.submit(Job {
        id: e.next_id(),
        lease: reg.acquire_blocking(id).unwrap(),
        prompt,
        media: vec![MediaSpan {
            at: 2,
            media: Arc::new(Enc.prepare(&[9u8; 4]).unwrap()),
        }],
        max_tokens: 1,
        selector: Box::new(Argmax),
        adapter: None,
        use_prompt_cache: false,
        speculative: Some(false),
        fast: false,
        events: tx,
    })
    .unwrap();
    let mut out = Vec::new();
    while let Some(ev) = rx.blocking_recv() {
        let end = !matches!(ev, Event::Token(_));
        out.push(ev);
        if end {
            break;
        }
    }
    out
}

#[test]
fn engine() {
    let (e, reg, _d) = server();
    let ev = job(&e, &reg, "plain");
    match ev.last() {
        Some(Event::Failed(err)) => assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}"),
        other => panic!("plain: {other:?}"),
    }
    let ev = job(&e, &reg, "vis");
    assert!(
        matches!(ev.last(), Some(Event::Finished { .. })),
        "vis: {ev:?}"
    );
    let spans = SPANS.lock().unwrap().clone();
    assert!(!spans.is_empty(), "the vision model never ran");
    assert!(spans.iter().all(|s| s == &[(2, 4)]), "{spans:?}");
}
