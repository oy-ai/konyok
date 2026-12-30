// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! A chat goes on after `konyok serve` ended: stopped by a signal or killed, and started again. Every
//! answer is compared token by token with that of a server without files. The server is this test
//! program run once more ([`serve_here`]): the command's own code with one more model, whose every
//! token depends on every row of its state, so a wrong or a missing row of a saved one shows in the
//! text.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::cmd;
use konyok_core::{Bytes, DType, Error, MemoryUsage, Plugin, Result, register};
use konyok_decode::testing::ByteTokenizer;
use konyok_graph::{
    ArchRegistry, CacheLayout, CausalLm, DeviceDecode, DeviceSampling, DraftSrc, EstimateRequest,
    ForwardBatch, ForwardCtx, ForwardOutput, LayerCacheKind, LayerSchedule, LoadRequest, Model,
    ModelArch, ModelInfo, SectionLayout, SequenceCache, Snap, Verified,
};
use konyok_loader::ArchSpec;
use konyok_loader::gguf::{GgufValue, GgufWriter};
use konyok_tokenizer::{TokenId, Tokenizer};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, OnceLock};

const SPEC: &str = r#"
id = "rolling"
description = "konyok-server restart test"
family = "causal_lm"
[match]
gguf_architecture = ["rolling"]
[layers]
count = 1
kinds = { uniform = { kind = "x" } }
[tensors]
x = "x"
[blocks.x]
"#;
const CONTEXT: usize = 1 << 16;
const CHUNK: usize = 64;
/// Names the config file of the server that [`serve_here`] runs.
const CONFIG: &str = "RESTART_TEST_CONFIG";
/// What `konyok serve` logs once it listens.
const READY: &str = "konyok serving addr=";

/// Position `at` holds a hash of the tokens up to it.
#[derive(Debug, Default)]
struct Rolling {
    rows: Vec<u64>,
}

impl Rolling {
    fn push(&mut self, token: TokenId) {
        let before = self.rows.last().copied().unwrap_or(7);
        let mixed = (before ^ u64::from(token)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.rows.push(mixed ^ (mixed >> 29));
    }
    /// Another one when any row is.
    fn digest(&self) -> u64 {
        self.rows.iter().fold(11, |sum: u64, row| {
            (sum.rotate_left(5) ^ row).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        })
    }
    /// A letter that depends on every row.
    fn next(&self) -> TokenId {
        TokenId::from(b'a') + (self.digest() >> 33) as TokenId % 26
    }
}

impl DeviceDecode for Rolling {
    fn pos(&self) -> usize {
        self.rows.len()
    }
    fn n_ctx(&self) -> usize {
        CONTEXT
    }
    fn n_vocab(&self) -> usize {
        ByteTokenizer::default().vocab_size()
    }
    fn chunk(&self) -> usize {
        CHUNK
    }
    fn truncate(&mut self, pos: usize) {
        self.rows.truncate(pos);
    }
    fn prefill(
        &mut self,
        tokens: &[TokenId],
        _rows: Option<&konyok_media::Rows>,
        last: bool,
        _sampling: Option<DeviceSampling>,
        _uniforms: &[f32],
    ) -> Result<Vec<f32>> {
        tokens.iter().for_each(|&token| self.push(token));
        let mut logits = vec![0.0; if last { self.n_vocab() } else { 0 }];
        if last {
            logits[self.next() as usize] = 10.0;
        }
        Ok(logits)
    }
    fn chosen(&self) -> TokenId {
        self.next()
    }
    fn stretch(&mut self, last: TokenId, count: usize, _: &[f32]) -> Result<Vec<TokenId>> {
        let mut token = last;
        Ok((0..count)
            .map(|_| {
                self.push(token);
                token = self.next();
                token
            })
            .collect())
    }
    fn verify(&mut self, tokens: &[TokenId], _: bool, _: &[f32]) -> Result<Verified> {
        let chosen = tokens
            .iter()
            .map(|&token| {
                self.push(token);
                self.next()
            })
            .collect();
        Ok(Verified {
            chosen,
            ..Verified::default()
        })
    }
    fn verify_cap(&self, rows: usize) -> usize {
        rows.max(1)
    }
    fn draft(&mut self, _: DraftSrc, _: TokenId, _: usize) -> Result<(Vec<TokenId>, Vec<f32>)> {
        Ok((Vec::new(), Vec::new()))
    }
    fn align(&self) -> usize {
        1
    }
    fn window(&self) -> usize {
        0
    }
    fn fixed_kernels(&self) -> Option<String> {
        Some("rolling".into())
    }
    fn snapshot_layout(&self) -> Vec<SectionLayout> {
        vec![SectionLayout {
            row: 8,
            ..SectionLayout::default()
        }]
    }
    fn snapshot_point(&self) -> Option<usize> {
        Some(self.rows.len())
    }
    fn export(&mut self, lo: usize, hi: usize) -> Result<Snap> {
        let rows = self.rows[lo..hi].iter();
        Ok(Snap {
            lo,
            hi,
            meta: Vec::new(),
            sections: vec![rows.flat_map(|row| row.to_le_bytes()).collect()],
        })
    }
    fn import(&mut self, snap: &Snap, at: usize) -> Result<()> {
        let rows = snap.sections[0].as_chunks::<8>().0;
        if snap.lo != 0 || rows.len() != at {
            return Err(Error::InvalidInput("a foreign snapshot".into()));
        }
        self.rows = rows.iter().map(|row| u64::from_le_bytes(*row)).collect();
        Ok(())
    }
}

#[derive(Debug)]
struct RollingArch;

impl Plugin for RollingArch {
    fn id(&self) -> &'static str {
        "rolling"
    }
}

impl ModelArch for RollingArch {
    fn spec(&self) -> Result<&ArchSpec> {
        static PARSED: OnceLock<ArchSpec> = OnceLock::new();
        if let Some(spec) = PARSED.get() {
            return Ok(spec);
        }
        let spec = ArchSpec::from_toml(SPEC)?;
        Ok(PARSED.get_or_init(|| spec))
    }
    fn load(&self, request: LoadRequest<'_>) -> Result<Box<dyn Model>> {
        let tokenizer = ByteTokenizer::default();
        Ok(Box::new(RollingModel {
            info: serde_json::from_value(json!({
                "arch": "rolling",
                "family": "causal_lm",
                "n_layers": 1,
                "numerics": request.options.numerics,
            }))
            .unwrap(),
            tokenizer,
            device: Mutex::new(Box::new(Rolling::default())),
        }))
    }
    fn estimate_bytes(&self, _: &EstimateRequest<'_>) -> Result<Bytes> {
        Ok(Bytes(1 << 20))
    }
}

register!(ArchRegistry, RollingArch);

struct RollingModel {
    info: ModelInfo,
    tokenizer: ByteTokenizer,
    device: Mutex<Box<dyn DeviceDecode>>,
}

impl std::fmt::Debug for RollingModel {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str("RollingModel")
    }
}

impl Model for RollingModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn memory(&self) -> MemoryUsage {
        MemoryUsage::default()
    }
    fn as_causal_lm(&self) -> Option<&dyn CausalLm> {
        Some(self)
    }
}

impl CausalLm for RollingModel {
    fn device(&self) -> Option<&Mutex<Box<dyn DeviceDecode>>> {
        Some(&self.device)
    }
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        let kind = LayerCacheKind::Kv {
            n_head_kv: 1,
            head_dim: 1,
            dtype: DType::F32,
            rotation: None,
        };
        CacheLayout::for_schedule(&[kind], schedule)
    }
    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tokenizer
    }
    fn forward(
        &self,
        _: &ForwardBatch,
        _: &mut [&mut dyn SequenceCache],
        _: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        Err(Error::Internal("runs on its device".into()))
    }
}

/// Not a test of its own: `konyok serve --config` as the process of the others.
#[test]
#[ignore = "the server process of the other tests"]
fn serve_here() {
    let Ok(file) = std::env::var(CONFIG) else {
        return;
    };
    tracing_subscriber::fmt().with_ansi(false).init();
    let source = cmd::serve::Source::of(&[], None, Some(Path::new(&file))).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime
        .block_on(cmd::serve::serve(source, Some("127.0.0.1:0".into()), None))
        .unwrap();
}

/// Every row counts for the tokens after it.
#[test]
fn one_wrong_row_changes_the_model() {
    let mut model = Rolling::default();
    (0..500).for_each(|token| model.push(token));
    let whole = model.digest();
    for row in 0..500 {
        model.rows[row] ^= 1;
        assert_ne!(model.digest(), whole, "row {row}");
        model.rows[row] ^= 1;
    }
}

struct Server {
    process: Child,
    address: String,
    /// The rest of its log.
    rest: std::thread::JoinHandle<Vec<String>>,
}

impl Server {
    fn start(folder: &Path, options: &str) -> Server {
        let settings = format!(
            "[server]\nshutdown_grace_s = 20\nshutdown_save_seconds = 20\n[budgets_mib]\nhost = 1024\n[reserve_mib]\nhost = 0\n[[model]]\nid = \"rolling\"\n\
             path = \"{}\"\ndevice = \"flex\"\n[model.options]\nn_ctx = {CONTEXT}\n[model.options.extra]\n{options}",
            folder.join("rolling.gguf").display()
        );
        let file = folder.join(if options.is_empty() {
            "plain.toml"
        } else {
            "saving.toml"
        });
        std::fs::write(&file, settings).unwrap();
        let mut process = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "restart::serve_here", "--ignored", "--nocapture"])
            .env(CONFIG, file)
            .env("RUST_LOG", "info")
            .env("KONYOK_MEM_GUARD", "off")
            .env("KONYOK_TUNE_CACHE", "0")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut output = BufReader::new(process.stdout.take().unwrap()).lines();
        let address = output
            .by_ref()
            .map(|line| line.unwrap())
            .find_map(|line| Some(line.split_once(READY)?.1.split(' ').next()?.to_string()))
            .expect("the server listens");
        Server {
            process,
            address,
            rest: std::thread::spawn(move || output.map_while(std::result::Result::ok).collect()),
        }
    }

    fn send(&self, head: &str, body: &str) -> String {
        let mut stream = std::net::TcpStream::connect(&self.address).unwrap();
        write!(
            stream,
            "{head} HTTP/1.1\r\nhost: {}\r\nconnection: close\r\ncontent-type: application/json\r\n\
             content-length: {}\r\n\r\n{body}",
            self.address,
            body.len()
        )
        .unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        let (head, body) = answer.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200"), "{answer}");
        body.to_string()
    }

    /// The answer, a letter per token, and how many tokens of `prompt` were not read again.
    fn ask(&self, prompt: &str) -> (String, u64) {
        let body =
            json!({"model": "rolling", "prompt": prompt, "temperature": 0, "max_tokens": 40});
        let answer: Value =
            serde_json::from_str(&self.send("POST /v1/completions", &body.to_string())).unwrap();
        let text = answer["choices"][0]["text"].as_str().unwrap().to_string();
        assert_eq!(text.len(), 40, "{answer}");
        let cached = &answer["usage"]["prompt_tokens_details"]["cached_tokens"];
        (text, cached.as_u64().unwrap_or(0))
    }

    /// Returns once `count` turns are on disk.
    fn wrote(&self, count: usize) {
        let mut seen = 0;
        let mut before = None;
        while seen < count {
            let metrics = self.send("GET /metrics", "");
            let bytes = metrics
                .lines()
                .find(|line| line.starts_with("konyok_prompt_cache_disk_written_bytes_total{"))
                .map(str::to_string);
            if bytes != before && bytes.as_ref().is_some_and(|line| !line.ends_with(" 0")) {
                seen += 1;
            }
            before = bytes;
        }
    }

    /// The way a service manager stops it.
    fn stop(mut self) {
        let id = self.process.id().to_string();
        let sent = Command::new("kill").args(["-TERM", &id]).status().unwrap();
        assert!(sent.success());
        assert!(self.process.wait().unwrap().success());
        let log = self.rest.join().unwrap();
        assert!(
            log.iter().any(|line| line.contains("serve: stopped")),
            "{log:#?}"
        );
    }

    fn kill(mut self) {
        self.process.kill().unwrap();
        self.process.wait().unwrap();
    }
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path = konyok_testkit::tiny::temp_root()
            .join(format!("konyok-restart-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        let mut writer = GgufWriter::new();
        writer.kv("general.architecture", GgufValue::Str("rolling".into()));
        writer.tensor("x", &[4], konyok_core::GgmlType::F32, vec![0u8; 16]);
        writer.write(&path.join("rolling.gguf")).unwrap();
        Folder(path)
    }
    fn saving(&self) -> String {
        format!(
            "prompt_cache_disk = true\nprompt_cache_dir = \"{}\"\nprompt_cache_disk_free_mib = 0\n\
             prompt_cache_disk_min_tokens = 0\n",
            self.0.join("chats").display()
        )
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The next prompt of a chat: everything so far, the answer and a new message.
fn next(prompt: &str, answer: &str, turn: usize) -> String {
    format!("{prompt}{answer} message {turn} of the chat")
}

fn first() -> String {
    (0..300)
        .map(|line| format!("line {line} of the chat. "))
        .collect()
}

/// Four turns, each on another server process: stopped twice, killed once. The text is that of one
/// server that keeps no files.
#[test]
fn a_chat_goes_on_with_the_same_tokens_after_every_restart() {
    let folder = Folder::new("turns");
    let plain = Server::start(&folder.0, "");
    let (mut prompt, mut before) = (first(), 0);
    for turn in 0..4 {
        let server = Server::start(&folder.0, &folder.saving());
        let (answer, cached) = server.ask(&prompt);
        assert_eq!(answer, plain.ask(&prompt).0, "turn {turn}");
        assert!(cached >= before as u64, "turn {turn}: {cached} of {before}");
        before = prompt.len();
        prompt = next(&prompt, &answer, turn);
        if turn == 1 {
            server.wrote(1);
            server.kill();
        } else {
            server.stop();
        }
    }
    plain.stop();
}

/// Killed in the middle of whatever it does right after an answer: the next server answers the same,
/// with the turn before at the latest.
#[test]
fn a_kill_right_after_an_answer_costs_one_turn_at_most() {
    let folder = Folder::new("kill");
    let plain = Server::start(&folder.0, "");
    let server = Server::start(&folder.0, &folder.saving());
    let prompt = first();
    let (answer, _) = server.ask(&prompt);
    server.wrote(1);
    let second = next(&prompt, &answer, 0);
    let (answer, _) = server.ask(&second);
    server.kill();
    let third = next(&second, &answer, 1);
    let server = Server::start(&folder.0, &folder.saving());
    let (answer, cached) = server.ask(&third);
    assert_eq!(answer, plain.ask(&third).0);
    assert!(
        cached >= prompt.len() as u64,
        "{cached} of {}",
        prompt.len()
    );
    server.stop();
    plain.stop();
}
