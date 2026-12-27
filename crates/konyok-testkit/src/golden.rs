// SPDX-License-Identifier: Apache-2.0

//! Golden files: `<name>.json` (header) + `<name>.f32` (little-endian payload).
//!
//! The header records provenance so a golden can never be silently regenerated from the code under
//! test: reference engine + commit/build tag, model sha256, prompt/token ids, shapes, numerics notes.
//! Goldens live under `golden/` (small, committed: token ids, top-k, summaries) or under
//! `$KONYOK_GOLDEN_DIR` (large logit dumps, never committed).
//!
//! # The dump directory contract (L2/L3)
//!
//! A *dump* is one directory written by one reference run — `tools/llamacpp-ref/konyok-dump` for
//! llama.cpp-hh, `konyok dump` for the engine (both write the same files, so one comparison
//! code path serves both sides):
//!
//! | file | content |
//! |---|---|
//! | `index.json` | [`DumpIndex`]: reference, model sha256, [`BuildProvenance`], vocab size, cases and their files |
//! | `<id>.logits.{json,f32}` | logits of the first N prompt positions, shape `[N, n_vocab]` |
//! | `<id>.logits_tail.{json,f32}` | logits of the last N prompt positions (long prompts), `first_position` set |
//! | `<id>.greedy.json` | [`GreedyRecord`]: prompt ids, greedy tokens, top-k per step |
//! | `<id>.tap.<name>.{json,f32}` | optional activations under llama.cpp callback names (`l_out-12`), `[N, ne0]` |
//! | `tokenize.json` | optional [`TokenizeGolden`] |
//! | `timing.json` | [`Timing`]: prefill ms, decode t/s (the only file allowed to differ between identical runs) |
//!
//! Prompts come from a [`PromptCase`] JSONL file (`tools/llamacpp-ref/prompts/*.jsonl`).

use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// How a reference was built and run. Written by the reference driver, copied into every header;
/// a golden without a complete provenance is rejected by [`header_problems`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildProvenance {
    /// `llama.cpp-hh`, `konyok`, ...
    #[serde(default)]
    pub engine: String,
    /// Git tag of the reference (`hh-r1-sg1`).
    #[serde(default)]
    pub tag: String,
    /// Full commit id.
    #[serde(default)]
    pub revision: String,
    /// Build variant (`cpu-avx2`, `cpu-generic`, `cuda-sm86`).
    #[serde(default)]
    pub variant: String,
    /// `cpu` | `cuda` | ...
    #[serde(default)]
    pub backend: String,
    /// The `konyok_ops::NumericsProfile` this golden needs (`GgmlCpu`, `GgmlCuda`, `TorchF32`).
    #[serde(default)]
    pub numerics_profile: String,
    /// Target CPU baseline + extensions.
    #[serde(default)]
    pub march: String,
    /// Exact flags `ggml-cpu.c` was compiled with.
    #[serde(default)]
    pub ggml_cpu_cflags: String,
    /// `GGML_LLAMAFILE` (`false`, or `"default"` where the production default was kept).
    #[serde(default)]
    pub llamafile: serde_json::Value,
    #[serde(default)]
    pub flash_attn: Option<bool>,
    #[serde(default)]
    pub type_k: String,
    #[serde(default)]
    pub type_v: String,
    #[serde(default)]
    pub threads: Option<u32>,
    #[serde(default)]
    pub n_batch: Option<u32>,
    #[serde(default)]
    pub n_ubatch: Option<u32>,
    #[serde(default)]
    pub n_ctx: Option<u32>,
    #[serde(default)]
    pub n_gpu_layers: Option<i32>,
    /// Everything else the driver recorded (compiler, cmake flags, host CPU, tool hash, ...).
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl BuildProvenance {
    /// Names of the required fields that are missing or empty (task golden-bonsai: tag, model sha,
    /// march, llamafile, fa, ctk/ctv, threads, ubatch, numerics profile must be in every header).
    pub fn missing(&self) -> Vec<&'static str> {
        let mut m = Vec::new();
        let empty = |s: &str| s.trim().is_empty();
        for (name, v) in [
            ("engine", &self.engine),
            ("tag", &self.tag),
            ("revision", &self.revision),
            ("variant", &self.variant),
            ("backend", &self.backend),
            ("numerics_profile", &self.numerics_profile),
            ("march", &self.march),
            ("type_k", &self.type_k),
            ("type_v", &self.type_v),
        ] {
            if empty(v) {
                m.push(name);
            }
        }
        if self.llamafile.is_null() {
            m.push("llamafile");
        }
        if self.flash_attn.is_none() {
            m.push("flash_attn");
        }
        if self.threads.is_none() {
            m.push("threads");
        }
        if self.n_ubatch.is_none() {
            m.push("n_ubatch");
        }
        if self.n_batch.is_none() {
            m.push("n_batch");
        }
        m
    }
}

/// Provenance and layout of one golden tensor set.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GoldenHeader {
    /// `llama.cpp-hh@<tag>`, `laya[serve]==0.3.10`, ...
    pub reference: String,
    /// sha256 of the model weights the golden was produced with.
    pub model_sha256: String,
    /// Free-form case id (prompt id, corpus row id).
    pub case: String,
    /// Input token ids, when relevant.
    #[serde(default)]
    pub tokens: Vec<u32>,
    /// Row-major shape of the payload.
    pub shape: Vec<usize>,
    /// Anything a reader must know (e.g. "ggml CPU, Q8_0 activations, F16 KV, 6 threads").
    #[serde(default)]
    pub notes: String,
    /// Build and run provenance (reference dumps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<BuildProvenance>,
    /// Prompt position of the payload's first row (`logits_tail`; `None` = 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_position: Option<usize>,
}

/// Problems that make a header unusable as a golden (empty = complete).
pub fn header_problems(h: &GoldenHeader) -> Vec<String> {
    let mut p = Vec::new();
    if h.reference.trim().is_empty() {
        p.push("reference is empty".to_string());
    }
    if h.model_sha256.len() != 64 || !h.model_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        p.push(format!(
            "model_sha256 is not a sha256: {:?}",
            h.model_sha256
        ));
    }
    if h.shape.is_empty() {
        p.push("shape is empty".to_string());
    }
    match &h.build {
        None => p.push("no build provenance".to_string()),
        Some(b) => {
            let m = b.missing();
            if !m.is_empty() {
                p.push(format!("build provenance lacks {}", m.join(", ")));
            }
        }
    }
    if h.notes.trim().is_empty() {
        p.push("notes (NumericsProfile) are empty".to_string());
    }
    p
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = std::fs::read(path).map_err(|e| Error::io(path.display().to_string(), e))?;
    serde_json::from_slice(&bytes).map_err(|e| Error::Format(format!("{}: {e}", path.display())))
}

/// Read `<stem>.json` + `<stem>.f32`.
pub fn read(stem: &Path) -> Result<(GoldenHeader, Vec<f32>)> {
    let hp = with_suffix(stem, "json");
    let dp = with_suffix(stem, "f32");
    let h: GoldenHeader = read_json(&hp)?;
    let bytes = std::fs::read(&dp).map_err(|e| Error::io(dp.display().to_string(), e))?;
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::Format(format!(
            "{}: length not a multiple of 4",
            dp.display()
        )));
    }
    let n = h
        .shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| Error::Format(format!("{}: shape overflows", hp.display())))?;
    if n != bytes.len() / 4 {
        return Err(Error::Format(format!(
            "{}: shape {:?} holds {n} values, payload {}",
            stem.display(),
            h.shape,
            bytes.len() / 4
        )));
    }
    let data: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok((h, data))
}

/// Write `<stem>.json` + `<stem>.f32`.
pub fn write(stem: &Path, header: &GoldenHeader, data: &[f32]) -> Result<()> {
    let n: usize = header.shape.iter().product();
    if n != data.len() {
        return Err(Error::InvalidInput("golden: shape/payload mismatch".into()));
    }
    let hp = with_suffix(stem, "json");
    let dp = with_suffix(stem, "f32");
    let json = serde_json::to_vec_pretty(header).map_err(|e| Error::Internal(e.to_string()))?;
    std::fs::write(&hp, json).map_err(|e| Error::io(hp.display().to_string(), e))?;
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&dp, bytes).map_err(|e| Error::io(dp.display().to_string(), e))?;
    Ok(())
}

/// `<stem>.<ext>` without replacing a dot that is part of the stem (`en.logits` → `en.logits.json`).
fn with_suffix(stem: &Path, ext: &str) -> PathBuf {
    let mut s = stem.as_os_str().to_owned();
    s.push(".");
    s.push(ext);
    PathBuf::from(s)
}

/// `$KONYOK_GOLDEN_DIR` (large goldens, never committed).
pub fn golden_dir() -> Option<PathBuf> {
    crate::knobs::test::get()
        .golden_dir
        .clone()
        .filter(|v| !v.as_os_str().is_empty())
}

/// One prompt of a fixed prompt set (`tools/llamacpp-ref/prompts/*.jsonl`, one JSON object per line).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptCase {
    pub id: String,
    /// `en`, `ru`, `code`, `json`, ...
    #[serde(default)]
    pub lang: String,
    /// Tokenize with special-token parsing (chat-formatted prompts with `<|im_start|>`).
    #[serde(default)]
    pub parse_special: bool,
    /// Where the text came from, when it is not original.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub text: String,
}

/// Read a prompt set; ids must be unique and non-empty, texts non-empty.
pub fn read_prompts(path: &Path) -> Result<Vec<PromptCase>> {
    let text =
        std::fs::read_to_string(path).map_err(|e| Error::io(path.display().to_string(), e))?;
    let mut out: Vec<PromptCase> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let p: PromptCase = serde_json::from_str(line)
            .map_err(|e| Error::Format(format!("{}:{}: {e}", path.display(), i + 1)))?;
        if p.id.is_empty() || p.text.is_empty() {
            return Err(Error::Format(format!(
                "{}:{}: empty id or text",
                path.display(),
                i + 1
            )));
        }
        if out.iter().any(|q| q.id == p.id) {
            return Err(Error::Format(format!(
                "{}: duplicate id {}",
                path.display(),
                p.id
            )));
        }
        out.push(p);
    }
    Ok(out)
}

/// Greedy continuation of one prompt (`<id>.greedy.json`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GreedyRecord {
    pub reference: String,
    pub model_sha256: String,
    pub case: String,
    pub prompt_tokens: Vec<u32>,
    /// Greedy tokens: step 0 = argmax of the last prompt position; lowest id on ties.
    pub tokens: Vec<u32>,
    /// Whether generation stopped at an end-of-generation token (references: false, fixed length).
    #[serde(default)]
    pub stop_at_eog: bool,
    /// Top-k `(id, logit)` at every step, best first (documents near-ties in greedy runs).
    #[serde(default)]
    pub top: Vec<Vec<(u32, f32)>>,
    #[serde(default)]
    pub notes: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<BuildProvenance>,
}

/// One case of a dump's `index.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DumpCase {
    pub id: String,
    pub n_prompt: usize,
    /// File stems relative to the dump directory.
    pub files: Vec<String>,
    #[serde(default)]
    pub taps_skipped: Vec<String>,
}

/// A dump's `index.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DumpIndex {
    pub reference: String,
    pub model_sha256: String,
    pub build: BuildProvenance,
    pub n_vocab: usize,
    pub cases: Vec<DumpCase>,
}

/// Timings of one case (`timing.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseTiming {
    pub id: String,
    pub prompt_tokens: usize,
    pub prefill_ms: f64,
    pub decode_steps: usize,
    pub decode_ms: f64,
    pub decode_tps: f64,
}

/// A dump's `timing.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    pub reference: String,
    #[serde(default)]
    pub build: Option<BuildProvenance>,
    pub cases: Vec<CaseTiming>,
}

impl Timing {
    /// Aggregate decode tokens/s over the given cases (all when `ids` is empty): total steps / total
    /// time. `None` when no time was recorded.
    pub fn decode_tps(&self, ids: &[&str]) -> Option<f64> {
        let (steps, ms) = self
            .cases
            .iter()
            .filter(|c| ids.is_empty() || ids.contains(&c.id.as_str()))
            .fold((0usize, 0f64), |(s, m), c| {
                (s + c.decode_steps, m + c.decode_ms)
            });
        (ms > 0.0).then(|| steps as f64 / (ms / 1000.0))
    }

    /// Aggregate prefill tokens/s over the given cases (all when `ids` is empty): total prompt
    /// tokens / total prefill time. `None` when no time was recorded.
    pub fn prefill_tps(&self, ids: &[&str]) -> Option<f64> {
        let (toks, ms) = self
            .cases
            .iter()
            .filter(|c| ids.is_empty() || ids.contains(&c.id.as_str()))
            .fold((0usize, 0f64), |(s, m), c| {
                (s + c.prompt_tokens, m + c.prefill_ms)
            });
        (ms > 0.0).then(|| toks as f64 / (ms / 1000.0))
    }
}

/// One tokenization case of `tokenize.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenizeCase {
    pub id: String,
    pub text: String,
    /// `parse_special = false`.
    pub ids: Vec<u32>,
    /// `parse_special = true`.
    pub ids_special: Vec<u32>,
}

/// `tokenize.json` (no BOS: `add_special = false`; bonsai has `add_bos = false` anyway).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenizeGolden {
    pub reference: String,
    pub model_sha256: String,
    pub add_special: bool,
    pub build: BuildProvenance,
    pub cases: Vec<TokenizeCase>,
}

/// `prompt_cache.json` of an engine dump (L3: "KV cache reuse works and is measured"). The engine
/// runs one prompt cold, then again with a shared prefix in its prompt cache, and records both.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptCacheProbe {
    pub case: String,
    pub prompt_tokens: usize,
    /// Tokens served from the cache on the warm run (0 = no hit).
    pub reused_tokens: usize,
    pub cold_ttft_ms: f64,
    pub warm_ttft_ms: f64,
    /// max |Δlogit| of the warm run's last-position logits against the cold run's.
    pub max_abs_logit_warm_vs_cold: f32,
    /// The warm run's greedy continuation equals the cold run's.
    pub greedy_identical: bool,
}

/// A dump directory (see the module docs).
#[derive(Debug, Clone)]
pub struct Dump {
    pub dir: PathBuf,
    pub index: DumpIndex,
}

impl Dump {
    /// Open `<dir>/index.json`.
    pub fn open(dir: &Path) -> Result<Self> {
        let index: DumpIndex = read_json(&dir.join("index.json"))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            index,
        })
    }

    pub fn case(&self, id: &str) -> Option<&DumpCase> {
        self.index.cases.iter().find(|c| c.id == id)
    }

    fn stem(&self, id: &str, kind: &str) -> Result<PathBuf> {
        let stem = format!("{id}.{kind}");
        let c = self
            .case(id)
            .ok_or_else(|| Error::NotFound(format!("{}: no case {id}", self.dir.display())))?;
        if !c.files.contains(&stem) {
            return Err(Error::NotFound(format!(
                "{}: case {id} has no {kind}",
                self.dir.display()
            )));
        }
        Ok(self.dir.join(stem))
    }

    /// `<id>.logits`: header + `[rows, n_vocab]` payload.
    pub fn logits(&self, id: &str) -> Result<(GoldenHeader, Vec<f32>)> {
        self.read_matrix(id, "logits")
    }

    /// `<id>.logits_tail`.
    pub fn logits_tail(&self, id: &str) -> Result<(GoldenHeader, Vec<f32>)> {
        self.read_matrix(id, "logits_tail")
    }

    /// `<id>.tap.<name>` (`name` = llama.cpp callback name, e.g. `l_out-12`).
    pub fn tap(&self, id: &str, name: &str) -> Result<(GoldenHeader, Vec<f32>)> {
        let (h, d) = read(&self.stem(id, &format!("tap.{name}"))?)?;
        if h.shape.len() != 2 {
            return Err(Error::Format(format!(
                "tap {id}/{name}: shape {:?}",
                h.shape
            )));
        }
        Ok((h, d))
    }

    fn read_matrix(&self, id: &str, kind: &str) -> Result<(GoldenHeader, Vec<f32>)> {
        let (h, d) = read(&self.stem(id, kind)?)?;
        if h.shape.len() != 2 || h.shape[1] != self.index.n_vocab {
            return Err(Error::Format(format!(
                "{id}.{kind}: shape {:?}, want [rows, {}]",
                h.shape, self.index.n_vocab
            )));
        }
        Ok((h, d))
    }

    /// `<id>.greedy.json`.
    pub fn greedy(&self, id: &str) -> Result<GreedyRecord> {
        read_json(&with_suffix(&self.stem(id, "greedy")?, "json"))
    }

    /// `timing.json`.
    pub fn timing(&self) -> Result<Timing> {
        read_json(&self.dir.join("timing.json"))
    }

    /// `prompt_cache.json` (engine dumps only).
    pub fn prompt_cache(&self) -> Result<PromptCacheProbe> {
        read_json(&self.dir.join("prompt_cache.json"))
    }

    /// `tokenize.json`.
    pub fn tokenize(&self) -> Result<TokenizeGolden> {
        read_json(&self.dir.join("tokenize.json"))
    }

    /// Every provenance problem of every golden header in the dump (empty = complete). Reads only
    /// the JSON headers, never the payloads.
    pub fn header_problems(&self) -> Result<Vec<String>> {
        let mut out: Vec<String> = Vec::new();
        let m = self.index.build.missing();
        if !m.is_empty() {
            out.push(format!("index.json: build lacks {}", m.join(", ")));
        }
        if self.index.cases.is_empty() {
            out.push("index.json: no cases".to_string());
        }
        for c in &self.index.cases {
            for f in &c.files {
                let path = with_suffix(&self.dir.join(f), "json");
                if f.ends_with(".greedy") {
                    let g: GreedyRecord = read_json(&path)?;
                    if g.build.as_ref().is_none_or(|b| !b.missing().is_empty()) {
                        out.push(format!("{f}: incomplete build provenance"));
                    }
                    if g.model_sha256 != self.index.model_sha256 {
                        out.push(format!("{f}: model_sha256 differs from index.json"));
                    }
                    continue;
                }
                let h: GoldenHeader = read_json(&path)?;
                out.extend(header_problems(&h).into_iter().map(|p| format!("{f}: {p}")));
                if h.model_sha256 != self.index.model_sha256 {
                    out.push(format!("{f}: model_sha256 differs from index.json"));
                }
            }
        }
        Ok(out)
    }
}

/// sha256 of every file in a dump except `timing.json` (sorted by name): two runs of the same
/// reference must produce the same list (bit-identical goldens).
pub fn digest_dir(dir: &Path) -> Result<Vec<(String, String)>> {
    use sha2::{Digest, Sha256};
    let mut out = Vec::new();
    let rd = std::fs::read_dir(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
    for e in rd {
        let e = e.map_err(|e| Error::io(dir.display().to_string(), e))?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name == "timing.json" || !e.path().is_file() {
            continue;
        }
        let bytes = std::fs::read(e.path()).map_err(|err| Error::io(name.clone(), err))?;
        out.push((name, format!("{:x}", Sha256::digest(&bytes))));
    }
    out.sort();
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("konyok-golden-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    pub(crate) fn full_build() -> BuildProvenance {
        BuildProvenance {
            engine: "llama.cpp-hh".into(),
            tag: "hh-r1-sg1".into(),
            revision: "1f6ad5da".into(),
            variant: "cpu-avx2".into(),
            backend: "cpu".into(),
            numerics_profile: "GgmlCpu".into(),
            march: "x86-64+avx2".into(),
            llamafile: serde_json::Value::Bool(false),
            flash_attn: Some(true),
            type_k: "f16".into(),
            type_v: "f16".into(),
            threads: Some(10),
            n_batch: Some(2048),
            n_ubatch: Some(512),
            ..Default::default()
        }
    }

    #[test]
    fn roundtrip() {
        let dir = tmpdir("rt");
        let h = GoldenHeader {
            reference: "test".into(),
            model_sha256: "0".into(),
            case: "c".into(),
            tokens: vec![1, 2],
            shape: vec![2, 2],
            ..Default::default()
        };
        write(&dir.join("x"), &h, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let (h2, d) = read(&dir.join("x")).unwrap();
        assert_eq!(h2, h);
        assert_eq!(d, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(write(&dir.join("y"), &h, &[1.0]).is_err());
        write(&dir.join("en.logits"), &h, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(dir.join("en.logits.json").is_file());
        assert!(dir.join("en.logits.f32").is_file());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn bad_payloads_are_errors() {
        let dir = tmpdir("bad");
        let h = GoldenHeader {
            shape: vec![usize::MAX, 3],
            ..Default::default()
        };
        std::fs::write(dir.join("x.json"), serde_json::to_vec(&h).unwrap()).unwrap();
        std::fs::write(dir.join("x.f32"), [0u8; 12]).unwrap();
        assert!(read(&dir.join("x")).is_err(), "overflowing shape");
        std::fs::write(dir.join("x.f32"), [0u8; 13]).unwrap();
        assert!(read(&dir.join("x")).is_err(), "ragged payload");
        std::fs::write(dir.join("x.json"), b"{not json").unwrap();
        assert!(read(&dir.join("x")).is_err(), "bad header");
        assert!(read(&dir.join("missing")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn header_completeness() {
        let mut h = GoldenHeader {
            reference: "llama.cpp-hh@hh-r1-sg1".into(),
            model_sha256: "3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1".into(),
            case: "en/logits".into(),
            shape: vec![1, 2],
            notes: "GgmlCpu".into(),
            build: Some(full_build()),
            ..Default::default()
        };
        assert!(header_problems(&h).is_empty(), "{:?}", header_problems(&h));
        h.build.as_mut().unwrap().threads = None;
        h.build.as_mut().unwrap().tag.clear();
        let p = header_problems(&h).join("; ");
        assert!(p.contains("threads") && p.contains("tag"), "{p}");
        h.build = None;
        h.model_sha256 = "abc".into();
        let p = header_problems(&h).join("; ");
        assert!(
            p.contains("no build provenance") && p.contains("sha256"),
            "{p}"
        );
    }

    #[test]
    fn provenance_reads_what_hh_dump_writes() {
        let j = serde_json::json!({
            "engine": "llama.cpp-hh", "tag": "hh-r1-sg1", "revision": "1f6ad5da664a", "variant": "cpu-avx2",
            "backend": "cpu", "numerics_profile": "GgmlCpu", "march": "x86-64 + avx2",
            "ggml_cpu_cflags": "-mavx2", "llamafile": false, "cpu_repack": "inactive",
            "compiler": "gcc 13.3.0", "cmake_flags": ["-G", "Ninja"], "tool_sha16": "a518",
            "build_host_cpu": "i9", "flash_attn": true, "type_k": "f16", "type_v": "f16",
            "threads": 10, "n_batch": 2048, "n_ubatch": 512, "n_gpu_layers": 0, "n_ctx": 512
        });
        let b: BuildProvenance = serde_json::from_value(j).unwrap();
        assert!(b.missing().is_empty(), "{:?}", b.missing());
        assert_eq!(b.extra["compiler"], "gcc 13.3.0");
        assert_eq!(b.n_gpu_layers, Some(0));
    }

    #[test]
    fn prompts_validate() {
        let dir = tmpdir("prompts");
        let p = dir.join("p.jsonl");
        std::fs::write(
            &p,
            "{\"id\":\"a\",\"lang\":\"en\",\"text\":\"hi\"}\n\n{\"id\":\"b\",\"text\":\"x\",\"parse_special\":true}\n",
        )
        .unwrap();
        let v = read_prompts(&p).unwrap();
        assert_eq!(v.len(), 2);
        assert!(v[1].parse_special);
        std::fs::write(
            &p,
            "{\"id\":\"a\",\"text\":\"x\"}\n{\"id\":\"a\",\"text\":\"y\"}\n",
        )
        .unwrap();
        assert!(read_prompts(&p).is_err(), "duplicate id");
        std::fs::write(&p, "{\"id\":\"a\",\"text\":\"x\",\"typo\":1}\n").unwrap();
        assert!(read_prompts(&p).is_err(), "unknown field");
        std::fs::write(&p, "{\"id\":\"a\",\"text\":\"\"}\n").unwrap();
        assert!(read_prompts(&p).is_err(), "empty text");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The committed prompt sets parse and have the task's shape (9 prompts, EN/RU/code/JSON).
    #[test]
    fn committed_prompt_sets() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/llamacpp-ref/prompts");
        let ten = read_prompts(&root.join("bonsai-10.jsonl")).unwrap();
        assert_eq!(ten.len(), 9);
        for lang in ["en", "ru", "code"] {
            assert!(ten.iter().any(|p| p.lang == lang), "no {lang} prompt");
        }
        let long = read_prompts(&root.join("long-8k.jsonl")).unwrap();
        assert_eq!(long.len(), 1);
        assert!(long[0].text.len() > 8192 * 3, "{}", long[0].text.len());
    }

    /// The small committed goldens (`golden/bonsai/1f6ad5da/`: index, greedy, tokenize; the logits
    /// payloads live in `$KONYOK_GOLDEN_DIR`) parse, match the committed prompt set and are complete.
    #[test]
    fn committed_bonsai_goldens() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/bonsai/1f6ad5da");
        let ten = read_prompts(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/llamacpp-ref/prompts/bonsai-10.jsonl"),
        )
        .unwrap();
        for (dir, steps, backend) in [("cpu", 32, "cpu"), ("cuda", 128, "cuda")] {
            let d = Dump::open(&root.join(dir)).unwrap();
            assert_eq!(d.index.n_vocab, 248_320);
            assert_eq!(d.index.build.backend, backend);
            assert_eq!(d.index.build.tag, "hh-r1-sg1");
            assert!(d.index.build.missing().is_empty());
            assert_eq!(d.index.cases.len(), ten.len());
            for (c, p) in d.index.cases.iter().zip(&ten) {
                assert_eq!(c.id, p.id);
                assert!(c.n_prompt >= 64, "{} has {} tokens", c.id, c.n_prompt);
                let g = d.greedy(&c.id).unwrap();
                assert_eq!(g.prompt_tokens.len(), c.n_prompt);
                assert_eq!(g.tokens.len(), steps);
                assert_eq!(g.top.len(), steps);
                assert!(g.tokens.iter().zip(&g.top).all(|(t, top)| top[0].0 == *t));
            }
        }
        let (cpu, cuda) = (
            Dump::open(&root.join("cpu")).unwrap(),
            Dump::open(&root.join("cuda")).unwrap(),
        );
        for c in &cpu.index.cases {
            assert_eq!(
                cpu.greedy(&c.id).unwrap().prompt_tokens,
                cuda.greedy(&c.id).unwrap().prompt_tokens
            );
        }
        let tk = cpu.tokenize().unwrap();
        assert_eq!(tk.cases.len(), 29);
        assert!(tk.cases.iter().all(|c| !c.ids.is_empty()));
        let long = Dump::open(&root.join("cuda-long")).unwrap();
        assert!(long.index.cases[0].n_prompt >= 8192);
    }

    /// The bonsai goldens in `$KONYOK_GOLDEN_DIR` (when present): complete provenance, the committed
    /// prompt set, >= 64 prompt tokens per prompt, the long prompt >= 8192 tokens. Skipped (passes)
    /// without the directory — CI has no model files.
    #[test]
    fn bonsai_goldens_when_present() {
        let Some(root) = golden_dir() else { return };
        let base = root.join("bonsai/1f6ad5da");
        let prompts =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/llamacpp-ref/prompts");
        if let Ok(d) = Dump::open(&base.join("cpu")) {
            assert!(
                d.header_problems().unwrap().is_empty(),
                "{:?}",
                d.header_problems()
            );
            let ten = read_prompts(&prompts.join("bonsai-10.jsonl")).unwrap();
            let ids: Vec<&str> = d.index.cases.iter().map(|c| c.id.as_str()).collect();
            assert_eq!(ids, ten.iter().map(|p| p.id.as_str()).collect::<Vec<_>>());
            assert!(d.index.cases.iter().all(|c| c.n_prompt >= 64));
            assert_eq!(d.index.n_vocab, 248_320);
        }
        if let Ok(d) = Dump::open(&base.join("cpu-long")) {
            assert!(d.header_problems().unwrap().is_empty());
            assert!(
                d.index.cases[0].n_prompt >= 8192,
                "{}",
                d.index.cases[0].n_prompt
            );
        }
    }

    /// A one-case dump `p` with the given logits rows, greedy tokens and decode speed.
    pub(crate) fn write_dump(dir: &Path, rows: &[Vec<f32>], greedy: &[u32], tps: f64) {
        std::fs::create_dir_all(dir).unwrap();
        let n_vocab = rows[0].len();
        let build = full_build();
        let sha = "3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1".to_string();
        let h = GoldenHeader {
            reference: "llama.cpp-hh@hh-r1-sg1".into(),
            model_sha256: sha.clone(),
            case: "p/logits".into(),
            tokens: vec![1; rows.len()],
            shape: vec![rows.len(), n_vocab],
            notes: "GgmlCpu".into(),
            build: Some(build.clone()),
            first_position: None,
        };
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        write(&dir.join("p.logits"), &h, &flat).unwrap();
        let g = GreedyRecord {
            reference: h.reference.clone(),
            model_sha256: sha.clone(),
            case: "p/greedy".into(),
            prompt_tokens: h.tokens.clone(),
            tokens: greedy.to_vec(),
            top: greedy
                .iter()
                .map(|&t| vec![(t, 1.0), (t + 1, 0.5)])
                .collect(),
            notes: "GgmlCpu".into(),
            build: Some(build.clone()),
            ..Default::default()
        };
        std::fs::write(dir.join("p.greedy.json"), serde_json::to_vec(&g).unwrap()).unwrap();
        let idx = DumpIndex {
            reference: h.reference.clone(),
            model_sha256: sha,
            build: build.clone(),
            n_vocab,
            cases: vec![DumpCase {
                id: "p".into(),
                n_prompt: rows.len(),
                files: vec!["p.logits".into(), "p.greedy".into()],
                taps_skipped: vec![],
            }],
        };
        std::fs::write(dir.join("index.json"), serde_json::to_vec(&idx).unwrap()).unwrap();
        let steps = greedy.len().saturating_sub(1);
        let t = Timing {
            reference: h.reference,
            build: Some(build),
            cases: vec![CaseTiming {
                id: "p".into(),
                prompt_tokens: rows.len(),
                prefill_ms: 1.0,
                decode_steps: steps,
                decode_ms: steps as f64 * 1000.0 / tps,
                decode_tps: tps,
            }],
        };
        std::fs::write(dir.join("timing.json"), serde_json::to_vec(&t).unwrap()).unwrap();
    }

    #[test]
    fn dump_directory_contract() {
        let dir = tmpdir("dump");
        write_dump(
            &dir,
            &[vec![0.0, 1.0, 2.0], vec![3.0, 2.0, 1.0]],
            &[5, 6, 7],
            10.0,
        );
        let d = Dump::open(&dir).unwrap();
        let (h, l) = d.logits("p").unwrap();
        assert_eq!(h.shape, vec![2, 3]);
        assert_eq!(l.len(), 6);
        assert_eq!(d.greedy("p").unwrap().tokens, vec![5, 6, 7]);
        assert!(d.logits_tail("p").is_err(), "not in files");
        assert!(d.logits("nope").is_err());
        assert!(d.header_problems().unwrap().is_empty());
        let tps = d.timing().unwrap().decode_tps(&[]).unwrap();
        assert!((tps - 10.0).abs() < 1e-9);
        let pf = d.timing().unwrap().prefill_tps(&[]).unwrap();
        assert!((pf - 2000.0).abs() < 1e-9, "2 tokens in 1 ms");
        let a = digest_dir(&dir).unwrap();
        assert!(a.iter().all(|(n, _)| n != "timing.json"));
        assert_eq!(a, digest_dir(&dir).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
