// SPDX-License-Identifier: Apache-2.0

//! Tiny synthetic models (ARCHITECTURE.md §10.4): real file formats, random weights, model-shaped
//! metadata, a few hundred KB each — model plugins and storage code get fast, model-file-free tests.
//!
//! * [`qwen35`]: a GGUF shaped like bonsai (qwen35 arch: GDN + gated attention, every 4th layer
//!   attention), Q2_0 matmul weights, BF16 `ssm_alpha`/`ssm_beta`, F32 norms, Prism Hadamard
//!   metadata (explicit signs per input width, `gdn_v_grouped`), a byte-level BPE vocab with
//!   merges, special tokens and a Qwen-style chat template.
//! * [`laya`]: an HF snapshot directory shaped like Laya (ModernBERT encoder + decision head,
//!   safetensors F16 + `temperature` F32[3], `encoder/config.json`, `rl_agent_config.json`,
//!   `tokenizer/tokenizer.json` + `tokenizer_config.json`) with an optional `multilingual/`
//!   sub-checkpoint.
//!
//! * [`mdf`]: tiny F32 qwen3 / qwen35moe GGUFs generated from their MDFs (`konyok_mdf::tiny`).
//!
//! Everything is deterministic (seeded xorshift), so tests can pin values.

pub mod dory;
pub mod gemma4;
pub mod laya;
pub mod mdf;
pub mod qwen35;
pub mod toyllama;

use std::path::{Path, PathBuf};

/// Deterministic xorshift64* generator (no external dependency, stable across platforms).
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-scale, scale)`.
    pub fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }

    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(scale)).collect()
    }
}

/// Little-endian bytes of f32 values.
pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Little-endian bytes of f16 values.
pub fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
        .collect()
}

/// Little-endian bytes of bf16 values.
pub fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
        .collect()
}

/// This test process's own folder in the system temp dir. It holds a file lock on `<folder>.lock` for as
/// long as it runs; the system drops the lock also after a crash or a kill, so the next test process
/// that asks for a folder removes those of all ended processes.
pub fn temp_root() -> PathBuf {
    static ROOT: std::sync::OnceLock<(PathBuf, Option<std::fs::File>)> = std::sync::OnceLock::new();
    ROOT.get_or_init(|| own_folder(&std::env::temp_dir(), std::process::id()))
        .0
        .clone()
}

/// Works under `konyok-tests.turn`, one process at a time, so a new lock file is locked before others
/// look at it.
fn own_folder(base: &Path, id: u32) -> (PathBuf, Option<std::fs::File>) {
    let open = |path: &Path| {
        let mut options = std::fs::OpenOptions::new();
        options.create(true).truncate(false).write(true).open(path)
    };
    let turn = open(&base.join("konyok-tests.turn"));
    let locked = turn.as_ref().is_ok_and(|file| file.lock().is_ok());
    if locked {
        for entry in std::fs::read_dir(base).into_iter().flatten().flatten() {
            let lock = entry.path();
            let name = entry.file_name();
            let ours = name.to_str().and_then(|name| {
                let id = name.strip_prefix("konyok-tests-")?.strip_suffix(".lock")?;
                id.parse::<u32>().ok()
            });
            if ours.is_some() && open(&lock).is_ok_and(|file| file.try_lock().is_ok()) {
                let _ = std::fs::remove_dir_all(lock.with_extension(""));
                let _ = std::fs::remove_file(&lock);
            }
        }
    }
    let dir = base.join(format!("konyok-tests-{id}"));
    let _ = std::fs::create_dir_all(&dir);
    let held = open(&dir.with_extension("lock"))
        .ok()
        .filter(|file| file.lock().is_ok());
    (dir, held)
}

/// A fresh, empty scratch directory in [`temp_root`] (unique per process and `tag`).
pub fn scratch_dir(tag: &str) -> PathBuf {
    let d = temp_root().join(format!(
        "{tag}-{}",
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// GPT-2 `bytes_to_unicode` (the byte-level BPE alphabet), as a string per byte.
pub fn byte_level_alphabet() -> Vec<String> {
    let mut n = 0u32;
    (0..=255u8)
        .map(|b| {
            let printable = (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
            let cp = if printable {
                u32::from(b)
            } else {
                n += 1;
                255 + n
            };
            char::from_u32(cp).map(String::from).unwrap_or_default()
        })
        .collect()
}

/// Byte-level encode a string (each UTF-8 byte -> its alphabet char).
pub fn byte_level(s: &str) -> String {
    let a = byte_level_alphabet();
    s.bytes().map(|b| a[usize::from(b)].as_str()).collect()
}

/// Remove a scratch directory (best effort).
pub fn cleanup(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folders_of_ended_processes_go_and_running_ones_stay() {
        let base = scratch_dir("temp-root");
        let (ended, lock) = own_folder(&base, 1);
        let (running, _held) = own_folder(&base, 2);
        std::fs::write(ended.join("model.gguf"), b"x").unwrap();
        drop(lock);
        let (_own, _lock) = own_folder(&base, 3);
        assert!(!ended.exists() && !ended.with_extension("lock").exists());
        assert!(running.exists() && running.with_extension("lock").exists());
        cleanup(&base);
    }
}
