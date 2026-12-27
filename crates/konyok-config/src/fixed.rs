// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O only): the fixed sections (E3) and every Appendix A name that maps to one, with
//! the legacy rule of its site at 94ef85f. Every other section lives in its crate's `knobs.rs`.

use crate::Knobs;
use std::path::PathBuf;

/// The config root: `numerics` and `allow_dequant`.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "")]
pub struct Numerics {
    /// Kernel numerics: `exact` = decode calls keep the exact products (on Metal prompts are rounded
    /// all the same), `fast` = any kernel inside the quality gate.
    #[knob(default = "default", words = ["default", "exact", "fast"])]
    pub numerics: String,
    /// Insert `dequant` when no kernel of a brick accepts the file's format on the device.
    #[knob(default = false)]
    pub allow_dequant: bool,
}

/// Fusions turned off (unfused paths, for bisecting).
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "fusion")]
pub struct Fusion {
    /// Fusion parts turned off (`q8_multi`, MoE parts, ...).
    #[knob(legacy = "KONYOK_UNFUSED", rule = "parse")]
    pub disable: Vec<String>,
    /// Attention combine + gate unfused.
    #[knob(default = false, legacy = "KONYOK_UNFUSED_COMBINE_GATE", rule = "set")]
    pub disable_combine_gate: bool,
    /// RoPE + KV append unfused.
    #[knob(default = false, legacy = "KONYOK_UNFUSED_ROPE_KV", rule = "set")]
    pub disable_rope_kv: bool,
    /// Paired RoPE unfused.
    #[knob(default = false, legacy = "KONYOK_UNFUSED_ROPE_PAIR", rule = "set")]
    pub disable_rope_pair: bool,
}

/// Kernel selection.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "kernels")]
pub struct Kernels {
    /// `site=kernel` pins, over the tuner and the rank.
    #[knob]
    pub force: Vec<String>,
    /// `kernel.knob=value` pins of kernel knobs.
    #[knob]
    pub knobs: Vec<String>,
    /// `plan.lock`: `off`, `auto` (the built-in lock that matches) or a file.
    #[knob(default = "off")]
    pub lock: String,
}

/// The kernel autotuner.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "tune")]
pub struct Tune {
    /// Tune with cold caches.
    #[knob(default = true, legacy = "KONYOK_COLD_TUNE", rule = "not0")]
    pub cold: bool,
    /// Tuner DB: unset/`0` = none, `1` = `~/.cache/konyok/tune`, else a directory (the site keeps its parser).
    #[knob(legacy = "KONYOK_TUNE_CACHE", rule = "parse")]
    pub cache: Option<String>,
    /// Timed reps per candidate (0 = auto: 15 with a flush, else 5).
    #[knob(default = 0, range = 0..=240, legacy = "KONYOK_TUNE_REPS", rule = "parse")]
    pub reps: u32,
    /// Weight copies cycled to defeat caches, MiB.
    #[knob(default = 256, range = 0..=65536, legacy = "KONYOK_TUNE_COLD_MB", rule = "parse")]
    pub cold_mb: u32,
    /// Cache flush buffer between reps, MiB (0 = copies instead).
    #[knob(default = 64, range = 0..=65536, legacy = "KONYOK_TUNE_FLUSH_MB", rule = "parse")]
    pub flush_mb: u32,
    /// Print every candidate's time.
    #[knob(default = false, legacy = "KONYOK_TUNE_DEBUG", rule = "set")]
    pub debug: bool,
}

/// Execution policy (today's defaults) and traces.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "exec")]
pub struct Exec {
    /// Greedy argmax on the device.
    #[knob(default = true, legacy = "KONYOK_DEVICE_ARGMAX", rule = "not0")]
    pub device_argmax: bool,
    /// Device-resident decode step: `on`, `off`, `all` (every device).
    #[knob(default = "on", words = ["on", "off", "all"], legacy = "KONYOK_DEV_STEP", rule = "map",
           map = [("0", "off"), ("1", "all")])]
    pub dev_step: String,
    /// Recorded decode graphs.
    #[knob(default = true, legacy = "KONYOK_GRAPH", rule = "not0")]
    pub graph: bool,
    /// Replay decode graphs in the graph-model executor (konyok-exec): `on` (CUDA devices only), `off`,
    /// `all` (every device). On for CUDA since R03 (bonsai 27B: bit-equal to eager, +21 % decode
    /// tok/s on a 3090); `exec.graph` still governs the old qwen35 runner.
    #[knob(default = "on", words = ["on", "off", "all"], legacy = "KONYOK_GRAPH_REPLAY", rule = "map",
           map = [("0", "off"), ("1", "all")])]
    pub graph_replay: String,
    /// Decode replay on wgpu devices (Vulkan, wgpu-Metal) through the software graph of the
    /// vendored CubeCL wgpu runtime: `auto` (CUDA replays as `exec.graph_replay` says, wgpu stays
    /// eager until VKM-REPLAY measures it), `on` (CUDA and wgpu), `off` (no device replays).
    #[knob(default = "auto", words = ["auto", "on", "off"], legacy = "KONYOK_CUBE_REPLAY",
           rule = "parse")]
    pub cube_replay: String,
    /// Log refused graph writes.
    #[knob(default = false, legacy = "KONYOK_GRAPH_TRACE", rule = "set")]
    pub graph_trace: bool,
    /// Print the tilings and runtime declines of the graph-model executor (konyok-exec).
    #[knob(default = false, legacy = "KONYOK_PLAN_DUMP", rule = "set")]
    pub plan_dump: bool,
    /// Profile mode (`kernels`, ...; the site keeps its parser).
    #[knob(legacy = "KONYOK_PROFILE", rule = "parse")]
    pub profile: Option<String>,
    /// Warm the model before serving.
    #[knob(default = true, legacy = "KONYOK_WARMUP", rule = "not0")]
    pub warmup: bool,
    /// Sample on the host from the logits buffer.
    #[knob(
        default = false,
        legacy = "KONYOK_DIRECT_HOST_SAMPLING",
        rule = "set_not0"
    )]
    pub direct_host_sampling: bool,
    /// Directory for per-dispatch stamp CSVs.
    #[knob(legacy = "KONYOK_STAMPS_TRACE", rule = "parse")]
    pub stamps_trace: Option<PathBuf>,
    /// File for the dispatch trace.
    #[knob(legacy = "KONYOK_DISPATCH_TRACE", rule = "parse")]
    pub dispatch_trace: Option<PathBuf>,
}

/// Speculative decoding, the engine layer (E7; MDF `spec` and the request override it).
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "spec")]
pub struct SpecCfg {
    /// Draft source.
    #[knob(default = "off", words = ["off", "mtp", "drafter", "ngram", "auto"])]
    pub mode: String,
    /// Draft tokens per verify at most.
    #[knob(default = 3, range = 1..=7)]
    pub n_max: u32,
    /// Draft tokens per verify at least.
    #[knob(default = 1, range = 1..=7)]
    pub n_min: u32,
    /// Draft length follows acceptance.
    #[knob(default = false)]
    pub adaptive: bool,
    /// Least draft probability to keep drafting.
    #[knob(default = 0.0)]
    pub p_min: f64,
    /// Drafted tokens the acceptance is measured over.
    #[knob(default = 12, range = 1..=4096)]
    pub window: u32,
    /// Tokens drafting stays off after the gate closes (0: off for the request).
    #[knob(default = 96, range = 0..=1048576)]
    pub retry_after: u32,
    /// Acceptance below which drafting pauses.
    #[knob(default = 0.45)]
    pub min_accept: f64,
    /// Shortest n-gram suffix match that drafts.
    #[knob(default = 3, range = 1..=64)]
    pub ngram_min: u32,
    /// Match length from which `n_max` tokens are drafted.
    #[knob(default = 9, range = 1..=64)]
    pub ngram_max: u32,
}

/// The KV cache.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "cache")]
pub struct Cache {
    /// KV pool element type.
    #[knob(default = "auto", words = ["auto", "f16", "f32"], legacy = "KONYOK_KV_POOL", rule = "parse")]
    pub kv_pool: String,
}

/// Memory: the guard, uploads, residency.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "mem")]
pub struct Mem {
    /// Admission guard on.
    #[knob(default = true, legacy = "KONYOK_MEM_GUARD", rule = "map",
           map = [("off", "false"), ("0", "false"), ("false", "false"), ("no", "false"), ("*", "true")])]
    pub guard: bool,
    /// RAM kept free (`16G`, `8192M`, `12%`, `0`; the site keeps its parser).
    #[knob(legacy = "KONYOK_MEM_RESERVE", rule = "parse")]
    pub reserve: Option<String>,
    /// Smallest load the guard checks, MiB.
    #[knob(legacy = "KONYOK_MEM_GUARD_MIN_MIB", rule = "parse")]
    pub guard_min_mib: Option<u64>,
    /// Cross-process ledger: a file, or `off`.
    #[knob(legacy = "KONYOK_MEM_LEDGER", rule = "parse")]
    pub ledger: Option<String>,
    /// Forced pressure level (the site keeps its parser).
    #[knob(legacy = "KONYOK_MEM_PRESSURE", rule = "parse")]
    pub pressure: Option<String>,
    /// File holding the pressure level.
    #[knob(legacy = "KONYOK_MEM_PRESSURE_FILE", rule = "parse")]
    pub pressure_file: Option<PathBuf>,
    /// Sync uploads every this many MiB (0 = never).
    #[knob(default = 256, range = 0..=1048576, legacy = "KONYOK_UPLOAD_SYNC_MIB", rule = "parse")]
    pub upload_sync_mib: u32,
    /// Keep loaded weights resident across reloads.
    #[knob(default = true, legacy = "KONYOK_LOAD_PERSISTENT", rule = "not0")]
    pub load_persistent: bool,
    /// Embedding table copied to RAM (`false` = rows from the mmap).
    #[knob(default = true, legacy = "KONYOK_EMBED_MMAP", rule = "map", map = [("1", "false")])]
    pub embed_resident: bool,
    /// Expert budget override: bytes or `24G`; `0` forces every expert resident.
    #[knob(env = "KONYOK_EXPERT_BUDGET")]
    pub expert_budget: Option<String>,
    /// Memory trace: 0 off, 1 totals, 2 with device pools.
    #[knob(default = 0, range = 0..=2, legacy = "KONYOK_MEM_TRACE", rule = "map", map = [("2", "2"), ("*", "1")])]
    pub trace: u32,
}

/// Model definitions.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "mdf")]
pub struct MdfCfg {
    /// Directory of sidecar `<id>.mdf.yaml` files (layer 2).
    #[knob(env = "KONYOK_MDF_DIR")]
    pub dir: Option<PathBuf>,
    /// `path=value;...` overrides (layer 5).
    #[knob(env = "KONYOK_MDF_SET")]
    pub set: Option<String>,
    /// MDF embedded in the GGUF: `prefer_rev` or `deny`.
    #[knob(default = "prefer_rev", words = ["prefer_rev", "deny"])]
    pub embedded: String,
}
