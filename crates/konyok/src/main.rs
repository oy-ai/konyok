// SPDX-License-Identifier: Apache-2.0

//! `konyok`: the composition root. The ONLY place that names plugin crates (`cmd::plugins`).

mod cmd;
mod knobs;
mod mdf_reader;
#[cfg(all(test, unix))]
mod restart;

use clap::{Parser, Subcommand};
use konyok_core::{Error, Result};
use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "konyok",
    about = "konyok: LLM inference + fine-tuning engine (https://github.com/oy-ai/konyok)",
    disable_version_flag = true
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// Print name, version, git commit, license and home page, then exit.
    #[arg(short = 'V', long, global = true)]
    version: bool,
    /// Metal prefill GEMM activations: `int8` (default, alias `fast`; fastest, KL ~1e-4),
    /// `half` (llama.cpp mul_mm's precision class) or `hilo` (alias `exact`: more accurate,
    /// slowest); also `half-big`, `off`. Qwen4, DeepSeek V4.1 and Hy4 on Metal always compute prompts
    /// in half precision; they refuse `hilo`, `half-big` and `off`. Wins over `KONYOK_QGEMM_TOPS` and
    /// the serve config's `[metal] prefill_gemm` / `precision`.
    #[arg(long, global = true, value_parser = ["int8", "half", "hilo", "half-big", "off", "fast", "exact"])]
    prefill_gemm: Option<String>,
    /// RAM kept free for the OS and other apps: no model, KV pool or cache is loaded when it
    /// would leave less (`16G`, `8192M`, `12%`, `0`). Default `max(8G, 10% of RAM)`; also
    /// `KONYOK_MEM_RESERVE`. `KONYOK_MEM_GUARD=off` turns the guard off.
    #[arg(long, global = true, value_name = "SIZE")]
    mem_reserve: Option<String>,
    /// Share the GPU politely (tests, benches beside a desktop): two command buffers in flight,
    /// short buffers, the GPU idles at least 20 % of the time. Also `KONYOK_GPU_POLITE=1`.
    #[arg(long, global = true)]
    gpu_polite: bool,
    /// An engine config value, `path=value` (repeatable): the last layer, over the environment
    /// (`konyok config doc` lists the paths).
    #[arg(long, global = true, value_name = "PATH=VALUE")]
    engine: Vec<String>,
    /// Speculative decoding for every model, `key=value` (repeatable; MDF patches `spec.*`).
    #[arg(long, global = true, value_name = "KEY=VALUE")]
    spec: Vec<String>,
    /// A vision projector for the model (the MDF patch `attach.vision.src`).
    #[arg(long, global = true, value_name = "PATH")]
    mmproj: Option<PathBuf>,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
enum Cmd {
    /// List every registered plugin, per registry. Fails when the binary was linked without the type
    /// table its kernels need.
    Plugins,
    /// The header of a checkpoint (metadata, tensor index, tokenizer digests; no weight bytes) as JSON on stdout:
    /// `fixtures/headers/<row>.json` (header reads only).
    Header {
        /// GGUF file (first shard) or safetensors file / directory.
        #[arg(long)]
        model: PathBuf,
    },
    /// Download a model into the cache: `hf:<org>/<repo>[:<quant-or-file>][@rev]`,
    /// `https://.../file.gguf[#sha256=<hex>]` or `ollama:<name>[:<tag>]`. Resumable; prints the
    /// result as JSON, progress on stderr.
    Pull {
        /// The model ref.
        reference: String,
        #[command(flatten)]
        cache: cmd::pull::CacheArgs,
    },
    /// List the models in the cache.
    List {
        #[command(flatten)]
        cache: cmd::pull::CacheArgs,
    },
    /// Remove a model from the cache (blobs another ref still uses stay).
    Rm {
        /// The model ref, as pulled.
        reference: String,
        #[command(flatten)]
        cache: cmd::pull::CacheArgs,
    },
    /// Print the local path of a cached model (no network; also finds an existing HF / Ollama store).
    Which {
        /// The model ref.
        reference: String,
        #[command(flatten)]
        cache: cmd::pull::CacheArgs,
    },
    /// Write a tiny synthetic checkpoint (gate rows `toy-flex`, `franken-tiny-flex`); prints its path.
    Tiny {
        /// `qwen3`, `qwen35` or `qwen35moe`.
        arch: String,
        /// Output directory.
        out: PathBuf,
        /// Weight seed.
        #[arg(long, default_value_t = 3)]
        seed: u64,
    },
    /// Detect and resolve a model's architecture without loading weights.
    Inspect {
        /// GGUF file or HF snapshot directory (or a cached model ref).
        path: PathBuf,
        /// Also hash the weight files (`weights_sha256`, as `/health` reports it).
        #[arg(long)]
        sha256: bool,
    },
    /// llama-bench's pp/tg tests on the engine (batch 1, random tokens, warm-up + reps).
    Bench {
        /// GGUF file or HF snapshot directory (or a cached model ref).
        #[arg(long)]
        model: PathBuf,
        /// Device selector (`metal:0`, `flex`, ...).
        #[arg(long, default_value = "metal:0")]
        device: String,
        /// Numerics profile (`ggml_cpu`, `ggml_cuda`, `f32`, `torch_f32`); default by backend:
        /// `ggml_cpu` on flex / cpu, else `f32` (what a default load serves; `dump` defaults
        /// CUDA to its `ggml_cuda` oracle instead).
        #[arg(long)]
        numerics: Option<String>,
        /// Prompt length of the pp test (0 = skip), llama-bench `-p`.
        #[arg(short = 'p', long, default_value_t = 512)]
        n_prompt: usize,
        /// Generated tokens of the tg test (0 = skip), llama-bench `-n`.
        #[arg(short = 'n', long, default_value_t = 128)]
        n_gen: usize,
        /// Timed repetitions, llama-bench `-r`.
        #[arg(short = 'r', long, default_value_t = 5)]
        reps: usize,
        /// Prefill chunk (llama-bench `-ub`).
        #[arg(long, default_value_t = 512)]
        ubatch: usize,
        /// Tokens already in the cache when the tests start, llama-bench `-d` (filled once,
        /// untimed; the reps then continue that sequence, see `cmd::bench`).
        #[arg(short = 'd', long, default_value_t = 0)]
        depth: usize,
        /// Token RNG seed.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Profile one extra untimed rep per test (`1`, `sync`, `kernels`, `stamps`: per-dispatch
        /// device timestamps with no sync, wgpu runtimes; `KONYOK_STAMPS_TRACE=<dir>` also writes
        /// the raw records as `<dir>/<test>.stamps.csv`).
        #[arg(long)]
        profile: Option<String>,
        /// Pin a kernel per family (`gdn=gdn_cube_chunked`; repeatable), as `dump`.
        #[arg(long)]
        kernel_force: Vec<String>,
    },
    /// Speculative decoding (n-gram / suffix drafter) vs plain decode per prompt: speed,
    /// acceptance, greedy bit-identity (tokens and logits).
    Spec {
        /// GGUF file or HF snapshot directory.
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "metal:0")]
        device: String,
        /// Prompt files (`{"id", "text"}` JSONL; repeatable).
        #[arg(long, required = true)]
        prompts: Vec<PathBuf>,
        /// Only these prompt ids (comma-separated).
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
        /// Tokens generated per prompt (the first comes from the prefill).
        #[arg(short = 'n', long, default_value_t = 128)]
        n_gen: usize,
        /// Draft length of a long suffix match (verify = 1 + drafts tokens, at most 8).
        #[arg(long, default_value_t = 3)]
        max_draft: usize,
        /// Shortest suffix match that drafts.
        #[arg(long, default_value_t = 3)]
        min_match: usize,
        /// Suffix match from which --max-draft tokens are drafted.
        #[arg(long, default_value_t = 9)]
        long_match: usize,
        /// Draft length of a shorter match.
        #[arg(long, default_value_t = 1)]
        short_draft: usize,
        /// Halve the draft cap after a fully rejected draft, grow it after a fully accepted one.
        #[arg(long)]
        adaptive: bool,
        /// 0 = greedy; else softmax temperature (rejection sampling).
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 1)]
        seed: u32,
        #[arg(long, default_value_t = 512)]
        ubatch: usize,
        /// `plain`, `spec` or `both`.
        #[arg(long, default_value = "both")]
        modes: String,
        /// Also write the summary JSON here.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Only time verifies of 1..=8 tokens on the first prompt, this many reps each.
        #[arg(long, default_value_t = 0)]
        verify_bench: usize,
        /// With --verify-bench: per-dispatch stamps of one verify per width.
        #[arg(long)]
        stamps: bool,
    },
    /// The engine config: show, doc, check.
    Config {
        #[command(subcommand)]
        cmd: cmd::config::ConfigCmd,
    },
    /// Encode one image with a model's vision attachment.
    Vision(cmd::vision::VisionArgs),
    /// Model definitions (MDF): check, explain, extract, header, embed.
    Mdf {
        #[command(subcommand)]
        cmd: cmd::mdf::MdfCmd,
    },
    /// Serve the HTTP API.
    ///
    /// `konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0` is all it takes: no config file is needed.
    Serve {
        /// Models to serve: references (`hf:org/repo:QUANT`, `ollama:name:tag`, a URL; downloaded
        /// first when they are not cached) or local files. Several models load when they are
        /// asked for.
        #[arg(value_name = "MODEL", conflicts_with = "file")]
        models: Vec<String>,
        /// Device of the models (`metal:0`, `cuda:0`, `cpu`, ...). Default: the GPU of this
        /// machine, else the CPU. A config file names its devices itself.
        #[arg(long, conflicts_with = "file")]
        device: Option<String>,
        /// Context length of each model in tokens, prompt and answer together (default 4096). A
        /// longer one needs more memory. A config file has `n_ctx` in `[model.options]`.
        #[arg(long, value_name = "TOKENS", conflicts_with = "file",
              value_parser = clap::value_parser!(u32).range(1..))]
        ctx: Option<u32>,
        /// A config file instead of models (TOML, see konyok_runtime::RegistryConfig).
        #[arg(long = "config", value_name = "FILE")]
        file: Option<PathBuf>,
        /// Address to listen on (default 127.0.0.1:8080). One that is not on this machine needs
        /// a key: see `[[listener]]` in the config file.
        #[arg(long)]
        bind: Option<String>,
    },
    /// Score a model against a `llama-perplexity --kl-divergence-base` file: perplexity,
    /// KL divergence and same-top on the file's own tokens (see `cmd::perplexity`).
    Perplexity {
        /// GGUF file or HF snapshot directory (or a cached model ref).
        #[arg(long)]
        model: PathBuf,
        /// The base file.
        #[arg(long)]
        kl_divergence_base: PathBuf,
        /// Device selector (`flex`, `cpu`, `cuda:0`, ...).
        #[arg(long, default_value = "flex")]
        device: String,
        /// Numerics profile (`ggml_cpu`, `ggml_cuda`, `f32`); default by backend, as in `dump`.
        #[arg(long)]
        numerics: Option<String>,
        /// Prefill chunk (llama.cpp `n_ubatch`).
        #[arg(long, default_value_t = 512)]
        ubatch: usize,
        /// Element type of the KV cache: `f16`, `bf16` or `f32` (`ggml_cpu` numerics: only `f16`).
        #[arg(long, default_value = "f16")]
        kv_dtype: String,
    },
    /// Dump logits / greedy continuations / taps for a prompt file (golden format, the
    /// konyok-testkit dump contract; see `cmd::dump`).
    Dump {
        /// GGUF file or HF snapshot directory (or a cached model ref).
        #[arg(long)]
        model: PathBuf,
        /// Prompt file (konyok-testkit `PromptCase` JSONL).
        #[arg(long)]
        prompts: PathBuf,
        /// Output directory.
        #[arg(long)]
        out: PathBuf,
        /// Device selector (`flex`, `cpu`, `cuda:0`, ...).
        #[arg(long, default_value = "flex")]
        device: String,
        /// Numerics profile (`ggml_cpu`, `ggml_cuda`, `f32`); default by backend.
        #[arg(long)]
        numerics: Option<String>,
        /// Logits of the first N prompt positions.
        #[arg(long, default_value_t = 64)]
        n_logits: usize,
        /// Logits of the last N prompt positions (long prompts).
        #[arg(long, default_value_t = 0)]
        n_tail: usize,
        /// Greedy continuation length.
        #[arg(long, default_value_t = 32)]
        n_greedy: usize,
        /// Top-k logits recorded per greedy step.
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Prefill chunk (llama.cpp `n_ubatch`).
        #[arg(long, default_value_t = 512)]
        ubatch: usize,
        /// KV cells (llama.cpp `n_ctx`); default: longest prompt + greedy rounded up to 256.
        #[arg(long)]
        ctx: Option<usize>,
        /// Element type of the KV cache: `f16`, `bf16` or `f32` (`ggml_cpu` numerics: only `f16`).
        #[arg(long, default_value = "f16")]
        kv_dtype: String,
        /// Only these prompt ids (comma-separated).
        #[arg(long, value_delimiter = ',')]
        only: Vec<String>,
        /// Activation taps (llama.cpp callback names, `l_out` or `l_out-12`; comma-separated).
        #[arg(long, value_delimiter = ',')]
        taps: Vec<String>,
        /// Rows per tap (default: --n-logits).
        #[arg(long)]
        tap_rows: Option<usize>,
        /// Also measure a prompt-cache hit through the scheduler (`prompt_cache.json`).
        #[arg(long)]
        prompt_cache_probe: bool,
        /// Pin a kernel per family (`qmatmul=qmatmul_reference`; repeatable).
        #[arg(long)]
        kernel_force: Vec<String>,
        /// Header notes (default: profile and run description).
        #[arg(long)]
        notes: Option<String>,
        /// Per-op profile of every case (`1` = wall clock, `sync` = device-synced); same as
        /// `KONYOK_PROFILE`, the flag wins.
        #[arg(long)]
        profile: Option<String>,
        /// Write the kernel names of every case's prefill and decode to `DIR/<id>.trace`
        /// (`tools/gates/trace.sh`).
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Read special-token text (`<|im_start|>`) as plain characters in the prompts whose
        /// `parse_special` is false, as llama.cpp's `konyok-dump` does (default: parse it always).
        #[arg(long)]
        honor_parse_special: bool,
    },
}

/// Installs the settings of this run; returns the `--engine` values and what `serve` serves.
fn configure(args: &Cli) -> Result<(Vec<String>, Option<cmd::serve::Source>)> {
    let engine: Vec<String> = (args.engine.iter().cloned())
        .chain(args.spec.iter().map(|s| format!("spec.{s}")))
        .chain((args.prefill_gemm.iter()).map(|mode| format!("quant.gemm.tops={mode}")))
        .collect();
    let served = match &args.cmd {
        Cmd::Serve {
            models, ctx, file, ..
        } => Some(cmd::serve::Source::of(models, *ctx, file.as_deref())?),
        _ => None,
    };
    konyok_config::install(konyok_config::EngineConfig::from_layers(
        &cmd::serve::layers(served.as_ref(), engine.clone())?,
    )?)?;
    if let Some(m) = &args.prefill_gemm {
        cmd::prefill_gemm::select(m)?;
    }
    cmd::guard::install(args.mem_reserve.as_deref())?;
    if args.gpu_polite && !konyok_backend::set_gpu_polite() {
        tracing::warn!("--gpu-polite: no wgpu runtime in this build, or the GPU is configured");
    }
    Ok((engine, served))
}

fn run(args: Cli) -> Result<()> {
    let (engine, served) = configure(&args)?;
    match args.cmd {
        Cmd::Plugins => {
            emit(&cmd::plugins::plugins());
            konyok_backend::kernel_types::check()
        }
        Cmd::Header { model } => {
            cmd::plugins::linked_plugins();
            let src = konyok_loader::open_weights(&model)?;
            emit_line(&konyok_loader::header::to_json(src.as_ref())?);
            Ok(())
        }
        Cmd::Pull { reference, cache } => {
            emit(&cmd::pull::pull(&reference, &cache)?);
            Ok(())
        }
        Cmd::List { cache } => {
            emit(&cmd::pull::list(&cache)?);
            Ok(())
        }
        Cmd::Rm { reference, cache } => {
            emit(&cmd::pull::rm(&reference, &cache)?);
            Ok(())
        }
        Cmd::Which { reference, cache } => {
            emit_line(&cmd::pull::which(&reference, &cache)?.display().to_string());
            Ok(())
        }
        Cmd::Tiny { arch, out, seed } => {
            emit_line(&cmd::tiny::tiny(&arch, &out, seed)?.display().to_string());
            Ok(())
        }
        Cmd::Inspect { path, sha256 } => {
            let path = cmd::pull::model_path(path)?;
            emit(&cmd::inspect::inspect(&path, sha256)?);
            Ok(())
        }
        Cmd::Spec {
            model,
            device,
            prompts,
            only,
            n_gen,
            max_draft,
            min_match,
            long_match,
            short_draft,
            adaptive,
            temp,
            seed,
            ubatch,
            modes,
            out,
            verify_bench,
            stamps,
        } => {
            cmd::plugins::linked_plugins();
            emit(&cmd::spec::spec(&cmd::spec::SpecArgs {
                model,
                device,
                prompts,
                only,
                n_gen,
                max_draft,
                min_match,
                long_match,
                short_draft,
                adaptive,
                temp,
                seed,
                ubatch,
                modes,
                out,
                verify_bench,
                stamps,
            })?);
            Ok(())
        }
        Cmd::Bench {
            model,
            device,
            numerics,
            n_prompt,
            n_gen,
            reps,
            ubatch,
            depth,
            seed,
            profile,
            kernel_force,
        } => {
            cmd::plugins::linked_plugins();
            let model = cmd::pull::model_path(model)?;
            emit(&cmd::bench::bench(&cmd::bench::BenchArgs {
                model,
                device,
                numerics,
                n_prompt,
                n_gen,
                reps,
                ubatch,
                depth,
                seed,
                profile,
                kernel_force,
            })?);
            Ok(())
        }
        Cmd::Config { mut cmd } => {
            let (cmd::config::ConfigCmd::Show(a)
            | cmd::config::ConfigCmd::Doc(a)
            | cmd::config::ConfigCmd::Check(a)) = &mut cmd;
            a.cli = engine;
            cmd::config::run(&cmd)
        }
        Cmd::Mdf { cmd } => cmd::mdf::run(&cmd),
        Cmd::Vision(a) => {
            emit(&cmd::vision::run(&a)?);
            Ok(())
        }
        Cmd::Serve { bind, device, .. } => {
            let source = served.ok_or_else(|| Error::Internal("serve without settings".into()))?;
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|e| Error::io("tokio runtime", e))?
                .block_on(cmd::serve::serve(source, bind, device))
        }
        Cmd::Perplexity {
            model,
            kl_divergence_base,
            device,
            numerics,
            ubatch,
            kv_dtype,
        } => {
            cmd::plugins::linked_plugins();
            let model = cmd::pull::model_path(model)?;
            emit(&cmd::perplexity::perplexity(
                &cmd::perplexity::PerplexityArgs {
                    model,
                    base: kl_divergence_base,
                    device,
                    numerics,
                    ubatch,
                    kv_dtype,
                },
            )?);
            Ok(())
        }
        Cmd::Dump {
            model,
            prompts,
            out,
            device,
            numerics,
            n_logits,
            n_tail,
            n_greedy,
            top_k,
            ubatch,
            ctx,
            kv_dtype,
            only,
            taps,
            tap_rows,
            prompt_cache_probe,
            kernel_force,
            notes,
            profile,
            trace,
            honor_parse_special,
        } => {
            cmd::plugins::linked_plugins();
            let model = cmd::pull::model_path(model)?;
            let settings = cmd::dump::DumpSettings {
                kv_dtype: cmd::dump::parse_kv_dtype(&kv_dtype)?,
                honor_parse_special,
            };
            let args = cmd::dump::DumpArgs {
                model,
                prompts,
                out,
                device,
                numerics,
                n_logits,
                n_tail,
                n_greedy,
                top_k,
                ubatch,
                ctx,
                only,
                taps,
                tap_rows,
                prompt_cache_probe,
                kernel_force,
                notes,
                profile,
                trace,
            };
            emit(&cmd::dump::dump((&args, settings))?);
            Ok(())
        }
    }
}

#[allow(clippy::print_stdout)]
fn emit(v: &serde_json::Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap_or_default());
}

#[allow(clippy::print_stdout)]
fn emit_line(s: &str) {
    println!("{s}");
}

/// The git commit the binary was built from (`build.rs`; empty outside a checkout).
pub(crate) const GIT_SHA: &str = env!("KONYOK_GIT_SHA");

/// `--version`: name, version, commit, license, home page.
fn version_text() -> String {
    use konyok_core::ident;
    let sha = if GIT_SHA.is_empty() {
        "unknown"
    } else {
        GIT_SHA
    };
    format!(
        "{} {}\ncommit: {sha}\nlicense: {}\n{}\n{}",
        ident::NAME,
        ident::VERSION,
        ident::LICENSE,
        ident::URL,
        ident::copyright()
    )
}

/// The engine's `ref` resolver (konyok-m5m6 5E07r): the default puller's cache, no download.
fn pulled_ref(r: &str) -> Result<PathBuf> {
    cmd::pull::which(r, &cmd::pull::CacheArgs::default())
}

/// The log filter used when `RUST_LOG` is unset: `warn` everywhere, `info` for the engine's own
/// crates, so `konyok serve` reports what it does without third-party noise.
fn default_log_filter() -> &'static str {
    "warn,buildid=off,konyok=info,konyok_server=info,konyok_runtime=info"
}

/// ANSI terminal colours only when stderr is a terminal and `NO_COLOR` is unset.
fn ansi_enabled(stderr_is_terminal: bool, no_color: bool) -> bool {
    stderr_is_terminal && !no_color
}

#[allow(clippy::print_stdout)]
fn main() -> ExitCode {
    if matches!(std::env::args().nth(1).as_deref(), Some("--version" | "-V")) {
        println!("{}", version_text());
        return ExitCode::SUCCESS;
    }
    let filter = if std::env::var_os("RUST_LOG").is_some() {
        tracing_subscriber::EnvFilter::from_default_env()
    } else {
        tracing_subscriber::EnvFilter::new(default_log_filter())
    };
    let ansi = ansi_enabled(
        std::io::stderr().is_terminal(),
        std::env::var_os("NO_COLOR").is_some(),
    );
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(ansi)
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    let _ = konyok_exec::sources::set_refs(pulled_ref);
    if cli.version {
        println!("{}", version_text());
        return ExitCode::SUCCESS;
    }
    let done = run(cli);
    cmd::serve::leave(
        &konyok_backend::trials::TRIALS,
        std::time::Duration::from_secs(5),
    );
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!(kind = %e.kind(), "{e}");
            ExitCode::from(match e.kind() {
                konyok_core::ErrorKind::InvalidInput | konyok_core::ErrorKind::NotFound => 2,
                konyok_core::ErrorKind::Unsupported => 3,
                _ => 1,
            })
        }
    }
}
