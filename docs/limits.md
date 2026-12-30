# Limits

konyok is early. Flags, config keys and APIs will change. It is not on crates.io, because we patch CubeCL, burn-dispatch and
MiniJinja in `vendor/` and such patches do not reach crates.io users. Install the ready-made build or build it from git.

## Hardware

| backend | device | status |
|---|---|---|
| Metal (`--features metal-native`) | Apple silicon | **supported**. Developed and measured on an M5 Ultra, whose matrix units it uses through Metal 4. M1 to M4 take a second path (Metal 3), see below |
| Vulkan (`--features vulkan`) | AMD (RADV, tested on Strix Halo / Radeon 8060S), NVIDIA (one RTX 3090) | in progress, slower than llama.cpp: [numbers](benchmarks.md#vulkan). The Linux build ran the same models on the RTX 3090 as with CUDA, see below |
| CUDA (`--features cuda`) | NVIDIA (tested on one RTX 3090) | in progress. In our last comparison with llama.cpp three of four models did not load with the default settings; llama.cpp ran them. The newer Linux build answers correctly with Qwen3 0.6B, 4B and 14B, Dory 1.0 and Qwen3.8-27B, the last at only 1.5 to 3 tokens per second. Qwen4-35B-A3B does not fit in 24 GB |
| Windows | NVIDIA through CUDA (one GTX 1660 Ti, 6 GB) | in progress. Qwen3 0.6B and 4B answer correctly. Dory 1.0 needs `--ctx 1792` and `KONYOK_KV_POOL=f16` there, and Qwen3 14B does not fit. No RTX card was tested on Windows. The program is not signed, so Windows can warn you |
| ROCm (`--features rocm`) | AMD HIP | compile target only |
| CPU `flex` (default) | any | pure-Rust reference kernels, the correctness baseline; slow |
| CPU `cube-cpu` | any (needs LLVM) | the same CubeCL kernels as the GPUs, compiled for the host; used to test GPU kernels without a GPU |

The builds for Windows and Linux are experimental. They need only the graphics driver, for CUDA
version 580 or newer, and on Linux glibc 2.35 or newer. We have not tested them with an AMD or Intel card.

In the config these devices are called `metal:0`, `vulkan:0`, `cuda:0`, `flex` and `cube-cpu`.

konyok is meant for macOS 15 or newer, but we have tested the GPU only on macOS 27.2, on an M5 Ultra. On macOS 15 our CI
builds it and runs the tests that need no GPU. We know of nobody who has run a model on macOS 15 or 26.

Our figures come from an M5 Ultra, and we have run Qwen4 only there. On Macs with M1 to M4 llama.cpp can currently be faster. One user
compared 0.1.0 with llama.cpp on an M4 Pro:

- Qwen4 wrote about 26 % slower at 4,096 tokens and fell further behind in longer chats.
- Qwen3.6 read prompts at about 60 % of llama.cpp's speed.

We have no such Mac. We can only switch off the matrix units of our M5 Ultra, which then takes the same path. The loss in long chats and
the slow reading show there too, and we worked on both for 0.1.1. [On that path](benchmarks.md#long-prompts) Qwen4 now writes faster than
llama.cpp at every length up to 131,072 tokens. Qwen3.6 still reads the first 4,096 tokens 25 % slower, longer prompts at about the
same speed. The gap at 4,096 tokens does not show there, so we do not know
whether it is any smaller now. If you have an M1 to M4, please measure and tell us.

The [36 GB file](models.md#what-runs) needs a Mac with at least 64 GB of memory.

There is one older outside run on an M4 Pro, with an earlier build, Qwen3.6-27B (Q4_K_M) and llama.cpp b12774. We do not know its
macOS version. It says nothing about today's build or about longer contexts. In tokens per second:

| | konyok | llama.cpp |
|---|---:|---:|
| reading a prompt of 512 tokens | 125.0 | 125.8 |
| reading a prompt of 8,192 tokens | 104.7 | 110.5 |
| writing 128 tokens | 13.2 | 12.7 |

## Models

- Qwen4, DeepSeek-V4.1 and Hy4 run on Metal only.
- Tool calls need a chat template in the format of Qwen3-Coder, Qwen3 (JSON in `tool_call` tags), DeepSeek-V4.1 or Hy4. With any
  other model, Gemma 4 for example, a request with `tools` gets HTTP 501.
- Pictures are [experimental](models.md#pictures).
- Not every GGUF of a listed model loads. [Which files work](models.md#which-files-work)

## Speed, memory and accuracy

- The first start of a model is slow, because konyok builds its GPU kernels and for most models also tests which of them are
  fastest. On an M5 Ultra, with the model file already in memory, it took 40 seconds until Qwen3.5 4B was ready, 10 with
  Qwen3 0.6B and 22 with Qwen4-35B-A3B. Later starts take 5, 1.4 and 18 seconds. The terminal says when the model is ready.
  After an update of konyok or macOS the first start is slow again.
- If macOS does not have the model file in memory yet, loading takes longer, about 36 seconds with Qwen4 in an earlier test.
  konyok then also reads prompts slower until you stop it, with Qwen4 about 4,800 instead of 6,650 tokens per second at 8K
  tokens. Start it a second time to fix that.
- If another program held up a test, konyok tests those kernels once more at the next start. So that start can be slower too.
- The results of these tests are in `~/.cache/konyok/tune`. `KONYOK_TUNE_CACHE=0` turns that off, and then every start is slow.
- We use [more memory](benchmarks.md#memory) than llama.cpp with the same slots and context.
- konyok reserves the memory for the whole context when it loads a model, for up to 8 requests at once. With Qwen4-35B-A3B that is
  about 31 KB per token of context and request. On our M5 Ultra it used 32 GB of GPU memory with a context of 8,192 tokens and 51 GB
  with 81,920. If that is too much, set `slots = 1` in `[model.options.extra]` for one request at a time, or a smaller `n_ctx` in
  `[model.options]`.
- Our memory estimate counts the context only with a fixed number of `slots` on Metal. With automatic slots konyok takes as many
  as fit. Everywhere else a model with a large `n_ctx` can still be refused after it was loaded. Then set the estimate yourself
  with `mem_estimate_mib` in its `[[model]]`.
- While a new prompt is read, other requests slow down [more than with llama.cpp](benchmarks.md#a-new-prompt-while-others-wait).
- With Qwen3.6-35B-A3B writing gets slower the longer the context is, on an M5 Ultra from 187 tokens per second at 4,096 tokens to 85 at
  131,072. With Qwen4 it [stays fast](benchmarks.md#long-prompts).
- With Qwen4, each turn of a chat reads up to 4,095 old tokens again. [What you can do](cookbook.md#long-chats-with-qwen4)
- With 20 or more requests at once we miss [our own accuracy target](benchmarks.md#accuracy).
- On the CPU, and for models on the general executor, a request that runs alone also drafts from
  repeated text, even in exact mode. That can change the last bits of the logits, and at a near tie the next token.
  `mode = "off"` in `[engine.spec]` turns all drafts off.

## Server

`serve` listens on localhost and needs no key there. On any other address it wants a `bearer_file` or TLS client certificates
and refuses to start without them.

You can override that with `insecure_open` in a `[[listener]]` table. With `"api"` everyone who reaches the port can send
requests and load configured models. With `"all"` they can unload them too. Only do this on a network where you trust every
device.

Limits count per server, not per client, so one client can take all the places. More in [SECURITY.md](../SECURITY.md).

## Tests

GitHub's Macs have no GPU that our Metal kernels can use. The CI there checks the CPU build only, and lists the 184 tests that
need a real Metal device as `NOT RUN, no usable Metal device`. We run the GPU tests on our own Macs.

The tests that compare every GPU launch with a recording are not in this repository, because the recordings are too large.

In the CPU build 23 tests are known to fail on macOS. The CI prints them and turns red only for a failure that is not on
[the list](../tools/ci/known-failures.txt).

| tests | why they fail |
|---|---|
| `cli_device` (1), `tiny_golden` (2) | several tokens checked in one call give slightly different last bits than one call per token |
| `trace_*` (6), `attach` (1) | the planned GPU steps no longer match the recorded ones; macOS only |
| `lock_rows` (6) | the recorded plans are missing; macOS only |
| `arch_literals` (2), `xv_gone` (4), `m3_exit` (1) | they check clean-ups that we have not finished |

With Metal features about 130 tests failed on our development tree in December 2026. About 50 belong to a kernel planner that
we are going to remove. About 50 compare descriptions of GPU launches with recordings that are old or missing, and compute
nothing. The kernel conformance tests are not among the failures.

Comments in the code and some documents mention files under `docs/` and `tools/` that are not part of this repository.
