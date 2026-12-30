# Models

## What runs

| architecture (`general.architecture`) | models | runs on |
|---|---|---|
| `qwen4exp` | Qwen4-35B-A3B (hyper-connections, gated attention + Gated DeltaNet, MoE, MTP head), Qwen3.8-Flash-Next; the dense Qwen4 layout has run only on random weights | Metal only |
| `qwen35moe` | Qwen3.6-35B-A3B (Gated DeltaNet + gated attention, MoE) | Metal (fastest), Vulkan, CPU |
| `qwen35` | the dense hybrids: Qwen3.8-27B, Ternary-Bonsai-2-27B (PQ2_0) | Metal, Vulkan, CUDA, CPU |
| `qwen3` | Qwen3 dense, incl. Qwen3-Embedding (`/v1/embeddings`) | Metal, CPU |
| `gemma4` | Gemma 4 26B-A4B (sliding-window + full attention, 128-expert MoE) | Metal, CPU |
| `deepseek41` | DeepSeek-V4.1 Flash (hyper-connections, compressed/sparse attention, Engram n-grams, 384-expert MoE) | Metal only |
| `hy_v4` | Tencent Hy4 (770B MoE, latent attention) | Metal only |
| `dory` | NVIDIA Nemotron-Labs Dory1.0-4B (looped / latent-recurrent) | Metal, CUDA, CPU |
| `dory2` | NVIDIA Dory 2.0 (4B), new in 0.1.1 | Metal, CPU; checked with NVIDIA's file on short prompts only |

"Runs on" means that the model has run there at some point during development. It does not mean that we test it all the time.

Qwen4-35B-A3B in UD-Q4_K_XL is the model we test most. On 27 December 2026 we also ran Qwen3.8-27B and Gemma 4 26B-A4B
with their real weights, but only with a few requests each. Qwen3.5-4B (`qwen35`) gave answers and made one correct tool call
that day, on Metal. That is all we have tested with it. Qwen3, the dense
hybrids, Qwen3.6, Gemma 4 and Dory have automatic tests on Metal, but on tiny made-up models of the same shape. DeepSeek-V4.1
and Hy4 are experimental. Their tests check single kernels and the order of GPU launches, not answers.

We have run Qwen4 on an M5 Ultra only, never on an M1 to M4. If you try, please tell us how it went. The file
`hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` is 36 GB, so take a Mac with at least 64 GB of memory.

## Which files work

konyok reads GGUF, single or split, and safetensors as Hugging Face stores them, with `config.json` and `tokenizer.json`.

These formats decode bit for bit like in ggml: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K to Q6_K, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, Q2_0 and PQ2_0. The last one is from Prism ML and has folded Walsh-Hadamard
weights.

Not every GGUF of a model works. For Qwen4 on Metal we have used the mix inside UD-Q4_K_XL with real weights. That is Q8_0,
Q6_K, Q5_K, Q4_K, IQ4_NL and F32, with F16 and BF16 for a few small tensors. The code also accepts Q2_K, Q3_K, Q4_0, Q4_1, Q5_0,
Q5_1, the other IQ formats and MXFP4, but nobody has tested them.

Qwen4, DeepSeek-V4.1 and Hy4 share their Metal kernels. They refuse a file with expert weights in F16 or BF16, and a file where
the gate and up weights of the experts have different formats. Qwen4 also refuses attention or output matrices in F16. The
error names the tensor. Different formats in different layers are fine.

The tokenizer comes from the GGUF or from `tokenizer.json`. The chat template comes from the model.

## Pictures

Pictures are experimental. On 27 December 2026 we gave Gemma 4 26B-A4B and Qwen3.8-27B four pictures each on an M5 Ultra, and
asked three questions with known answers. All answers were right, and the descriptions matched those of llama.cpp 1.1.1. We
have not checked Bonsai. Qwen4 and DeepSeek-V4.1 take no pictures on a Mac and refuse such a request.

## Where models come from

| ref | fetches |
|---|---|
| `hf:<org>/<repo>:<quant>` | the GGUF whose file name carries the quant (`Q4_K_M`, `IQ2_XXS`, `BF16`), every shard of a split model |
| `hf:<org>/<repo>:<path>` | exactly that file (`mmproj-*` only this way) |
| `hf:<org>/<repo>` | the safetensors set (weights, index, `config.json`, tokenizer files, chat template) |
| `...@<rev>` | a branch, tag or commit (default `main`) |
| `https://host/path/model.gguf[#sha256=<hex>]` | one file; the fragment pins its digest |
| `ollama:<name>[:<tag>]` | the GGUF layer of an Ollama registry manifest |

Downloads resume, run in parallel and are checked with sha256. They land in `~/.cache/konyok/models`. Change that with
`KONYOK_MODELS_DIR` or `--cache-dir`. If you already have models in the Hugging Face cache or in Ollama, konyok uses
them and does not change them.

`HF_TOKEN` goes to the Hugging Face endpoint only, never to its CDN. `HF_ENDPOINT` and the usual proxy variables work. With
`--offline` or `HF_HUB_OFFLINE=1` nothing connects at all.

`konyok serve` takes such a ref, a GGUF file or a snapshot folder. It uses the GPU if there is one. If not, it warns you
and runs on the CPU. `--device` picks another device. The context is 4096 tokens, prompt and answer together. `--ctx 32768`
sets another length, up to what the model was trained for. More context needs more memory. If you name several models, each
loads when it is first asked for. For your own settings write a config and start it with `--config`. You cannot give a model
and `--config` together.

The `path` of a model in the serve config can be such a ref. Set `auto_download = true` under `[pull]` and the server fetches
what is missing before it starts to listen.

## Slots

A slot is one request being answered. Further requests wait.

| model | slots by default | setting |
|---|---|---|
| Qwen4, Qwen3.8-Flash-Next, DeepSeek-V4.1 and Hy4 on Metal | 1 to 8, as many as fit in half of the free memory budget | `slots` in `[model.options.extra]` |
| every other model | 2 | `n_slots` in `[server.scheduler]`, or in `[server.scheduler_per_model."<id>"]` for one model |

If the Metal kernels do not cover a file of the first group, it runs on the slower general executor with 2 slots. The server
says so when it loads the file.

The server needs more memory than the file is large. How much more depends on the slots and the context size.

## MTP

On Metal, a model with an MTP head (Qwen4) drafts from it by default. To switch that off, set `mtp = false` in
`[model.options.extra]` for a model, or `mode = "off"` in `[engine.spec]` for the server. In exact mode drafts from the MTP
head are off unless you ask for them. Every drafted token is checked by the model.

`konyok plugins` lists every architecture, format, kernel and sampler in your build.
