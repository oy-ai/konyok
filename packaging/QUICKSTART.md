# konyok — preview build for Apple silicon (macOS 15+)

Preview of an LLM inference engine written in Rust (Metal). OpenAI-compatible server, GGUF models.

If you did not build this yourself, the signed release is easier to install:
```sh
curl -fsSL https://oy-ai.dev/install.sh | sh
```

<!-- unsigned -->
## Unsigned preview build: allow the binary first
This archive is an unsigned preview build (not notarized), so macOS quarantines it. Once:
```sh
xattr -d com.apple.quarantine ./konyok
./konyok --help
```
Signed and notarized builds (the `.pkg`, or an archive without this section) do not need this step.

<!-- /unsigned -->
## 1. Check the binary
```sh
./konyok --version
```
Installed from the `.pkg`, the binary is `/usr/local/bin/konyok` (call it as `konyok`) and these
files are in `/usr/local/share/konyok`.

## 2. Get a model
The server needs more memory than the file is large; how much more depends on the number of slots and the context size.
- a smaller one: `./konyok pull hf:unsloth/Qwen3-8B-GGUF:Q4_K_M`
- a larger one: `./konyok pull hf:unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL` (MoE; ~21 GB)

`./konyok list` shows what is cached (~/.cache/konyok/models).

## 3. Benchmark (llama-bench style)
```sh
./konyok bench --model hf:unsloth/Qwen3-8B-GGUF:Q4_K_M -p 512 -n 128 -r 3
```
Compare with `llama-bench -m <same .gguf> -p 512 -n 128 -r 3` from llama.cpp (on M1-M4 it already runs its
non-tensor kernels; on M5 add `GGML_METAL_TENSOR_DISABLE=1` only if you want to compare the M1-M4 paths).

## 4. Compare with llama.cpp in one command
```sh
./bench-vs-llamacpp.sh /path/to/llama.cpp/build/bin/llama-bench model1.gguf [model2.gguf ...]
```
Runs pp512, pp8192 and tg128 on both engines with the same files and writes `results-<chip>.txt`.
Please send that file back.

## 5. Serve the OpenAI API
```sh
./konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```
For your own settings edit `serve.toml` (model ref/path, id), then:
```sh
./konyok serve --config serve.toml --bind 127.0.0.1:8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"<id from serve.toml>","messages":[{"role":"user","content":"Hello"}]}'
```

## Notes
- Requests answered at once: 2 by default, set with `n_slots` in `[server.scheduler]`. Qwen4, Qwen3.8-Flash-Next,
  DeepSeek-V4.1 and Hy4 on Metal pick 1 to 8 by the free memory, set with `slots` in `[model.options.extra]`.
- M1-M4 run the Metal 3 path (simdgroup 8x8 matrices); M5 uses Metal 4 tensor ops. `CUBECL_METAL_TENSOR_OPS=0`
  forces the Metal 3 path anywhere.
- `--prefill-gemm exact` changes prompt processing of 2-bit weights (Q2_0, PQ2_0) only.
- Feedback welcome: `bench` tokens/s next to llama.cpp's on the same file, plus chip / RAM / macOS version.
