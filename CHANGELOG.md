# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html); entries for a release go under `## [<version>]` before the tag is cut.

## [Unreleased]

## [0.1.1] - 2026-12-31

This release is about long chats and about Macs with 64 GB or less.

- On an M5 Ultra, in a chat of 131,072 tokens, Qwen4-35B-A3B now writes 218 tokens per second. With 0.1.0 it was 126, with llama.cpp 1.2.0 it is 154. Qwen3.6-35B-A3B writes 85 instead of 60, llama.cpp 80. The time for reading the prompt is not included.
- konyok no longer refuses a model because macOS keeps files in memory.
- On Macs with M1 to M4 we have not tested the speed. We could only switch off the matrix units of our M5 Ultra. There Qwen3.6-35B-A3B still reads the first 4,096 tokens 25 % slower than llama.cpp. All numbers are in `docs/benchmarks.md`.

Thanks to lobziik on GitHub, who measured 0.1.0 on an M4 Pro and reported both problems.

### Faster

- Qwen4 no longer writes slower and slower in long chats. One token now reads only the part of the context that the model picks.
- Drafts cost less for one chat with Qwen4. konyok read the large output table once for every draft, now it reads it once for all of them. It should help most on Macs with M1 to M4.
- A chat that runs alone with Qwen4 now drafts up to two tokens per step instead of one. On an M5 Ultra with short prompts this made code 16 % and edits 19 % faster, text stayed about the same. It takes 64 MB more per slot. `draft_max` in `[model.options.extra]` sets another number.
- Qwen3.6-35B-A3B also writes faster in long chats. Our fast attention now takes its 8 query heads of 256 values per key head.
- Qwen3.6-35B-A3B and Gemma 4 26B-A4B read prompts faster, because they read 2,048 tokens per step instead of 512. This takes up to 2 GB more memory. `step_tokens` and `prefill_chunk` in `[server.scheduler]` set another size.
- A long prompt no longer stops the other answers. They now get about half of the time, and the prompt takes longer when others are writing.
- A second request no longer waits until an answer that drafts alone has ended.
- Qwen4 reads prompts at full speed also when its file was not in memory at the start. Before, it read the first 4,096 tokens at less than half of the speed and longer prompts up to a third slower, until you started it again. konyok now reads the large n-gram table of the model in the background, as long as there is enough free memory for it.
- Finding special tokens and merging text in the tokenizer is faster.

### Memory on a Mac

- konyok no longer refuses a model because macOS holds a lot of file cache, for example right after a big build. All file cache now counts as available.
- With a fixed number of `slots` on Metal the size estimate now knows `n_ctx`. A context that cannot fit is refused before the load, and `mem_estimate_mib` is no longer needed for it. With automatic slots nothing changes.
- A model that turns out larger than the estimate is no longer counted twice after the load.

### Added

- Long chats can go on after a restart. With `prompt_cache_disk = true` and a `prompt_cache_dir` in `[model.options.extra]`, models with their own Metal kernels such as Qwen4 keep the read chats on disk. It is off by default. The recipe is in `docs/cookbook.md`.
- Dory 2.0 (4B): NVIDIA's file loads and answers.
- Tool calls for the Qwen3 models whose chat template writes them as JSON in `tool_call` tags. konyok picks the parser from the template.
- The API key also works in the `x-api-key` header.
- `~` works in the paths of the server config.
- At the start konyok says which GPU kernel it does not use after a crash, why, and how to try it again.

### Changed

- Unknown keys in `[model.options]` stop the start. Before, a typo was ignored.
- `n_ctx` in `[server.scheduler]` now also counts for Qwen4, Qwen3.8-Flash-Next, DeepSeek-V4.1 and Hy4. Before, they stayed at 4,096 tokens.
- `n_slots` without an effect on a model gives a warning.
- `--bind` together with a `[[listener]]` in the config stops the start. Before, `--bind` was ignored.
- `/v1/embeddings` refuses token numbers the model does not know.
- The header for the priority of a request is now `x-konyok-priority`. The old name still works.

### Fixed

- Prompts on Macs with matrix units (M5) no longer turn into nonsense with 2-bit files that are not purely ternary, or with the setting `half`.
- Tool calls were lost when the answer mentioned the opening tag in its text.
- In exact mode the answers have the same bits above 8 requests too, on the general executor.
- Stopping konyok while it tests its kernels no longer marks a good kernel as broken.
- Windows: the model file no longer counts as used memory.
- CUDA and Vulkan: a converted weight no longer stays in system memory after it is on the card.

## [0.1.0] - 2026-12-27

This is the first public release. It is for Macs with Apple silicon and macOS 15 or newer. You can install a ready-made build or build it yourself. Vulkan, CUDA and Windows are still work in progress.

- At 64 requests at once Qwen4-35B-A3B writes 1,036 tokens per second on an M5 Ultra, and llama.cpp 1.2.0 writes 492 at its best. All numbers are in `docs/benchmarks.md`.
- We need more memory than llama.cpp. In our test it was 33.0 GB against 27.4 GB with 8 slots.
- MTP drafts are on by default. With 20 or more requests at once we then miss our own accuracy target in one of four checks. The largest KL divergence is 2.34, for llama.cpp 0.9.0 it is 1.94 and 1.52. You only get there with more than the default number of slots.

The rest of this section is for people who used an earlier development build.

### Added

- `konyok serve <MODEL>...` needs no config file: it takes a reference such as `hf:Qwen/Qwen3-0.6B-GGUF:Q8_0` or a local file, downloads what is missing, runs on the GPU if there is one (`--device` picks another device) and prints the address, the name of the model, its context length (`--ctx` sets it) and a `curl` line to try. On the CPU it says that this is slow. `--config` works as before.
- A stop for answers that go round in circles with tool calls. At 16 calls that repeat an earlier one (`[server] max_repeated_calls`), if they are at least half of all calls, the answer ends with an error that says so. After 64 calls (`max_calls`) it ends normally, its calls are kept and the choice has the `stop_reason` `max_calls`. `0` turns a limit off.
- `konyok serve` keeps the results of its kernel tuning in `~/.cache/konyok/tune` instead of testing the GPU kernels again at every start. On an M5 Ultra, the first start of Qwen3.5 4B takes about 40 seconds and every later one 5. It tests again after an update of konyok or macOS. Kernels whose test another program disturbed are tested once more at the next start. `KONYOK_TUNE_CACHE=0` or `cache = "0"` in `[engine.tune]` turns this off. With a model on the command line the test runs right after loading, and a line in the terminal says when the model is ready.
- The prompt cache with several slots also serves a prompt that only starts like an earlier one, such as one with an edited last message or another chat with the same system prompt. It goes on from a copy of the common beginning, from `prompt_cache_min_tokens` (1024) on. Before, such a prompt was read again in full.
- Metal: a decode call holds up to 64 requests (32 before).
- `[server.limits]`: connections per listener, time for headers and bodies, memory of all request bodies with their JSON trees, inference requests at a time, tokens per answer. Requests over a limit get 408, 413 or 503. The size of an image is checked before it is decoded (`SECURITY.md`).
- Drafts from the model's MTP head for several requests at once on Metal, with calls of up to 120 rows: requests share the free rows of a call as long as their drafts pay for their time. A slow first call no longer turns drafts off for long. On by default for a model with a head, but not for models, servers and requests with exact products (`fast = false`, `numerics = "exact"`), which draft only with `mtp = true` or another switch. `mtp = false` for a model or `mode = "off"` in `[engine.spec]` turns it off (`docs/scheduler.md`).
- Fast mode, on by default: decode calls of 24 or more rows (one per request and one per draft) on Metal with matrix units multiply in half precision (the weights of the experts from 40 on). The text of a request can then depend on how many requests run at the same time. `"fast": false` in a request, `fast = false` for a model or `numerics = "exact"` for the server turn it off. Servers with fewer than 24 slots are not affected, with drafts those with fewer than 12.

### Changed

- An answer that reaches its token limit has the `finish_reason` `length` also when it holds tool calls, as in llama.cpp (before: `tool_calls`). A client may then drop every call of that answer, finished ones included; opencode does.
- With `tool_choice` `auto` the model may end an answer inside an open tool call. A cut call has its name and, as `arguments`, a sentence that is not JSON, so that no client runs it; before, its text was sent as content.
- `konyok serve` uses the `[engine]` table of its config file; until now only `[engine.spec]` had an effect. The environment wins over the file, the command line over both. An unknown key or a wrong value stops the start.
- `[metal] precision` also sets `numerics`, and `KONYOK_QGEMM_TOPS` now wins over `[metal] prefill_gemm` and `precision`. `--spec` and `KONYOK__SPEC__*` reach the server's n-gram drafts.
- Metal: a model file whose expert weights `ffn_gate` and `ffn_up` have different formats in a layer is refused when it is loaded; Qwen4 and DeepSeek V4.1 read such a layer wrongly before. F16 weights of Qwen4, and F16 or BF16 expert weights, are refused at load with the name of the tensor instead of at the first request.
- `/status` shows under `route` which executor runs a model. When a Metal model runs on the slower general executor, the log and `/status` say why.
- **`konyok serve` refuses to start when a listener that is not on a loopback address does not authenticate its clients.** Set `bearer_file` or a client CA, or write `insecure_open = "api"` (`"all"`: the admin routes too) in its `[[listener]]` table. Localhost needs no key, as before.
- Metal: Qwen4, DeepSeek V4.1 and Hy4 refuse to load with `--prefill-gemm hilo` (`exact`), `half-big` or `off`, also when an environment variable or `[metal]` sets it (`precision = "exact"` too). The setting never had an effect on them: their prompts are computed in half precision. Exact decoding is `numerics = "exact"`.
- The admin routes (`/admin/...`, `/unload`, `/api/models/unload...`, `/upstream/...`) answer 403 on such a listener unless the client has a key from `admin_bearer_file` or the listener has `insecure_open = "all"`.
- An error 500 carries a number instead of the internal text; the server log has the text under that number.
- `mode = "off"` in `[engine.spec]`, `KONYOK__SPEC__MODE=off` or `--spec mode=off` also stops the drafts of models that keep their sequences on the device, and a head that is not used is not loaded. `/status` shows per model what it drafts from as `device_drafts` (`docs/scheduler.md`).
- `/status` shows the engine config in effect under `engine_config`; `konyok config show --config` prints the same values with their sources.

### Fixed

- Windows: kernels run. The linker had dropped the table of their types, so the released `konyok.exe` found the GPU and then panicked at the first kernel. `konyok plugins` now fails in such a binary.

### Known limits

- Tool calls work only with models whose chat template uses the format of Qwen3-Coder, DeepSeek-V4.1 or Hy4. For any other model, the small Qwen3 of the README among them, a request with `tools` gets HTTP 501.
- Pictures are experimental. Qwen4 and DeepSeek-V4.1 take none on a Mac. Gemma 4 26B-A4B and Qwen3.8-27B were checked with four pictures each; Bonsai has not been checked.
- While a new prompt is read, the other requests slow down more than with llama.cpp.
- Tool calls in fast mode were compared with exact mode for 24 to 32 requests at once (Qwen4 35B-A3B, 64 tasks, #957): 4 calls differ, all in wording only; none has another tool, is invalid or changes its meaning. llama.cpp's batch differs from llama.cpp alone in 4 calls as well. For 40 requests and more, where the weights of the experts are rounded too, this has not been checked yet (#3398). Servers with 24 or more slots, or 12 with drafts, can keep decode calls exact with `numerics = "exact"` in `[engine]`.
- "Exact" concerns the products of decode calls. On Metal prompts are rounded in every mode, except in the products with F16 and BF16 weights.
