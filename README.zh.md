<!-- Translation of README.md 8d8bcd403df5 -->
<img src="assets/logo.svg" width="112" alt="konyok 标志">

# konyok

[English](README.md) · [Русский](README.ru.md) · 简体中文 · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Čeština](README.cs.md)

用 Rust 写的本地 LLM 引擎，为 Mac 而做。

**[下载 Mac 版](https://github.com/oy-ai/konyok/releases/latest)**（或[直接下载文件](https://github.com/oy-ai/konyok/releases/latest/download/konyok-macos-arm64.tar.gz)）

<!-- bench:top -->
**64 个请求并发时，速度是 llama.cpp 1.2.0 的两倍多：每秒 1,036 个 token，对方是 492，用的是一台 Mac Studio。**

只算生成、不计提示词时间：1,535 对 624。这是 64 个请求加在一起的速度。单个请求是 172，只算生成是 180。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench/many-requests-dark.svg">
  <img src="assets/bench/many-requests-light.svg" width="640" alt="每秒回答 token 数，含处理提示词的时间，并发请求数为 1、8、16、32 和 64。konyok，开启 MTP（默认）：172、422、583、840、1,036。konyok，不开 MTP：131、433、497、694、953。llama.cpp，开启 MTP：118、359、260、386、478。llama.cpp，不开 MTP（默认）：93、369、482、313、455。">
</picture>

| 并发请求数 | konyok | llama.cpp 1.2.0 |
|---|---:|---:|
| 1 | 172 | 118 |
| 8 | 422 | 369 |
| 16 | 583 | 482 |
| 32¹ | 840 | 386 |
| 64¹ | 1,036 | 492 |

模型是 Qwen4-35B-A3B（UD-Q4_K_XL），机器是 M5 Ultra，单位是每秒 token 数，含处理提示词的时间。两个服务器都开了足够的 slot，其余都是 konyok 的默认设置。konyok 取预热后的那一轮，llama.cpp 取最好的一轮，不论是否开启 MTP。64 个请求时，llama.cpp 开启自带草稿（每步 1 个）并关闭提示词缓存（`--cache-ram 0`），总计达到 492，只算生成达到 624。图中没有这一轮。

¹ 从 20 个请求开始，四项检查中有一项达不到我们自己的精度目标。[原因和避免方法](docs/benchmarks.md#accuracy)。默认最多 8 个 slot，只有调高这个上限才会遇到。
<!-- /bench:top -->

我们并不是处处都更快。小型稠密模型和 Vulkan 目前比 llama.cpp 慢，CUDA 基本还不能用，占用的内存也更多。我们的数据来自 M5 Ultra。在 M1 到 M4 的 Mac 上，llama.cpp 目前可能更快，上下文很长时尤其如此。[全部数据](docs/benchmarks.md)

## 试一试

需要一台搭载 Apple 芯片的 Mac，macOS 15 或更高版本。

```sh
curl -fsSL https://oy-ai.dev/install.sh | sh
~/.local/bin/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

脚本会检查签名，安装到你的个人文件夹，从不要求 `sudo`。第二条命令会下载模型、自动选择 GPU，并监听 `127.0.0.1:8080`。在另一个终端里问它点什么：

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
  "stream": false
}'
```

这个 0.6 GB 的模型只用来确认能跑起来。真正干活请用 `hf:unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL`（21 GB）。想用自己的设置，可以从 [`examples/serve.toml`](examples/serve.toml) 改起。

想自己构建，请先安装 Rust 和 Xcode 命令行工具，克隆本仓库，然后在仓库目录里运行：

```sh
cargo build --release -p konyok --features metal-native
./target/release/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

[实用教程](docs/cookbook.md)：接入你的编程工具、设置密码、从其他设备访问、设置限制。

## 功能

- 兼容 OpenAI 的服务器：聊天、completions、embeddings、流式输出和 JSON schema。
- 多请求并发，带提示词缓存。
- MTP 草稿：模型支持时，在 Metal 上默认开启。
- 从 Hugging Face、Ollama 或 URL 下载模型，支持 GGUF 和 safetensors。
- LoRA 微调。
- 模型、格式和采样器都是插件。新架构从一个 YAML 文件开始。

可运行 Qwen4、Qwen3.x、Gemma 4、Bonsai 和 Dory。DeepSeek-V4.1 和 Hy4 仍是实验性的。[哪些测过，哪些没有](docs/models.md)

## 须知

- 项目还很早期，命令行参数和配置项以后会变。
- 目前只支持搭载 Apple 芯片的 macOS 设备。Vulkan、CUDA 和 Windows 正在开发。[Windows 和 Linux 版本](https://github.com/oy-ai/konyok/releases/latest)目前是实验性的。
- 不是所有模型都能用工具调用，比如 Gemma 4 就不行。
- 图片输入是实验性的。
- GitHub 的 CI 跑不了我们的 GPU 测试，我们在自己的 Mac 上跑。

[完整的限制列表](docs/limits.md)

## 为什么做

konyok 是我们从 2026 年 10 月开始做的业余项目，不为赚钱，就图好玩。

欢迎提交 bug 报告和其他机器上的测试结果，成绩差的也要。[如何参与](CONTRIBUTING.md)

## 许可证

Copyright 2026 Andrei Iashchak and oy-ai contributors.

konyok 采用 [Apache License 2.0](LICENSE)。部分代码移植自 llama.cpp，底层基于 [CubeCL](https://github.com/tracel-ai/cubecl) 和 [burn](https://github.com/tracel-ai/burn)。详情见 [NOTICE](NOTICE)。如果你发布基于 konyok 的产品，请保留这个文件。名称和标志有[单独的规则](TRADEMARKS.md)。
