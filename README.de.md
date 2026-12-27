<!-- Translation of README.md be416d95f3d8 -->
<img src="assets/logo.svg" width="112" alt="Logo von konyok">

# konyok

[English](README.md) · [Русский](README.ru.md) · [简体中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · Deutsch · [Čeština](README.cs.md)

Eine lokale LLM-Engine in Rust. Gebaut für Macs.

**[Download für Mac](https://github.com/oy-ai/konyok/releases/latest)** (oder [direkt die Datei](https://github.com/oy-ai/konyok/releases/latest/download/konyok-macos-arm64.tar.gz))

<!-- bench:top -->
**Mehr als doppelt so schnell wie llama.cpp 1.2.0 bei 64 gleichzeitigen Anfragen. 1.036 Tokens pro Sekunde gegen 492, auf einem Mac Studio.**

Nur die Generierung, ohne die Zeit für den Prompt: 1.535 gegen 624. Das sind alle 64 Anfragen zusammen. Eine einzelne Anfrage bekommt 172, bei der Generierung allein 180.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench/many-requests-dark.svg">
  <img src="assets/bench/many-requests-light.svg" width="640" alt="Antwort-Tokens pro Sekunde, inklusive der Zeit für den Prompt, bei 1, 8, 16, 32 und 64 gleichzeitigen Anfragen. konyok, mit MTP (Standard): 172, 422, 583, 840, 1.036. konyok, ohne MTP: 131, 433, 497, 694, 953. llama.cpp, mit MTP: 118, 359, 260, 386, 478. llama.cpp, ohne MTP (Standard): 93, 369, 482, 313, 455.">
</picture>

| Anfragen gleichzeitig | konyok | llama.cpp 1.2.0 |
|---|---:|---:|
| 1 | 172 | 118 |
| 8 | 422 | 369 |
| 16 | 583 | 482 |
| 32¹ | 840 | 386 |
| 64¹ | 1.036 | 492 |

Qwen4-35B-A3B (UD-Q4_K_XL) auf einem M5 Ultra, in Tokens pro Sekunde inklusive der Zeit für den Prompt. Beide Server liefen mit genug Slots, alles andere ist der Standard von konyok. Bei konyok zählt der Durchgang nach dem Aufwärmen, bei llama.cpp der beste, mit oder ohne MTP. Bei 64 Anfragen, mit eigenen Entwürfen (1 pro Schritt) und ohne Prompt-Cache (`--cache-ram 0`), kam llama.cpp auf insgesamt 492 und bei der Generierung allein auf 624. Dieser Durchgang fehlt im Diagramm.

¹ Ab 20 Anfragen verfehlen wir in einer von vier Prüfungen unser eigenes Genauigkeitsziel. [Warum, und wie man es vermeidet](docs/benchmarks.md#accuracy). So weit kommt man nur, wenn man das Standardlimit von höchstens 8 Slots anhebt.
<!-- /bench:top -->

Wir sind nicht überall schneller. Kleine dichte Modelle und Vulkan laufen heute langsamer als in llama.cpp, CUDA funktioniert kaum, und wir brauchen mehr Speicher. Unsere Zahlen stammen von einem M5 Ultra. Auf Macs mit M1 bis M4 kann llama.cpp derzeit schneller sein, vor allem bei langem Kontext. [Alle Zahlen](docs/benchmarks.md)

## Ausprobieren

Man braucht einen Mac mit Apple Silicon und macOS 15 oder neuer.

```sh
curl -fsSL https://oy-ai.dev/install.sh | sh
~/.local/bin/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

Das Skript prüft die Signatur, installiert in den eigenen Benutzerordner und fragt nie nach `sudo`. Der zweite Befehl lädt das Modell herunter, sucht sich die GPU und lauscht auf `127.0.0.1:8080`. In einem zweiten Terminal kann man dann etwas fragen:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
  "stream": false
}'
```

Dieses Modell mit 0,6 GB zeigt nur, dass alles läuft. Für echte Arbeit nimmt man `hf:unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL` (21 GB). Wer eigene Einstellungen will, fängt mit [`examples/serve.toml`](examples/serve.toml) an.

Zum Selberbauen braucht man Rust und die Kommandozeilentools von Xcode. Dann das Repository klonen und in seinem Ordner ausführen:

```sh
cargo build --release -p konyok --features metal-native
./target/release/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

[Rezepte](docs/cookbook.md): das eigene Coding-Tool anbinden, ein Passwort setzen, von anderen Geräten zugreifen, Limits setzen.

## Was es kann

- OpenAI-kompatibler Server mit Chat, Completions, Embeddings, Streaming und JSON Schema.
- Viele Anfragen gleichzeitig, mit Prompt-Cache.
- MTP-Entwürfe, auf Metal standardmäßig an, wenn das Modell sie mitbringt.
- Lädt Modelle von Hugging Face, Ollama oder einer URL. Liest GGUF und safetensors.
- Finetuning mit LoRA.
- Modelle, Formate und Sampler sind Plugins. Eine neue Architektur beginnt als YAML-Datei.

Es laufen Qwen4, Qwen3.x, Gemma 4, Bonsai und Dory. DeepSeek-V4.1 und Hy4 sind noch experimentell. [Was getestet ist und was nicht](docs/models.md)

## Gut zu wissen

- Das Projekt ist jung. Flags und Konfigurationsschlüssel werden sich noch ändern.
- Unterstützt wird nur macOS auf Apple Silicon. Vulkan, CUDA und Windows sind in Arbeit. [Die fertigen Programme für Windows und Linux](https://github.com/oy-ai/konyok/releases/latest) sind experimentell.
- Tool Calls gehen nur mit manchen Modellen, das kleine von oben gehört nicht dazu.
- Bilder sind experimentell.
- Die CI von GitHub kann unsere GPU-Tests nicht ausführen. Sie laufen auf unseren eigenen Macs.

[Alle Einschränkungen](docs/limits.md)

## Warum

Wir haben konyok im Oktober 2026 als Freizeitprojekt angefangen. Geld verdienen wir damit nicht, es macht einfach Spaß.

Fehlerberichte und Messwerte von anderen Rechnern sind sehr willkommen, auch schlechte. [So kann man mitmachen](CONTRIBUTING.md)

## Lizenz

Copyright 2026 Andrei Iashchak and oy-ai contributors.

konyok steht unter der [Apache License 2.0](LICENSE). Teile sind aus llama.cpp portiert, die Grundlage sind [CubeCL](https://github.com/tracel-ai/cubecl) und [burn](https://github.com/tracel-ai/burn). Einzelheiten stehen in [NOTICE](NOTICE). Wer etwas auf Basis von konyok veröffentlicht, sollte diese Datei bitte beilegen. Für Name und Logo gelten [eigene Regeln](TRADEMARKS.md).
