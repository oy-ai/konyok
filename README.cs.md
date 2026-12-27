<!-- Translation of README.md be416d95f3d8 -->
<img src="assets/logo.svg" width="112" alt="Logo konyok">

# konyok

[English](README.md) · [Русский](README.ru.md) · [简体中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · Čeština

Lokální engine pro LLM v Rustu. Udělaný pro Macy.

**[Stáhnout pro Mac](https://github.com/oy-ai/konyok/releases/latest)** (nebo [rovnou soubor](https://github.com/oy-ai/konyok/releases/latest/download/konyok-macos-arm64.tar.gz))

<!-- bench:top -->
**Víc než dvakrát tak rychlý jako llama.cpp 1.2.0 při 64 požadavcích najednou. 1 036 tokenů za sekundu proti 492, na jednom Macu Studio.**

Samotné generování, bez času na prompt: 1 535 proti 624. To je všech 64 požadavků dohromady. Jeden požadavek sám dostane 172, při samotném generování 180.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench/many-requests-dark.svg">
  <img src="assets/bench/many-requests-light.svg" width="640" alt="Tokeny odpovědí za sekundu včetně času na prompt, při 1, 8, 16, 32 a 64 požadavcích najednou. konyok, s MTP (výchozí): 172, 422, 583, 840, 1 036. konyok, bez MTP: 131, 433, 497, 694, 953. llama.cpp, s MTP: 118, 359, 260, 386, 478. llama.cpp, bez MTP (výchozí): 93, 369, 482, 313, 455.">
</picture>

| požadavků najednou | konyok | llama.cpp 1.2.0 |
|---|---:|---:|
| 1 | 172 | 118 |
| 8 | 422 | 369 |
| 16 | 583 | 482 |
| 32¹ | 840 | 386 |
| 64¹ | 1 036 | 492 |

Qwen4-35B-A3B (UD-Q4_K_XL) na M5 Ultra, v tokenech za sekundu včetně času na prompt. Oba servery měly dost slotů, všechno ostatní je výchozí nastavení konyok. U konyok počítáme běh po zahřátí, u llama.cpp ten nejlepší, s MTP nebo bez. Při 64 požadavcích, s vlastními návrhy tokenů (1 na krok) a bez cache promptů (`--cache-ram 0`), se llama.cpp dostal celkem na 492 a při samotném generování na 624. Tento běh v grafu není.

¹ Od 20 požadavků nesplníme v jedné ze čtyř kontrol vlastní cíl přesnosti. [Proč a jak se tomu vyhnout](docs/benchmarks.md#accuracy). Stane se to, jen když zvýšíte výchozí limit nejvýš 8 slotů.
<!-- /bench:top -->

Nejsme rychlejší všude. Malé husté modely a Vulkan jsou dnes pomalejší než v llama.cpp, CUDA sotva funguje a zabereme víc paměti. Naše čísla jsou z M5 Ultra. Na Macích s M1 až M4 může být llama.cpp zatím rychlejší, hlavně s dlouhým kontextem. [Všechna čísla](docs/benchmarks.md)

## Vyzkoušejte

Potřebujete Mac s Apple silicon a macOS 15 nebo novější.

```sh
curl -fsSL https://oy-ai.dev/install.sh | sh
~/.local/bin/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

Skript ověří podpis, nainstaluje všechno do vaší domovské složky a nikdy nechce `sudo`. Druhý příkaz stáhne model, sám vybere GPU a poslouchá na `127.0.0.1:8080`. Z druhého terminálu se ho na něco zeptejte:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
  "stream": false
}'
```

Tenhle model s 0,6 GB jen ukáže, že všechno běží. Na opravdovou práci vezměte `hf:unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL` (21 GB). Pokud chcete vlastní nastavení, začněte od [`examples/serve.toml`](examples/serve.toml).

Pokud si ho chcete sestavit sami, nainstalujte Rust a nástroje příkazové řádky Xcode, naklonujte tento repozitář a v jeho složce spusťte:

```sh
cargo build --release -p konyok --features metal-native
./target/release/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

[Recepty](docs/cookbook.md): připojit nástroj na programování, nastavit heslo, používat ho z jiných zařízení, nastavit limity.

## Co umí

- Server kompatibilní s OpenAI: chat, completions, embeddingy, streaming a JSON schema.
- Mnoho požadavků najednou, s cache promptů.
- Návrhy tokenů přes MTP, na Metalu ve výchozím stavu zapnuté, pokud je model umí.
- Stahuje modely z Hugging Face, z Ollamy nebo z URL. Čte GGUF a safetensors.
- Fine-tuning přes LoRA.
- Modely, formáty a samplery jsou pluginy. Nová architektura začíná YAML souborem.

Běží Qwen4, Qwen3.x, Gemma 4, Bonsai a Dory. DeepSeek-V4.1 a Hy4 jsou zatím experimentální. [Co je otestované a co ne](docs/models.md)

## Co je dobré vědět

- Projekt je mladý. Přepínače a klíče v konfiguraci se ještě budou měnit.
- Podporujeme jen macOS na Apple silicon. Na Vulkanu, CUDA a Windows pracujeme. [Sestavení pro Windows a Linux](https://github.com/oy-ai/konyok/releases/latest) jsou experimentální.
- Volání nástrojů funguje jen s některými modely a ten malý z příkladu výše mezi ně nepatří.
- Obrázky jsou experimentální.
- CI na GitHubu neumí spustit naše testy na GPU. Pouštíme je na vlastních Macích.

[Úplný seznam omezení](docs/limits.md)

## Proč

S konyok jsme začali v říjnu 2026 ve volném čase. Nevyděláváme na něm, prostě nás to baví.

Hlášení chyb a měření z jiných počítačů moc uvítáme, i ta špatná. [Jak přispět](CONTRIBUTING.md)

## Licence

Copyright 2026 Andrei Iashchak and oy-ai contributors.

konyok je pod [Apache License 2.0](LICENSE). Část kódu je portovaná z llama.cpp a stojí na [CubeCL](https://github.com/tracel-ai/cubecl) a [burn](https://github.com/tracel-ai/burn). Podrobnosti jsou v [NOTICE](NOTICE). Pokud vydáte něco postaveného na konyok, tento soubor prosím zachovejte. Jméno a logo mají [vlastní pravidla](TRADEMARKS.md).
