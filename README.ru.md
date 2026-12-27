<!-- Translation of README.md be416d95f3d8 -->
<img src="assets/logo.svg" width="112" alt="Логотип konyok">

# konyok

[English](README.md) · Русский · [简体中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Čeština](README.cs.md)

Локальный движок для LLM на Rust. Сделан для маков.

**[Скачать для Mac](https://github.com/oy-ai/konyok/releases/latest)** (или [сразу файл](https://github.com/oy-ai/konyok/releases/latest/download/konyok-macos-arm64.tar.gz))

<!-- bench:top -->
**Больше чем вдвое быстрее llama.cpp 1.2.0 на 64 запросах одновременно. 1 036 токенов в секунду против 492, на одном Mac Studio.**

Только генерация, без времени на промпт: 1 535 против 624. Это все 64 запроса вместе. Один запрос получает 172, а если считать только генерацию, то 180.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench/many-requests-dark.svg">
  <img src="assets/bench/many-requests-light.svg" width="640" alt="Токены ответа в секунду с учётом времени на промпт, на 1, 8, 16, 32 и 64 запросах одновременно. konyok, с MTP (по умолчанию): 172, 422, 583, 840, 1 036. konyok, без MTP: 131, 433, 497, 694, 953. llama.cpp, с MTP: 118, 359, 260, 386, 478. llama.cpp, без MTP (по умолчанию): 93, 369, 482, 313, 455.">
</picture>

| запросов сразу | konyok | llama.cpp 1.2.0 |
|---|---:|---:|
| 1 | 172 | 118 |
| 8 | 422 | 369 |
| 16 | 583 | 482 |
| 32¹ | 840 | 386 |
| 64¹ | 1 036 | 492 |

Qwen4-35B-A3B (UD-Q4_K_XL) на M5 Ultra, токены в секунду с учётом времени на промпт. Обоим серверам дали достаточно слотов, остальное у konyok по умолчанию. У konyok считаем прогон после прогрева, у llama.cpp лучший из прогонов, с MTP или без. На 64 запросах, со своими черновиками (по 1 за шаг) и без кеша промптов (`--cache-ram 0`), llama.cpp дошёл до 492 суммарно и до 624 на одной генерации. На графике этого прогона нет.

¹ Начиная с 20 запросов мы не укладываемся в собственную норму точности в одной проверке из четырёх. [Почему и как этого избежать](docs/benchmarks.md#accuracy). Так бывает, только если поднять лимит слотов: по умолчанию их не больше 8.
<!-- /bench:top -->

Мы быстрее не везде. Небольшие плотные модели и Vulkan пока медленнее, чем в llama.cpp, CUDA почти не работает, а памяти мы занимаем больше. Наши цифры получены на M5 Ultra. На маках с M1–M4 llama.cpp сейчас может быть быстрее, особенно на длинном контексте. [Все цифры](docs/benchmarks.md)

## Как попробовать

Нужен мак с Apple silicon и macOS 15 или новее.

```sh
curl -fsSL https://oy-ai.dev/install.sh | sh
~/.local/bin/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

Скрипт проверяет подпись, ставит всё в домашнюю папку и не просит `sudo`. Вторая команда скачает модель, сама выберет GPU и поднимет сервер на `127.0.0.1:8080`. Спросите что-нибудь из второго терминала:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
  "stream": false
}'
```

Эта модель на 0,6 ГБ нужна только чтобы убедиться, что всё запускается. Для настоящей работы берите `hf:unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL` (21 ГБ). Если нужны свои настройки, начните с [`examples/serve.toml`](examples/serve.toml).

Чтобы собрать самому, поставьте Rust и инструменты командной строки Xcode, склонируйте репозиторий и выполните в его папке:

```sh
cargo build --release -p konyok --features metal-native
./target/release/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

[Рецепты](docs/cookbook.md): подключить свой инструмент для кода, поставить пароль, зайти с других устройств, ограничить ресурсы.

## Что умеет

- Сервер, совместимый с OpenAI: чат, completions, эмбеддинги, стриминг и JSON schema.
- Много запросов одновременно, с кешем промптов.
- Черновики через MTP. На Metal включены по умолчанию, если модель их умеет.
- Скачивает модели с Hugging Face, из Ollama или по ссылке. Читает GGUF и safetensors.
- Файнтюнинг через LoRA.
- Модели, форматы и сэмплеры сделаны плагинами. Новая архитектура начинается с YAML-файла.

Работают Qwen4, Qwen3.x, Gemma 4, Bonsai и Dory. DeepSeek-V4.1 и Hy4 пока экспериментальные. [Что проверено, а что нет](docs/models.md)

## Что стоит знать

- Проект молодой. Флаги и ключи конфига ещё поменяются.
- Поддерживается только macOS на Apple silicon. Vulkan, CUDA и Windows в работе. [Сборки для Windows и Linux](https://github.com/oy-ai/konyok/releases/latest) экспериментальные.
- Вызов инструментов работает не со всеми моделями, и маленькая модель из примера выше его не умеет.
- Картинки пока экспериментальные.
- CI на GitHub не может гонять наши тесты на GPU. Мы запускаем их на своих маках.

[Полный список ограничений](docs/limits.md)

## Зачем

Мы начали konyok в октябре 2026 года как хобби. Денег на нём не зарабатываем, нам просто интересно.

Присылайте баги и замеры со своих машин, плохие тоже. [Как помочь проекту](CONTRIBUTING.md)

## Лицензия

Copyright 2026 Andrei Iashchak and oy-ai contributors.

konyok распространяется под [Apache License 2.0](LICENSE). Часть кода портирована из llama.cpp, а в основе лежат [CubeCL](https://github.com/tracel-ai/cubecl) и [burn](https://github.com/tracel-ai/burn). Подробности в [NOTICE](NOTICE). Если выпускаете что-то на базе konyok, сохраните этот файл. Для имени и логотипа есть [отдельные правила](TRADEMARKS.md).
