<!-- Translation of README.md be416d95f3d8 -->
<img src="assets/logo.svg" width="112" alt="Logo de konyok">

# konyok

[English](README.md) · [Русский](README.ru.md) · [简体中文](README.zh.md) · Español · [Français](README.fr.md) · [Deutsch](README.de.md) · [Čeština](README.cs.md)

Un motor local de LLM en Rust. Hecho para Mac.

**[Descargar para Mac](https://github.com/oy-ai/konyok/releases/latest)** (o [directamente el archivo](https://github.com/oy-ai/konyok/releases/latest/download/konyok-macos-arm64.tar.gz))

<!-- bench:top -->
**Más del doble de rápido que llama.cpp 1.2.0 con 64 peticiones a la vez. 1 036 tokens por segundo frente a 492, en un solo Mac Studio.**

Solo generación, sin el tiempo del prompt: 1 535 frente a 624. Es la suma de las 64 peticiones. Una petición sola recibe 172, o 180 si solo cuenta la generación.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench/many-requests-dark.svg">
  <img src="assets/bench/many-requests-light.svg" width="640" alt="Tokens de respuesta por segundo, con el tiempo del prompt incluido, con 1, 8, 16, 32 y 64 peticiones a la vez. konyok, con MTP (por defecto): 172, 422, 583, 840, 1 036. konyok, sin MTP: 131, 433, 497, 694, 953. llama.cpp, con MTP: 118, 359, 260, 386, 478. llama.cpp, sin MTP (por defecto): 93, 369, 482, 313, 455.">
</picture>

| peticiones a la vez | konyok | llama.cpp 1.2.0 |
|---|---:|---:|
| 1 | 172 | 118 |
| 8 | 422 | 369 |
| 16 | 583 | 482 |
| 32¹ | 840 | 386 |
| 64¹ | 1 036 | 492 |

Qwen4-35B-A3B (UD-Q4_K_XL) en un M5 Ultra, en tokens por segundo con el tiempo del prompt incluido. Los dos servidores tenían slots de sobra; lo demás es la configuración por defecto de konyok. De konyok contamos la ronda posterior al calentamiento; de llama.cpp, la mejor, con o sin MTP. Con 64 peticiones, sus propios borradores (1 por paso) y sin caché de prompts (`--cache-ram 0`), llama.cpp llegó a 492 en total y a 624 solo en generación. Esa ronda no sale en el gráfico.

¹ A partir de 20 peticiones no cumplimos nuestro propio objetivo de precisión en una de cuatro pruebas. [Por qué, y cómo evitarlo](docs/benchmarks.md#accuracy). Solo se llega ahí subiendo el límite por defecto, que es de 8 slots como máximo.
<!-- /bench:top -->

No somos más rápidos en todo. Los modelos densos pequeños y Vulkan van hoy más lentos que en llama.cpp, CUDA apenas funciona y gastamos más memoria. Nuestras cifras son de un M5 Ultra. En los Mac con M1 a M4, llama.cpp puede ser hoy más rápido, sobre todo con contextos largos. [Todas las cifras](docs/benchmarks.md)

## Pruébalo

Hace falta un Mac con Apple silicon y macOS 15 o posterior.

```sh
curl -fsSL https://oy-ai.dev/install.sh | sh
~/.local/bin/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

El script comprueba la firma, instala todo en tu carpeta personal y nunca pide `sudo`. El segundo comando descarga el modelo, elige la GPU y escucha en `127.0.0.1:8080`. Pregúntale algo desde otra terminal:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
  "stream": false
}'
```

Este modelo de 0,6 GB solo sirve para ver que todo arranca. Para trabajar de verdad, usa `hf:unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL` (21 GB). Si quieres tu propia configuración, parte de [`examples/serve.toml`](examples/serve.toml).

Para compilarlo tú mismo, instala Rust y las herramientas de línea de comandos de Xcode, clona este repositorio y ejecuta en su carpeta:

```sh
cargo build --release -p konyok --features metal-native
./target/release/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

[Recetas](docs/cookbook.md): conectar tu herramienta de programación, poner una contraseña, usarlo desde otros dispositivos, fijar límites.

## Qué hace

- Servidor compatible con OpenAI: chat, completions, embeddings, streaming y JSON schema.
- Muchas peticiones a la vez, con caché de prompts.
- Borradores MTP, activados por defecto en Metal si el modelo los trae.
- Descarga modelos de Hugging Face, de Ollama o de una URL. Lee GGUF y safetensors.
- Fine-tuning con LoRA.
- Los modelos, los formatos y los samplers son plugins. Una arquitectura nueva empieza con un archivo YAML.

Funcionan Qwen4, Qwen3.x, Gemma 4, Bonsai y Dory. DeepSeek-V4.1 y Hy4 todavía son experimentales. [Qué está probado y qué no](docs/models.md)

## Conviene saber

- El proyecto es joven. Las opciones y las claves de configuración van a cambiar.
- Solo es compatible con macOS en Apple silicon. Vulkan, CUDA y Windows están en desarrollo. [Las versiones para Windows y Linux](https://github.com/oy-ai/konyok/releases/latest) son experimentales.
- Las llamadas a herramientas funcionan solo con algunos modelos, y el pequeño de arriba no es uno de ellos.
- Las imágenes son experimentales.
- La CI de GitHub no puede ejecutar nuestras pruebas de GPU. Las pasamos en nuestros propios Mac.

[La lista completa de límites](docs/limits.md)

## Por qué

Empezamos konyok en octubre de 2026 en nuestro tiempo libre. Sin ánimo de lucro, por gusto.

Los informes de errores y las mediciones en otras máquinas son muy bienvenidos, también los malos resultados. [Cómo colaborar](CONTRIBUTING.md)

## Licencia

Copyright 2026 Andrei Iashchak and oy-ai contributors.

konyok tiene licencia [Apache License 2.0](LICENSE). Hay partes portadas de llama.cpp, y se apoya en [CubeCL](https://github.com/tracel-ai/cubecl) y [burn](https://github.com/tracel-ai/burn). Los detalles están en [NOTICE](NOTICE). Si publicas algo basado en konyok, conserva ese archivo. El nombre y el logo tienen [sus propias reglas](TRADEMARKS.md).
