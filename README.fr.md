<!-- Translation of README.md be416d95f3d8 -->
<img src="assets/logo.svg" width="112" alt="Logo de konyok">

# konyok

[English](README.md) · [Русский](README.ru.md) · [简体中文](README.zh.md) · [Español](README.es.md) · Français · [Deutsch](README.de.md) · [Čeština](README.cs.md)

Un moteur LLM local en Rust. Conçu pour les Mac.

**[Télécharger pour Mac](https://github.com/oy-ai/konyok/releases/latest)** (ou [directement le fichier](https://github.com/oy-ai/konyok/releases/latest/download/konyok-macos-arm64.tar.gz))

<!-- bench:top -->
**Plus de deux fois plus rapide que llama.cpp 1.2.0 avec 64 requêtes simultanées. 1 036 tokens par seconde contre 492, sur un seul Mac Studio.**

Génération seule, sans le temps du prompt : 1 535 contre 624. C’est le total des 64 requêtes. Une requête seule obtient 172, ou 180 en génération seule.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench/many-requests-dark.svg">
  <img src="assets/bench/many-requests-light.svg" width="640" alt="Tokens de réponse par seconde, temps du prompt compris, avec 1, 8, 16, 32 et 64 requêtes simultanées. konyok, avec MTP (par défaut) : 172, 422, 583, 840, 1 036. konyok, sans MTP : 131, 433, 497, 694, 953. llama.cpp, avec MTP : 118, 359, 260, 386, 478. llama.cpp, sans MTP (par défaut) : 93, 369, 482, 313, 455.">
</picture>

| requêtes simultanées | konyok | llama.cpp 1.2.0 |
|---|---:|---:|
| 1 | 172 | 118 |
| 8 | 422 | 369 |
| 16 | 583 | 482 |
| 32¹ | 840 | 386 |
| 64¹ | 1 036 | 492 |

Qwen4-35B-A3B (UD-Q4_K_XL) sur un M5 Ultra, en tokens par seconde, temps du prompt compris. Les deux serveurs avaient assez de slots, tout le reste est le réglage par défaut de konyok. Pour konyok, on compte le passage après l’échauffement ; pour llama.cpp, le meilleur, avec ou sans MTP. Avec 64 requêtes, ses propres brouillons (1 par étape) et sans cache de prompts (`--cache-ram 0`), llama.cpp a atteint 492 au total et 624 en génération seule. Ce passage n’est pas sur le graphique.

¹ À partir de 20 requêtes, on manque notre propre objectif de précision dans un test sur quatre. [Pourquoi, et comment l’éviter](docs/benchmarks.md#accuracy). On n’y arrive qu’en relevant la limite par défaut, qui est de 8 slots au plus.
<!-- /bench:top -->

On n’est pas plus rapides partout. Les petits modèles denses et Vulkan sont aujourd’hui plus lents que dans llama.cpp, CUDA marche à peine, et on prend plus de mémoire. Nos chiffres viennent d’un M5 Ultra. Sur les Mac M1 à M4, llama.cpp peut être plus rapide pour l’instant, surtout avec un long contexte. [Tous les chiffres](docs/benchmarks.md)

## Essayer

Il faut un Mac Apple silicon avec macOS 15 ou plus récent.

```sh
curl -fsSL https://oy-ai.dev/install.sh | sh
~/.local/bin/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

Le script vérifie la signature, installe tout dans votre dossier personnel et ne demande jamais `sudo`. La deuxième commande télécharge le modèle, choisit le GPU et écoute sur `127.0.0.1:8080`. Posez-lui une question depuis un autre terminal :

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
  "stream": false
}'
```

Ce modèle de 0,6 Go sert juste à vérifier que tout marche. Pour travailler vraiment, prenez `hf:unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL` (21 Go). Pour vos propres réglages, partez de [`examples/serve.toml`](examples/serve.toml).

Pour le compiler vous-même, installez Rust et les outils en ligne de commande de Xcode, clonez ce dépôt et lancez dans son dossier :

```sh
cargo build --release -p konyok --features metal-native
./target/release/konyok serve hf:Qwen/Qwen3-0.6B-GGUF:Q8_0
```

[Recettes](docs/cookbook.md) : brancher votre outil de code, mettre un mot de passe, y accéder depuis d’autres appareils, fixer des limites.

## Ce qu’il sait faire

- Serveur compatible OpenAI : chat, completions, embeddings, streaming et JSON schema.
- Beaucoup de requêtes à la fois, avec un cache de prompts.
- Brouillons MTP, activés par défaut sur Metal quand le modèle les contient.
- Télécharge les modèles depuis Hugging Face, Ollama ou une URL. Lit GGUF et safetensors.
- Fine-tuning LoRA.
- Modèles, formats et samplers sont des plugins. Une nouvelle architecture commence par un fichier YAML.

Fonctionne avec Qwen4, Qwen3.x, Gemma 4, Bonsai et Dory. DeepSeek-V4.1 et Hy4 sont encore expérimentaux. [Ce qui est testé et ce qui ne l’est pas](docs/models.md)

## Bon à savoir

- Le projet est jeune. Les options et les clés de configuration vont encore changer.
- Seul macOS sur Apple silicon est pris en charge. Vulkan, CUDA et Windows sont en cours. [Les versions pour Windows et Linux](https://github.com/oy-ai/konyok/releases/latest) sont expérimentales.
- Les appels d’outils ne marchent qu’avec certains modèles, et pas avec le petit ci-dessus.
- Les images sont expérimentales.
- La CI de GitHub ne peut pas lancer nos tests GPU. On les lance sur nos propres Mac.

[La liste complète des limites](docs/limits.md)

## Pourquoi

On a commencé konyok en octobre 2026 sur notre temps libre. Sans but lucratif, juste pour le plaisir.

Les rapports de bugs et les mesures faites sur d’autres machines sont les bienvenus, même les mauvais résultats. [Comment contribuer](CONTRIBUTING.md)

## Licence

Copyright 2026 Andrei Iashchak and oy-ai contributors.

konyok est sous [Apache License 2.0](LICENSE). Une partie du code est portée de llama.cpp, et le tout repose sur [CubeCL](https://github.com/tracel-ai/cubecl) et [burn](https://github.com/tracel-ai/burn). Les détails sont dans [NOTICE](NOTICE). Si vous publiez quelque chose basé sur konyok, gardez ce fichier. Le nom et le logo ont [leurs propres règles](TRADEMARKS.md).
