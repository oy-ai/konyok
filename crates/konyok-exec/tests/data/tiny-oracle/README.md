# Tiny qwen35 oracle

Logits and greedy continuations of llama.cpp-hh's CPU build on the tiny synthetic qwen35 GGUF that
`konyok-testkit` generates. The model has random weights: no third-party model is involved.

- `prompts.jsonl`: the prompts.
- `*.logits.f32`, `*.logits.json`, `*.greedy.json`, `index.json`: the reference engine's outputs.
- Build and settings: see the header of `../../tiny_oracle.rs`. The script that made the files
  (`plugins/hh-model-qwen35/tools/tiny-oracle.sh`) is in the tree of tag `plugin-ref-v0`.
- License: Apache-2.0, as the repository. The engine that produced the outputs is MIT (llama.cpp).
