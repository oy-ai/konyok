# konyok-loader

Model weight storage for the engine.

It reads GGUF and safetensors files (memory-mapped, zero-copy), parses the
Hugging Face `config.json`, and maps tensors onto a declarative architecture
description (`ArchSpec`): how to detect an architecture, where its
hyper-parameters live, and the tensor-name templates per layer block. Weight
transforms can be attached from metadata without any architecture code knowing
about them.

## Usage

```rust
let weights = konyok_loader::open_weights(&path)?;
```

## Features

This crate has no feature flags.