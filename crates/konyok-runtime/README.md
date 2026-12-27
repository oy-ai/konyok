# konyok-runtime

Memory budgets and model residency for an inference server.

`MemoryManager` keeps one budget per memory pool (host RAM, each device's VRAM)
and hands out reservations that must be taken before any allocation, so the
process never relies on an allocator out-of-memory; a policy decides whether a
shortage is refused or resolved by evicting idle models. `ModelRegistry` is the
in-process model table: entries carry a path, device, TTL, preload flag, evict
cost and exclusivity sets; models load on demand with single-flight loading,
and leases pin a model while requests use it.

## Usage

```rust
let memory = konyok_runtime::MemoryManager::new();
```

## Features

This crate has no feature flags.