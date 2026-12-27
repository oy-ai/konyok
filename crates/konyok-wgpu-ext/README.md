# konyok-wgpu-ext

Extensions of the wgpu runtime used by the hh inference engine's Metal and Vulkan backends.

Both extensions live in the patched `cubecl-wgpu` runtime (`vendor/cubecl-wgpu`): per-dispatch GPU
timestamps (Metal, Vulkan), so benchmarks measure device time, and a native Metal encoder (feature
`native`, macOS only, used when `CUBECL_WGPU_NATIVE` is not `0`). This crate installs them and feeds
them konyok's configuration (the `gpu` fairness knobs). `konyok-backend` calls `install()` once
before the first wgpu device is created.

## Usage

```rust
fn main() { konyok_wgpu_ext::install(); }
```

## Feature flags

* `native` — the native Metal encoder (macOS only); pulled in by `konyok-backend`'s `metal-native`.