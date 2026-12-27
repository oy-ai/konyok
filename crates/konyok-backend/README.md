# konyok-backend

Devices and backend plugins for the hh inference engine (layer L0).

burn has a single tensor type whose runtime backend is chosen by a `Device` value, so engine code
never names a backend type. A backend plugin opens devices of its kind, reports their memory and
describes their capabilities (`BackendCaps`); kernels consult the caps, not backend ids. Vendor
code lives in `plugins/konyok-backend-*`; every runtime is a cargo feature.

## Usage

```rust
fn main() -> konyok_core::Result<()> {
    let spec: konyok_backend::DeviceSpec = "cpu".parse()?;
    let (_, caps) = konyok_backend::open_with_caps(&spec)?;
    println!("CubeCL kernels: {}", caps.cubecl_kernels);
    Ok(())
}
```

## Feature flags

* `flex` (default) — pure-Rust eager CPU backend; `cube-cpu` — the same kernels on LLVM CPU.
* `metal`, `vulkan`, `rocm`, `cuda` — the CubeCL GPU runtimes.
* `metal-native` — `metal` plus the `konyok-wgpu-ext` native Metal encoder; `autodiff` — burn autodiff.