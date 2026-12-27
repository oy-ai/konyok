# konyok-ops

Core tensor operations and kernel selection for the hh inference engine (layer L1).

Each op family exists twice: a pure-Rust reference on `&[f32]` — the correctness oracle for every
other implementation — and the same op on burn `Tensor`s, composed from burn ops or replaced by a
fused CubeCL kernel when a CubeCL runtime is compiled in.

The crate also defines the kernel plugin protocol (`konyok_ops::kernel`): `select` picks the plugin
that fits a device's capabilities and numerics profile. Sibling crates own quantised matmul
(`konyok-quant`), attention and RoPE (`konyok-attn`), gated delta net (`konyok-gdn`).

## Usage

```rust
fn main() -> konyok_core::Result<()> {
    let mut out = [0.0_f32; 4];
    konyok_ops::reference::rms_norm(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4], 1e-5, &mut out)?;
    Ok(())
}
```

## Feature flags

* `cuda` — build the CUDA backend plugin for kernel tests; off by default.