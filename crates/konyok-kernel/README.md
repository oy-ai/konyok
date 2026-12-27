# konyok-kernel

Runtime half of the `#[konyok_kernel]` attribute (`konyok-kernel-macros`) for the hh inference engine.

A kernel family implements `Problem` once (seeded inputs, the production launch, one launch per
knob configuration, baselines, the buffers a ggml reference reads) plus an f64 reference
function; the declaration generates tests on every device the build has, an `inventory` registry
entry for `konyok-bench` and the autotuner's knob table. `KONYOK_KERNEL_DEVICES` narrows the device list.

## Usage

```rust,ignore
#[konyok_kernel(
    problem = GemvProblem,
    reference = gemv_reference,
    tol = order(1.0),
    formats = [q8_0],
    shapes = [(64, 4096, 1)],
    knobs(nr = [1, 2, 4]),
)]
#[cube(launch_unchecked)]
pub fn qgemv_q8_0(...) { ... }
```

## Feature flags

None; the device runtimes are features of `konyok-backend`.