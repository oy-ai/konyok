# konyok-kernel-macros

Procedural macros for the hh inference engine's kernel crates.

* `#[konyok_kernel(...)]` — one declaration over a `#[cube]` kernel generates its tests (every device
  the build has, seeded inputs, a reference within a tolerance), its registration for `konyok-bench`
  and its autotune knob table. The runtime half is `konyok-kernel`.
* `#[derive(Knobs)]` — a configuration section for `konyok-config`: `Default`, the section description
  and the registration for a root.

## Usage

```rust,ignore
#[konyok_kernel(
    problem = GemvProblem,
    reference = gemv_reference,
    tol = order(1.0),
    formats = [q8_0],
    shapes = [(64, 4096, 1)],
)]
#[cube(launch_unchecked)]
pub fn qgemv_q8_0(...) { ... }
```

## Feature flags

None.