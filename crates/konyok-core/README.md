# konyok-core

Core types shared by every crate of the konyok inference engine: the engine-wide `Error` /
`Result` types, the plugin registry mechanism (registration macros backed by `inventory`),
element types (`DType`, ggml type ids), zero-copy weight views (`SharedBytes`), byte
accounting (`MemoryUsage`) and panic containment at request boundaries (`guard::catch`).

`konyok-core` depends on no tensor library, so every engine layer and every model plugin can use it.

## Usage

```rust
use konyok_core::{Error, Result};

fn divide(a: f32, b: f32) -> Result<f32> {
    if b == 0.0 {
        return Err(Error::InvalidInput("division by zero".into()));
    }
    Ok(a / b)
}
```

## Feature flags

None: the crate is the same small set of types in every build.