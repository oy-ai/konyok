# konyok-models

The compiled-in model definitions.

Every model definition YAML of the workspace is registered in the
`konyok_mdf::MdfRegistry` by this crate's build script, so linking the crate makes
all built-in models visible. Adding a model means adding a file, not editing a
list.

## Usage

```rust
let n = konyok_models::count();
assert!(n > 0);
```

## Features

This crate has no feature flags.