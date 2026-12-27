# Fuzz targets

`gguf_reader`: arbitrary bytes through `konyok_loader::gguf::GgufFile` (the parser behind every GGUF the
engine opens, including the native deepseek41/qwen4exp/hy4 readers). It asserts the invariants the
rest of the engine relies on: no panic, every dimension >= 1, element counts fit an i64, tensor slices
in bounds, no two tensors overlap.

```sh
rustup toolchain install nightly && cargo install cargo-fuzz   # once
cd fuzz
cargo +nightly fuzz run gguf_reader -s none -- -max_len=65536 -rss_limit_mb=2048 -malloc_limit_mb=2048
```

`-s none`: AddressSanitizer does not link on macOS with the current toolchain (the new linker rejects
the constructor sections `inventory` registrations emit); the parser has no `unsafe`, so ASan adds
little. On Linux drop `-s none` to run with ASan.

Seeds: any GGUF written by `konyok_loader::gguf::GgufWriter` (the hostile-file regression tests in
`crates/konyok-testkit/tests/gguf_hostile.rs` are good starting points). The 64 KiB input cap means the
fuzzer cannot reach the size limits (metadata budget, array length); the regression tests cover those.

Runs are recorded in docs/security.md.
