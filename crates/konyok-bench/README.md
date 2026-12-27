# konyok-bench

Benchmark support for the workspace's `cargo bench` targets: a
dev-dependency only, nothing in the engine links it, and it is not
published.

It measures GPU work from device timestamps instead of host wall time,
runs the llama.cpp/ggml kernels as a reference column on the same weight
and activation buffers, and writes a JSON results file the regression
gate compares against a checked-in baseline. Kernels declared with
`#[konyok_kernel]` are benched from their declaration alone.