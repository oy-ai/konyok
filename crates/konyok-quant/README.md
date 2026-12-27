# konyok-quant

Block-quantised weight storage and quantised matrix multiplication for LLM inference. A
`QuantFormat` plugin describes one block format (block size, bytes per block, ggml type id and
a bit-exact reference encode/decode); `QWeight` holds a quantised 2-D weight, packed on the
host and uploaded to the device; `QMatmulKernel` plugins compute `y = x · Wᵀ` with a portable
host reference kernel and GPU kernels (fused dequantise + GEMV for decode, dequantise + tiled
GEMM for prefill). The block layouts follow llama.cpp's, so existing checkpoints read the same
bytes.

## Usage

```text
use konyok_quant::{decode_row, row_bytes};

// `fmt` is any registered QuantFormat (Q8_0, Q2_0, ...), found by ggml type id or plugin id.
// decode_row turns one quantised row back into f32 values, bit-exact against the format's
// encoder:
let values = decode_row(fmt, &weight[..row_bytes(fmt, n)?], n)?;
```

## Feature flags

- `cuda`: build and run the CUDA kernel tests against a `cuda:0` device. Off by default, so a
  host without CUDA compiles no CUDA code.