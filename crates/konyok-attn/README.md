# konyok-attn

Attention kernels, masks and rotary position embeddings for LLM inference. `AttentionKernel`
plugins cover a host reference with f64 accumulation (the oracle every other kernel is tested
against), a differentiable path through the burn `attention` op, a CPU path that reproduces
llama.cpp's arithmetic bit-for-bit where it is deterministic, and a flash-style GPU kernel that
reads paged KV in place. `MaskSpec` carries the causal, sliding-window and key-padding
semantics shared by every kernel; the `rope` module provides NeoX, normal and multi-section
(mrope) rotary embeddings with partial rotary dims.

## Usage

```text
use konyok_attn::{AttnInputs, AttnParams, MaskSpec};

let params = AttnParams { n_head: 32, n_head_kv: 8, head_dim: 128, scale: 0.088 };
let mask = MaskSpec::causal();
let inputs = AttnInputs { q, k, v, q_offset: 0 };
// q, k, v: Tensor<[batch, heads, seq, head_dim]>; one AttentionKernel plugin is selected
// at load time and runs the inputs (dense or paged KV) on the device:
let out = kernel.forward(&inputs, &mask, &params)?;
```

## Feature flags

- `cuda`: build and run the CUDA kernel tests against a `cuda:0` device. Off by default, so a
  host without CUDA compiles no CUDA code.