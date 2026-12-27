# konyok-gdn

Gated DeltaNet (GDN) linear attention for LLM inference: the recurrent decode step, the
chunked prefill algorithm and the short causal conv1d that precedes them. Host references
reproduce the reference arithmetic exactly (token-by-token state updates in the reference op
order), and GPU kernels implement the same recurrence with a chunked form for prefill. The
state is a per-head matrix that can be checkpointed on the device, so a prompt-cache hit
restores the exact recurrent state instead of re-prefilling.

## Usage

```text
use konyok_gdn::{GdnInputs, GdnShape};

let shape = GdnShape { d_state: 128, n_k_heads: 16, n_v_heads: 32, d_conv: 4 };
// one GdnKernel plugin (host reference or GPU) runs the recurrence and returns
// (output, new_state); seq = 1 is a decode step, seq > 1 a prefill:
let (out, new_state) = kernel.forward(&shape, inputs, &ctx)?;
```

## Feature flags

None: the same kernels compile on every device; the GPU kernels appear when the build has a
GPU runtime.