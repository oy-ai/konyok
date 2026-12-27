# konyok-cache

Per-sequence state for LLM serving: a paged key-value store (ref-counted pages shared between
sequences with a common prefix, copy-on-write of a partial last page), recurrent-state slots
with on-device checkpoints, a prefix prompt cache keyed by a token-block hash chain, and a
continuous-batching scheduler that packs the decode tokens of running slots plus prefill
chunks into one forward batch per step. The scheduler is device-agnostic: it hands each
sequence's logits to a token selector supplied by the decoding layer.

## Usage

```text
use konyok_cache::{Scheduler, SchedulerConfig};

// the scheduler owns the paged KV store, the prompt cache and the slot pool:
let mut scheduler = Scheduler::new(SchedulerConfig { .. }, ..);
// each step packs one decode token per running slot plus prefill chunks into a single
// forward batch, isolates a failing sequence and reports per-sequence status:
let report = scheduler.step(&mut model);
```

## Feature flags

None.