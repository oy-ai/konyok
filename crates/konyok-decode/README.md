# konyok-decode

Turning logits into tokens: the sampling chain (greedy, temperature, top-k, top-p, min-p,
repetition penalties, seeded RNG), grammar and JSON-schema constraints over llguidance,
logprobs, and speculative-decoding drafters (n-gram, draft model, MTP head). A `SamplerChain`
runs one request's selection — mask, sampler, constraint, observer — and implements the
serving layer's token-selection hook.

## Usage

```text
use konyok_decode::{Sampler, SamplerChain, SamplingParams};

// SamplingParams::default() carries the llama.cpp defaults; each request overrides what it
// needs (temperature, top_k, top_p, penalties, seed, ...):
let mut params = SamplingParams::default();
params.temperature = 0.7;
let sampler = Sampler::new(params, &prompt)?;
let mut chain = SamplerChain::new(sampler, end_of_generation_tokens);
// step() applies mask -> sampler -> constraint -> observer and returns the drawn token:
let (sampled, done) = chain.step(&logits)?;
```

## Feature flags

None.