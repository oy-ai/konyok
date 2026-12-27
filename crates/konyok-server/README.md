# konyok-server

The HTTP layer of konyok: an OpenAI-compatible API server for local
model inference, built on axum and tokio.

It serves `/v1/chat/completions` (SSE streaming, tool calls, response
formats, logprobs), `/v1/completions`, `/v1/models`, health and status
endpoints, admin load/unload, and plain, TLS and mTLS listeners with
bearer-token auth. Model plugins mount extra routes through the API
plugin registry, and llama-swap clients can drive the server unchanged.

The crate sits at the top of the engine: HTTP requests become model
leases and inference calls into the runtime crates below, and the runtime
never depends on the server. It has no feature flags.

## Usage

```rust
use konyok_server::{AppState, router};

let state = AppState::with_options(registry, options)?;
let app = router(state);
```

`registry` is the `Arc<konyok_runtime::ModelRegistry>` the runtime owns and
`options` the server options from the `serve --config` file; the
`konyok serve` command shows the full setup.