# konyok-pull

The model download client of the `konyok` workspace.

A *ref* names the model to fetch:

- `hf:<org>/<repo>[:<file-or-quant>][@rev]` — a Hugging Face repository,
  optionally one file or quantization, optionally a revision;
- `ollama:<name>[:<tag>]` — the Ollama registry;
- `https://...` — a direct URL, optionally with `#sha256=<hex>`.

`Puller::pull` resolves the ref (Hugging Face tree API with LFS oids,
Ollama manifest), reuses what an existing Hugging Face or Ollama cache
already has (read-only), checks the free space, downloads the rest
(resumable through HTTP Range requests, parallel chunks, sha256-verified,
atomically renamed into a content-addressed store) and writes a manifest.
`Puller::which` answers the path the engine opens, with no network access.

## Where it sits in the engine

Part of the `konyok` workspace, layer L2 (fetch). It backs the
`konyok pull | list | rm | which` commands and the server's ref-named
models. The I/O is blocking on plain threads: never call it from an async
runtime thread.

## Usage

```text
let puller = konyok_pull::Puller::new(config)?;
let report = puller.pull(&"hf:org/repo:Q4_K_M".parse()?, &progress)?;
let path = puller.which(&model_ref)?;
```

## Feature flags

- `mock` — a local mock HTTP server (Hugging Face Hub, Ollama registry and
  a CONNECT proxy) used by the tests; never linked into the binary.