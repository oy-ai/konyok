# konyok

The composition root of konyok: the `konyok` binary links the
runtime crates and every plugin crate (model formats, model families,
backends) and turns them into one command-line tool.

Commands: `serve` (the HTTP API of konyok-server), `pull` (fetch a model into
the local cache), `inspect` (model file metadata), `mdf` (read, check and
explain model definitions), `plugins` (list the linked plugins), `dump`
(golden output dumps), `bench`, `config`, `spec`, `tiny`,
`vision`.

## Feature flags

Backend runtimes are feature-selected; the default is the pure-Rust CPU
backend `flex`:

| feature | runtime |
| --- | --- |
| `flex` (default) | pure-Rust CPU |
| `cube-cpu` | CubeCL on CPU |
| `cuda` | NVIDIA GPUs |
| `metal`, `metal-native` | Apple GPUs |
| `vulkan` | Vulkan GPUs |
| `rocm` | AMD GPUs |

## Usage

```sh
konyok pull <model-reference>      # download a model into the cache
konyok serve --config serve.toml   # start the HTTP server
```

See `konyok serve --help` and the konyok-server crate for the configuration
file and the HTTP API.