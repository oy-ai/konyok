# konyok-config

The configuration of konyok: one typed `EngineConfig` per process, built by layering
defaults, a TOML file (`[engine]` section), legacy `KONYOK_*` environment aliases,
`KONYOK__SECTION__KEY` environment variables and `--engine path=value` command-line
overrides, in that order: a later one wins. `konyok serve --config` installs the `[engine]` table of
its file, with the retired `[metal]` and `[server.scheduler] speculative*` keys folded in; a key or
value it does not know stops the start. `konyok config show --config <file>` prints what such a
server uses and which layer each value comes from; `/status` of the running server has the same
under `engine_config`. Every crate declares its knobs as `#[derive(Knobs)]` sections and
registers them once; `konyok-config` is the only crate that reads the environment.

## Usage

```rust
use konyok_config::EngineConfig;

let config = EngineConfig::from_env()?; // defaults + the process environment
let depth = config.raw["quant"]["gemv"]["depth"].as_integer();
```

## Feature flags

None.