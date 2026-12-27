# burn-dispatch 0.22.1, konyok patch

Upstream: crates.io `burn-dispatch` 0.22.1. The source tree is unchanged; only `Cargo.toml` is
patched: the optional `burn-tch` dependency is dropped together with its feature references
(`tch`, `burn-tch?/default`, `burn-tch?/std`, `burn-tch?/tracing`). The source still asks for `feature = "tch"` in 68
places, so `[lints.rust.unexpected_cfgs]` names that one value as known; every other unknown one still warns.

Cargo keeps optional dependencies in `Cargo.lock` even when no feature enables them, so the
libtorch chain `burn-dispatch -> burn-tch -> tch -> torch-sys -> zip` stayed in the lock and
pulled in `zip 0.6.6`, which carries two open advisories: a parser differential that lets a
dual-header ("zip cloaking") entry bypass security checks and overwrite arbitrary files, and an
AES entry HMAC authentication bypass on premature EOF. No feature of this workspace enables
`tch` (the `burn` dependency runs with `default-features = false` and never selects it), and
every `#[cfg(feature = "tch")]` block in the crate source is inert once the feature is gone, so
the build is unchanged for every backend this workspace uses. With the manifest edge removed,
one re-resolve prunes `burn-tch`, `tch`, `torch-sys`, `zip` (and `bzip2`, whose only dependent
was `zip`) from the lock.

`LICENSE-MIT` and `LICENSE-APACHE` are added: the published crate has none. They are copied unchanged
from the published `burn-core` 0.22.1, which was built from the same upstream commit
(`907ab111a02c2dea47bc41633754f095c6b2220e`, see `.cargo_vcs_info.json`).
