# Contributing to konyok

**We don't take code from outside for now, and pull requests are closed.** We would have to check every change before it runs
on our machines, and there is nobody to do that yet. You are free to fork: the license is Apache 2.0.

What helps us most is an [issue](https://github.com/oy-ai/konyok/issues): a bug with the exact command, speed numbers from your
machine, good or bad, or an idea. If you already found the fix, describe it there in words.

The rest of this page is how we work ourselves. It is here for forks, and for the day when we open pull requests.

## Before you open a pull request

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

GPU changes also need the relevant kernel tests on your hardware, for example
`cargo test -p konyok-testkit --test conformance --features konyok-backend/metal`. Say in the PR which
device you ran them on.

`cargo test` runs on the CPU with tiny made-up models. Tests that need real model files skip themselves when the files are
missing. Set `KONYOK_MOUNT_MODELS=1` to run them with yours. Some tests are [known to fail](docs/limits.md#tests).

The reference results are in `golden/`, the tools that recorded them in `tools/`. Every model was compared with llama.cpp when
it was added, by its logits on fixed prompts and by its greedy answers token for token.

A bot closes issues that stay quiet for a long time. A comment keeps yours open, and we reopen a closed one if you ask.

## Correctness rules

- **Numerics are measured, not guessed.** A change to a kernel, quant format or model graph keeps the
  conformance suites green and the golden comparisons in `golden/` within their pre-registered tolerances.
  Bars are never loosened to make a change pass. If a bar looks wrong, open an issue with the data.
- **Speed claims come with commands.** Post `konyok bench` / `cargo bench` output before and after, with the
  machine, OS, driver and the exact command. Run the reference engine (llama.cpp) on the same machine in the same
  session.
- **Fast modes stay optional.** A faster but less exact path (for example int8 prefill) may be the default only
  when an exact mode stays selectable and greedy agreement is reported.

## Code layout

- `crates/` holds the layered core (L0 `konyok-core` to L7 `konyok-server`). `plugins/` holds backends,
  formats and models.
- A new model architecture is a model file, `models/<name>.mdf.yaml` (schema: `docs/mdf.schema.json`). If you need
  to edit `crates/` to add a model, an operation or an abstraction is missing: open an issue first.
  `models/toyllama.mdf.yaml` is the worked example.
- Library code does not `unwrap`, `expect` or `panic` on input. Every `unsafe` block has a `SAFETY:` comment.
  Clippy enforces both.
- Tests that need real model files must skip when the files are missing (`konyok_testkit::models`).

## Commits and licensing

Keep commits focused, and write messages that say what changed and why. By contributing you agree that your
contribution is licensed under Apache-2.0. Unless you state otherwise, any contribution you intentionally submit for inclusion
in this work, as defined in the Apache-2.0 license, is licensed under Apache-2.0, without any additional terms or conditions.

Every commit carries a `Signed-off-by:` line (`git commit -s`): with it you certify the
[Developer Certificate of Origin 1.1](https://developercertificate.org/), that is, you wrote the change or
otherwise have the right to submit it under the project's license. CI rejects a pull request with an unsigned
commit; `git rebase --signoff <base>` adds the line to commits you already made.

Never commit secrets (tokens, keys, passwords, private hostnames). CI runs [gitleaks](https://github.com/gitleaks/gitleaks)
over every push and pull request; run `gitleaks git .` locally before you push. New source files start with

    // SPDX-License-Identifier: Apache-2.0
    // Copyright 2026 Andrei Iashchak and oy-ai contributors

(`#` instead of `//` in shell and Python; `tools/spdx-check.sh --fix` adds it, CI checks it). Code ported from
another project must keep that project's license and attribution: add it to `NOTICE` in the same PR, and do not
put our header on vendored files. A new dependency must pass `cargo deny check licenses` (permissive licenses
only); then regenerate `THIRD_PARTY_NOTICES` with `tools/third-party-notices.sh`.
