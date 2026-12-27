# vendor/bench: criterion 0.8.2 and its new transitive crates (dev-only)

`cargo bench` (crates/hh-bench, README "cargo bench") uses criterion with
`default-features = false`. These are the crates that dependency added to the workspace graph on
2026-12-03 (everything else criterion needs was already in `Cargo.lock`), unpacked verbatim from the
crates.io `.crate` files whose sha256 matched `Cargo.lock`, and wired in by `[patch.crates-io]` in the
workspace `Cargo.toml`, so bench builds stay offline.

| crate | version |
|---|---|
| criterion | 0.8.2 |
| criterion-plot | 0.8.2 |
| alloca | 0.4.0 |
| anes | 0.1.6 |
| cast | 0.3.0 |
| itertools | 0.13.0 |
| oorandom | 11.1.5 |
| page_size | 0.6.0 |
| tinytemplate | 1.2.1 |

Why criterion and not divan: the benches report GPU time from device timestamps, so the harness
must accept a measured duration (`Bencher::iter_custom`). divan 0.1.21 has no such hook: its timer is
a closed enum (OS clock or TSC) and its counters are sealed.

Upgrading: change the version in `[workspace.dependencies]`, drop the patch lines, `cargo update -p
criterion`, unpack the new `.crate` files here (check the sha256 against `Cargo.lock`), restore the
patch lines.
