# GDN and short-convolution test data

`fork-subset/` holds the inputs and outputs of the `GATED_DELTA_NET` and `SSM_CONV` calls of one layer,
one value head, dumped from llama.cpp-hh's CPU ops on the public model `Ternary-Bonsai-2-27B` (PQ2_0).
It includes small slices of the model's weights.

- How it was made: `tools/gdn-dump/run.sh` dumps the calls; `make_subset` in `../fork_golden.rs` cuts the subset.
- The oracle's commit, build flags and date are in `fork-subset/provenance.json`.
- Used by: `../fork_golden.rs`.
- License: the weights and outputs come from Ternary-Bonsai by Prism ML, Apache-2.0 (see `NOTICE`).
