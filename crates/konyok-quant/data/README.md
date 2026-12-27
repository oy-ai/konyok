# ggml lookup tables

The lookup tables of ggml's i-quant and fp4 block formats, value for value.

- `ggml_*.bin`: little-endian at the element width of their type; `../src/ggml_tables.rs` decodes them
  at compile time.
- `ggml_tables.msl`: the same values as Metal constants.

- Source: `ggml/src/ggml-common.h` of llama.cpp (https://github.com/ggml-org/llama.cpp).
- Generator: `tools/ggml-tables/gen.py`.
- License: MIT, Copyright (c) 2023-2026 The ggml authors (full text in `NOTICE`).
