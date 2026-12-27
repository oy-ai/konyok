# Unicode tables of the GGUF tokenizer

Codepoint category flags, the whitespace set and the lowercase map, little-endian and fixed-width.
`../src/gguf_bpe/unicode_data.rs` decodes them at compile time.

- Source: `src/unicode-data.cpp` of llama.cpp-hh, copied verbatim so pre-tokenization matches it.
- Generator: `tools/gen_unicode_data.py`.
- License: MIT (llama.cpp, The ggml authors); the underlying Unicode data is under the Unicode-3.0
  license (https://www.unicode.org/license.txt). See `NOTICE`.
