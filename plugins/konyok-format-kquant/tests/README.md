# Block-format golden files

`golden/*.bin` hold quantised blocks and the hash of ggml's `to_float` result for each block.
`ggml_golden.rs` checks every file bit for bit (this README stays outside `golden/` because that test
reads every file there).

- Oracle: libggml-base of Homebrew ggml 0.29.0.
- Generator: `tools/ggml-tables/blocks.py` and `tools/ggml-tables/golden.c`.
- `*-random.bin`: random blocks, Apache-2.0 as the repository.
- `*-deepseek.bin`: blocks cut from the DeepSeek V4.1 Flash GGUF, MIT.
