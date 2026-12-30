# llama.cpp logits of the tiny checkpoints

One folder per model file: the logits of the last prompt row that llama.cpp computes on the tiny
checkpoint of `models/<name>.mdf.yaml`. The checkpoints have random weights: no third-party model
is involved. `llama_oracle.rs` compares the reference executor with them.

They are llama.cpp's own numbers on purpose. Never write them with konyok: a mistake in a model
file would then be in the expected values too.

To write a folder again:

1. Move the folder away and run `cargo test -p konyok-exec --test it llama_oracle::<name>`. The
   test fails and names the checkpoint it wrote.
2. `tools/llamacpp-ref/tiny-metadata.py <that file> <name>.gguf` copies it with the metadata
   llama.cpp insists on; the tensors stay as they are.
3. `konyok-dump --model <name>.gguf --prompts prompts.jsonl --out <folder> --ngl 0 --threads 4
   --n-logits 0 --n-tail 1 --n-greedy 1`, built from `tools/llamacpp-ref` against llama.cpp.
   Delete `timing.json`.

Made with llama.cpp v1.2.0 (7b923e60af99), CPU, K and V in f16, flash attention on.

License: Apache-2.0, as the repository. The engine that computed the numbers is MIT (llama.cpp).
