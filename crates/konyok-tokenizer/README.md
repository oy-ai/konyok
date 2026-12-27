# konyok-tokenizer

Tokenization for large language models: turning text into token ids and back,
for models shipped as Hugging Face `tokenizer.json` files or as GGUF files.

What the crate provides:

- `Tokenizer` — an object-safe interface: `encode`, `decode`, `token_bytes`,
  vocabulary size, special tokens and the chat template.
- `TokenizerFactory` plugins that build a tokenizer from model weights: one
  for Hugging Face `tokenizer.json` (through the `tokenizers` crate, so the
  ids match the Python fast tokenizers), one for GGUF `tokenizer.ggml.*`
  vocabularies (byte-pair encodings, with the special-token and splitter
  behaviour of llama.cpp).
- `stream::Detokenizer` — incremental decoding that never emits a broken
  UTF-8 sequence, for streaming output.
- `chat` — rendering of `tokenizer.chat_template` (Jinja) from GGUF or HF
  metadata, with the template semantics of llama.cpp.

## Where it sits in the engine

Part of the `konyok` workspace, layer L2 (storage, loaders, tokenizers).
The runtime and the HTTP server hold a `Tokenizer`; `tokenizer_for` picks the
right factory for a model's weight source.

## Usage

```text
let tokenizer = konyok_tokenizer::tokenizer_for(&weights)?;
let ids = tokenizer.encode("hello", true)?;
let text = tokenizer.decode(&ids, false)?;
```

## Feature flags

None.