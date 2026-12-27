Test data of konyok-server's end-to-end tests (no model files):

* `bonsai-chat-template.jinja` — the `tokenizer.chat_template` string of
  `prism-ml/Ternary-Bonsai-2-27B-gguf` (Apache-2.0), copied verbatim so the tiny test model renders
  prompts exactly like bonsai (thinking block, Qwen3-Coder XML tools, `arguments|items`).
* `qwen38-chat-template.jinja` — the `tokenizer.chat_template` of `unsloth/Qwen3.8-27B-GGUF`
  (rev 4af51b35, Apache-2.0), verbatim. `qwen38-template-cases.json` are OpenAI chat requests (thinking,
  history reasoning, system + developer merge, `reasoning_effort`, XML tool calls and responses) and
  `qwen38-template-render.json` what llama-server (llama.cpp 1579b02) `/apply-template` returned for each;
  `generate.rs::qwen38_template_renders_like_llama_cpp` asserts byte identity.
* `tls/` — a TEST-ONLY CA (CN=test CA), server chain (CN=localhost, SAN localhost + 127.0.0.1) and
  client certificate (CN=test client), P-256 keys (PKCS#8; `server-sec1.key` is the same server key
  in SEC1 form), a rogue CA (CN=rogue CA) + client certificate it signed, and a dummy bearer
  (`api-key`). Generated with openssl for these tests (100-year validity); the CA keys were
  discarded. Names stay neutral: `openssl x509 -noout -subject -issuer` over `tls/*.crt`, piped
  into the release leak-gate pattern, must not match. Never used outside tests.
* `llamaswap-vectors.json` — a verbatim copy of konyok
  `hh/contracts/hh.upstream.llamaswap@1/conformance/vectors/http.json` (the llama-swap residency
  wire the harness depends on). `e2e.rs::llamaswap_vectors` runs every vector (read and write) in
  file order; when the harness file changes, copy it again.
