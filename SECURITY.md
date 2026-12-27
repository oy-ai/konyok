# Security policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately through the repository's
security advisory page ("Report a vulnerability"). Include a description, the affected version or commit, and a
reproduction if you have one. You should get an answer within 7 days.

## Scope

The parts most relevant to security are the HTTP server (`crates/konyok-server`: request parsing, TLS/mTLS
listeners, bearer authentication, upstream relays), the model download client (`crates/konyok-pull`: URL and
redirect handling, token scoping, digest verification) and the weight readers (`crates/konyok-loader`: GGUF and
safetensors parsing of untrusted files).

## Deployment notes

- `serve` listens on 127.0.0.1 by default. A listener on any other address needs `bearer_file` (one API key per
  line) or TLS client certificates, or `serve` refuses to start; `insecure_open` in its `[[listener]]` table
  overrides that. Use TLS on networks you do not trust. `/health` needs no key by default
  (`[server] bearer_exempt`).
- `[server.limits]` bounds connections, request bodies, the memory they are parsed into, and requests at a time.
- A request may hold at most 64 images with 64 MiB of files in all. The size of an image is read from its header before it
  is decoded; more than 2^27 pixels are refused.
- On a listener with a key, a client without one can still hold connections (up to `max_connections`, each for up to
  120 s by default, which can keep other clients of that listener out), make the server parse request headers and
  compute TLS handshakes, and read `/health`: version, uptime, loaded models, hashes of their weights and why a model
  cannot serve. `bearer_exempt = []` closes `/health`. Everything else gets 401 before the request body is read.
- The limits are per server, not per client: a client with a valid key can use up all places.
- The routes that change server state (`/admin/...`, `/unload`, `/api/models/unload...`, `/upstream/...`) are served
  on loopback listeners only, or to the holder of a key from `admin_bearer_file`. Behind a reverse proxy on the
  same machine, set `admin = false` on the listener it forwards to.
- `HF_TOKEN` is sent only to the configured Hugging Face endpoint's origin, never to CDN redirects. It is never
  logged.
- The keys under `crates/konyok-server/tests/data/tls/` are self-signed test fixtures. Never use them in a
  deployment.
