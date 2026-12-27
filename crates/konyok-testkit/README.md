# konyok-testkit

Shared test machinery for konyok: a dev-dependency and test kit that
nothing in the engine links, and which is not published.

It provides the golden-file format and the tolerance-aware comparison
used by every golden test, conformance suites that iterate every
registered plugin of each registry, tiny synthetic model writers (GGUF
and safetensors) for fast model-file-free tests, and a stand-in upstream
server for the supervised-upstream tests. The `konyok-golden` and `konyok-accept`
binaries run the same checks from the command line.