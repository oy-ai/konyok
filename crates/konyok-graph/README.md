# konyok-graph

The model layer of konyok: model architectures as plugins (`ModelArch`), model capabilities
(causal LM, serving), quantization-aware `Linear` layers, key-value cache interfaces and
dynamic layer schedules.

Graphs are eager: a forward pass is ordinary Rust calling tensor operations (burn), driven by a
`LayerSchedule` that can pick the next layer per step. Research architectures (looped layers,
recurrent routing) reuse the same vocabulary, and static models pay nothing for it.

## Usage

Models are loaded with `konyok_graph::model::load_model` from a weight path, a device and backend
capabilities; the serving layer then drives the model through its `CausalLm` capability.
Architecture plugins register themselves with the `ArchRegistry` and add no edits to core
crates.

## Feature flags

None.