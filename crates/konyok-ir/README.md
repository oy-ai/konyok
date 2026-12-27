# konyok-ir

The typed intermediate representation of konyok. A resolved model definition becomes a flat
`Graph` of typed nodes; bricks give each node its meaning, patterns (`Pat`) match graph
fragments to kernels (the fast implementations), and a `CallClass` selects which plan serves a
call (prefill, decode, speculative, batched).

`konyok-ir` sits between the model definition format (`konyok-mdf`) and the executors (`konyok-plan`,
`konyok-exec`).

## Usage

```rust
fn dump(graph: &konyok_ir::Graph) -> String {
    konyok_ir::print::text(graph) // every node, its type and its matched pattern
}
```

## Feature flags

None.