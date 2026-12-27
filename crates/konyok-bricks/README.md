# konyok-bricks

The brick catalog of konyok. A brick is one operation of the typed
model IR (`konyok-ir`): `rms_norm`, `rope`, `attend`, `kv_append`, `gdn`,
`linear` and so on. Each brick lives in one file under `src/bricks/`,
implements `Brick::infer` (input and output types, attribute checks) and
`Brick::eval` (the host reference every optimized kernel is tested
against), and registers itself into `BrickRegistry` at link time — adding
a brick means adding a file, never editing a list.

## Usage

Linking the crate puts every brick in the registry; look them up by id:

```rust
use konyok_ir::BrickRegistry;

let brick = BrickRegistry::require("rms_norm")?;
let outs = brick.eval(&attrs, &ins, &weights, &state, &seqs)?;
```

Bricks that read a host state agree on its layout: `Kv` stores key and
value rows per position, `Recurrent` stores `[window | cells]` for
convolutional and recurrent mixers. The executor allocates the state
before the call.