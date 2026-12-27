# konyok-train

Fine-tuning inside konyok, built on burn's autodiff. The base model
weights stay frozen (and quantized); a fine-tuning method attaches
trainable adapter parameters to the model's linear sites and the
optimizer updates only those.

Methods are plugins registered in `FineTuneRegistry` (LoRA is built in):
they train on batches through the model's loss, save adapters in the PEFT
layout (safetensors plus an `adapter_config.json`), and hand back a
serving hook that applies the adapter per request. The crate has no
feature flags.

## Usage

```rust
use konyok_train::{FineTuneRegistry, TrainConfig};

let method = FineTuneRegistry::require("lora")?;
let adapter = method.train(model, &batches, &cfg, &mut |step| {
    println!("step {} loss {}", step.step, step.loss);
})?;
adapter.save("out/adapter")?;
```

`TrainConfig` carries the hyper-parameters (name, steps, learning rate,
targets, method options); the `tiny` module holds a small decoder the
tests train end to end.