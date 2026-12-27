# konyok-media

Image input for vision-language models. The crate implements the host-side
`preprocess` pipeline of a vision encoder: decode, plan the patch grid,
resize, pad and normalize. The numbers match the `mtmd` pipeline of
llama.cpp, so images reach the model exactly as the reference
implementation sends them.

The pipeline: `decode` (PNG, JPEG, WebP and the other formats stb_image
reads) -> `plan` (the grid in patch multiples, tiling, pixel bounds) ->
`resize` (Pillow-exact or torchvision-exact filters) -> `preprocess` (pad,
normalize, optional bf16 rounding). `VisionEncoder` is the seam a model
attaches: host preparation on the request thread, the encode on the
model's executor.

## Where it sits in the engine

Part of the `konyok` workspace, layer L3. The runtime uses it for the
image parts of multimodal requests; a vision plugin implements
`VisionEncoder` on top of these primitives.

## Usage

```text
let img = konyok_media::decode(&bytes)?;               // RGB pixels, any format stb_image reads
let grid = konyok_media::plan(&pre, img.w, img.h)?;    // target sizes per encoder image
let out = konyok_media::preprocess(&img, &pre)?;       // normalized f32 rows for the encoder
```

## Feature flags

None.