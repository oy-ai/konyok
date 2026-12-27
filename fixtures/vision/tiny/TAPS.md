# Tiny encoder taps (GV-TAPS, 2026-12-09)

`qwen35v.{icon,chart}.taps.json`: every named node of llama.cpp 0.9.0 mtmd's qwen3vl_merger graph on the tiny mmproj
`qwen35v.gguf` (E 32, 4 heads of 8, FFN 48, 2 layers, merger 128 → 128).

- Recorder: llama.cpp 0.9.0 (Homebrew tarball, upstream `cd959bae9`, `<path>`, static build
  of Nov 10), the oracle of NV3. CPU backend only, flash attention off, 1 thread, warmup off.
  `tools/vision/mtmd_taps.cpp`, run by `tools/vision/rows.sh` (`--check` regenerates and diffs these too).
- Same image path as `qwen35v.{icon,chart}.json`: stb_image, `mtmd_image_preprocessor_qwen3vl`, `clip_image_encode`.
- Each tap: `op`, `srcs` (input node names), `dtype` (all f32), `ne` (ggml order, ne0 fastest), `token_dim` (last dim with
  ne > 1), `n_tokens`, `kept`, `stats` (min/max/mean/rms/max_abs over the whole tensor), `data` = the first `kept` tokens.
  `kept` = 64 patch tokens (icon: all 64; chart: 64 of 988 = output rows 0..15, block order: patch t → output row t / 4)
  or 64 merged rows for the merger; 0 (stats only) for tensors with more than 512 values per token (kq, softmax,
  kqv before the permute, the patch-conv matmuls and the pos-embedding upscale in their [x, y, c] layout).
- Tap order in the file is graph execution order. A repeated name gets `#2` (build_norm names its mul `norm_w-<il>` in
  both norms of a layer). Unnamed nodes are ggml's `node_<graph index>`, identified by `op` and `srcs`.

| quantity (per layer `il` = 0, 1) | node |
|---|---|
| patch embed + bias / + learned pos | `patch_bias`, `inp_pos_emb` |
| attn norm: normalized / × w / + b | `node_31`, `node_62` (NORM) / `norm_w-<il>` / `ln1-<il>` |
| fused qkv matmul / + bias | `node_34`, `node_65` (MUL_MAT) / `node_35`, `node_66` (ADD) |
| q, k, v (views of the fused qkv, post bias) | `Qcur-<il>`, `Kcur-<il>`, `Vcur-<il>` |
| q, k after M-RoPE | `Qcur_rope-<il>`, `Kcur_rope-<il>` |
| scores / softmax / probs·V (stats only) | `node_45` / `node_46` / `node_47` (layer 0), `node_76` / `node_77` / `node_78` (layer 1) |
| attention output pre o-proj | `kqv_out-<il>` |
| o-proj matmul / + bias | `node_50`, `node_81` / `attn_out-<il>` |
| after residual 1 | `ffn_inp-<il>` |
| ffn norm: normalized / × w / + b | `node_53`, `node_84` / `norm_w-<il>#2` / `ffn_inp_normed-<il>` |
| ffn up / + bias / GELU (tanh, ggml f16 table) | `ffn_up-<il>` / `ffn_up_b-<il>` / `ffn_gelu-<il>` |
| ffn down / + bias | `ffn_down-<il>` / `ffn_out-<il>` |
| layer out (residual 2) | `layer_out-<il>` |
| post layernorm: normalized / × w / + b | `node_93` / `norm_w-2` / `norm_b-2` |
| merger (4 patches → 1 row, 128 wide): up / + b / GELU / down / + b (= the rows) | `ffn_up` / `ffn_up_b` / `ffn_gelu` / `ffn_down` / `node_101` |

`matmuls` lists every MUL_MAT with its weight type and the CPU backend's activation (vec_dot) type. **Yes: the Q8_0
weights ran Q8_0 × Q8_0 on the CPU** (ggml-cpu converts src1 to the weight type's `vec_dot_type`, Q8_0 for Q8_0, and
dots in int8 with per-32-block f32 scales; weights sit in the plain CPU buffer, no repack): `attn_qkv`, `attn_out`,
`ffn_up` of both layers and the merger's `mm.0`, `mm.2`. `ffn_down` of both layers is F16 × F16 (activations rounded
to f16), the patch conv F16 × F16, and the two attention matmuls (k·q, v·softmax) F32 × F32.

## gemma4v (`gemma4v.icon.taps.json`)

Same recorder and format (`limits` = the custom token limits 16 / 64, as `gemma4v.icon.json`), tiny `gemma4v.gguf`
(patch 4, E 32, 4 heads of 8, FFN 48 geglu, 2 layers, pool 3, projection 64). The icon is 48 × 48 → 12 × 12 = 144 patch
tokens, all kept (`kept` = 144; 16 after the pool), so these are complete tensors. Row-major patch order (no block order).
5.6 MB. Node names are the 0.9.0 graph's (`models/gemma4v.cpp` + `clip_graph::build_vit`).

| quantity (per layer `il` = 0, 1) | node (layer 0 / layer 1 for unnamed ones) |
|---|---|
| pixels × scale (stats only) | `inp_raw_scaled` |
| patch conv matmul (stored as [144, 32]: token dim = channel) / patch embed [32, 144] | `node_4` / `inp` |
| + learned x pos (get_rows by `pos_x`) / + learned y pos | `node_12`, `node_13` / `node_15`, `pos_embd` |
| attn RMS norm / × w | `node_18`, `node_71` / `layer_inp_normed-<il>` |
| q: input clamp / matmul / output clamp / per-head RMS norm / × q_norm w | `node_20` / `node_21` / `node_22` / `node_24` / `Qcur-<il>` (layer 1: `node_73`..`node_77`) |
| q rope x (first half) / rope y (second half) | `node_26` / `Qcur_pos-<il>` (layer 1: `node_79`) |
| k: clamp / matmul / clamp / RMS norm / × k_norm w / rope x / rope y | `node_28` / `node_29` / `node_30` / `node_32` / `Kcur-<il>` / `node_34` / `Kcur_pos-<il>` (layer 1: `node_81`..`node_87`) |
| v: clamp / matmul / clamp / reshape / RMS norm without weight | `node_36` / `node_37` / `node_38` / `Vcur-<il>` / `Vcur_normed-<il>` (layer 1: `node_89`..`node_91`) |
| scores (kq_scale 1) / softmax / probs·V (stats only) | `node_45` / `node_46` / `node_47` (layer 1: `node_98` / `node_99` / `node_100`) |
| attention output pre o-proj / clamp / o-proj / clamp | `kqv_out-<il>` / `node_50` / `node_51` / `attn_out-<il>` (layer 1: `node_103`, `node_104`) |
| attn post norm: RMS / × w; + residual | `node_53` / `attn_post_normed-<il>`; `ffn_inp-<il>` (layer 1: `node_106`) |
| ffn RMS norm / × w | `node_56` / `ffn_inp_normed-<il>` (layer 1: `node_109`) |
| gate: clamp / matmul / clamp; up: clamp / matmul / clamp | `node_58` / `node_59` / `ffn_gate-<il>`; `node_61` / `node_62` / `ffn_up-<il>` (layer 1: `node_111`..`node_115`) |
| geglu (GELU tanh of gate, f16 table, × up) | `ffn_geglu-<il>` |
| down: clamp / matmul / clamp | `node_65` / `node_66` / `ffn_out-<il>` (layer 1: `node_118`, `node_119`) |
| ffn post norm: RMS / × w; + residual = layer out | `node_68` / `ffn_post_normed-<il>`; `layer_out-<il>` (layer 1: `node_121`) |
| avg pool 3 × 3 ([4, 4, 32]) / transpose + × sqrt(E) | `node_127` / `pooled` |
| − std_bias / × std_scale | `node_132` / `std_scaled` |
| pre-projection RMS norm (no weight) / clamp / input_projection matmul / clamp (= the rows) | `node_134` / `node_135` / `node_136` / `projected` |

The clamps are Gemma4ClippableLinear's; with the tiny file's bounds they are identities here (each clamp tap equals its
input). Matmul types: every weight matmul is F16 × F16 (activations rounded to f16 by ggml-cpu's `vec_dot_type`):
the patch conv, `attn_q`, `attn_k`, `attn_v`, `attn_out`, `ffn_gate`, `ffn_up`, `ffn_down` of both layers and
`mm.input_projection`; the two attention matmuls are F32 × F32. No Q8_0 anywhere in this graph.
