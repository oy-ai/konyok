# cubecl-llvm 0.11.3, konyok patch

Upstream: crates.io `cubecl-llvm` 0.11.3, unchanged except the `dp4a` lowering:

- `src/shared/polyfill/math.rs`: `LowerOp for Dp4aOp` gets `should_lower`, false for a scalar
  `dp4a` on the NVPTX target (`dp4a_native`; always true without the `nvptx` feature), so the op
  is left for the LLVM-dialect conversion;
- `src/shared/to_llvm/math.rs`: `ToLLVMDialect for Dp4aOp` turns that op into the intrinsic
  `llvm.nvvm.idp4a.s.s` (PTX `dp4a.s32.s32`, sm_61+). Vectors and the other targets keep the
  upstream byte polyfill (`expand_dp4a_polyfill`), with the same result.

Why: upstream lowers `dp4a` to the polyfill on every LLVM target (sign extensions, multiplies and
adds per byte), although `cubecl-cuda` reports `supports_dp4a` from sm_61. The SASS of konyok-quant's
Q8_1 decode GEMV (`cube::q8f`) had no `IDP4A` (182 IMAD, 144 SGXT, 173 SHF for one launch shape),
which kept an integer-dot GEMV at the f32 one's speed (RTX 3090, 17408×5120: 47 -> 34 µs
host-timed with the hardware instruction). The integer results are exact either way, so every
kernel using `dp4a` (also `qgemv_rows` / `qgemm_q8`, the `ggml_cuda` profile) keeps its bits.

- `src/nvptx/libdevice.rs`: `cuda_root` also tries the directory of the running executable
  (`nvvm/libdevice/libdevice.10.bc` next to the binary) after `$CUDA_PATH` and before the system
  roots, so a release archive that ships libdevice works on a host without a CUDA toolkit.
