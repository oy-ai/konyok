| path | type | default | env | doc |
|---|---|---|---|---|
| allow_dequant | bool | false | KONYOK__ALLOW_DEQUANT | Insert `dequant` when no kernel of a brick accepts the file\'s format on the device. |
| attn.bench.depth | int 0..=9223372036854775807 | 7680 | KONYOK__ATTN__BENCH__DEPTH, KONYOK_FA_BENCH_DEPTH | Context depth of the depth bench. |
| attn.bench.device | text |  | KONYOK__ATTN__BENCH__DEVICE, KONYOK_BENCH_DEVICE | Bench device (unset = metal:0). |
| attn.bench.ggml_threads | int 1..=1048576 | 1 | KONYOK__ATTN__BENCH__GGML_THREADS, KONYOK_GGML_THREADS | Threads of the ggml oracle\'s split-KV decode. |
| attn.bench.msl_out | path |  | KONYOK__ATTN__BENCH__MSL_OUT, KONYOK_FA_MSL_OUT | Directory for the generated MSL sources of the source test. |
| attn.bench.pair_device | text |  | KONYOK__ATTN__BENCH__PAIR_DEVICE, KONYOK_ATTN_PAIR_DEVICE | Device of the paired kernel tests (unset = each test\'s default). |
| attn.bench.pt | int 0..=9223372036854775807 | 256 | KONYOK__ATTN__BENCH__PT, KONYOK_FA_BENCH_PT | Page tokens of the flash attention benches. |
| attn.bench.reps | int 0..=9223372036854775807 |  | KONYOK__ATTN__BENCH__REPS, KONYOK_FA_BENCH_REPS | Repetitions per bench point (unset = each bench\'s default). |
| attn.bench.sq | int 0..=9223372036854775807 | 512 | KONYOK__ATTN__BENCH__SQ, KONYOK_FA_BENCH_SQ | Queries of the depth bench. |
| attn.bench.stamps | bool | false | KONYOK__ATTN__BENCH__STAMPS, KONYOK_FA_BENCH_STAMPS | Per-dispatch stamps in the tile bench. |
| attn.fa.dec | bool |  | KONYOK__ATTN__FA__DEC, KONYOK_FA_DEC | MSL decode attention (unset = on for half pools, off for f32). |
| attn.fa.dec_kb | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__DEC_KB, KONYOK_FA_DEC_KB | K loads in flight per lane of the MSL decode attention: 1..16, powers of 2 (unset = 8). |
| attn.fa.dec_lk | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__DEC_LK, KONYOK_FA_DEC_LK | Lanes per key row of the MSL decode attention: 1..16, powers of 2 (unset = 8). |
| attn.fa.dec_nsg | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__DEC_NSG, KONYOK_FA_DEC_NSG | Simdgroups of the MSL decode attention: 1, 2, 4, 8 (unset = 4). |
| attn.fa.dec_tgs | int 0..=9223372036854775807 | 128 | KONYOK__ATTN__FA__DEC_TGS, KONYOK_FA_DEC_TGS | Target threadgroups of the MSL decode attention. |
| attn.fa.dec_vb | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__DEC_VB, KONYOK_FA_DEC_VB | V steps in flight per lane of the MSL decode attention: 1..16, powers of 2 (unset = 4). |
| attn.fa.kdepth | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__KDEPTH, KONYOK_FA_KDEPTH | Keys loaded per step of a decode plane: 1, 2, 4, 8 (unset = `kpi`). |
| attn.fa.kpi | int 0..=9223372036854775807 | 0 | KONYOK__ATTN__FA__KPI, KONYOK_FA_KPI | Older name of `kdepth` (0 = the backend default). |
| attn.fa.minlen | int 0..=9223372036854775807 | 0 | KONYOK__ATTN__FA__MINLEN, KONYOK_FA_MINLEN | Shortest key split of the vec kernel. |
| attn.fa.mma | text |  | KONYOK__ATTN__FA__MMA, KONYOK_FA_MMA | Tensor-op prefill flash attention: `1` / `on`, `0` / `off` (each site keeps its words; unset = by runtime). |
| attn.fa.mma_c | int 0..=9223372036854775807 | 64 | KONYOK__ATTN__FA__MMA_C, KONYOK_FA_MMA_C | Key block of the Metal 4 tensor-op attention. |
| attn.fa.mma_cubes | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__MMA_CUBES, KONYOK_FA_MMA_CUBES | Target cubes of the tensor-op attention (unset = each kernel\'s default: 80 / 328). |
| attn.fa.mma_dbg | int 0..=9223372036854775807 | 0 | KONYOK__ATTN__FA__MMA_DBG, KONYOK_FA_MMA_DBG | Debug mode word of the cooperative-matrix prefill kernel. |
| attn.fa.mma_direct | bool | true | KONYOK__ATTN__FA__MMA_DIRECT, KONYOK_FA_MMA_DIRECT | Metal 4 tensor-op attention reads f16 pages in place. |
| attn.fa.mma_heads | int 0..=9223372036854775807 | 3 | KONYOK__ATTN__FA__MMA_HEADS, KONYOK_FA_MMA_HEADS | Heads per cube of the CUDA tensor-core attention (clamped to 1..=8). |
| attn.fa.mma_min | int 0..=9223372036854775807 | 16 | KONYOK__ATTN__FA__MMA_MIN, KONYOK_FA_MMA_MIN | Fewest queries for the cooperative-matrix prefill attention. |
| attn.fa.mma_minlen | int 0..=9223372036854775807 | 256 | KONYOK__ATTN__FA__MMA_MINLEN, KONYOK_FA_MMA_MINLEN | Shortest key split of the CUDA tensor-core attention. |
| attn.fa.mma_minq | int 0..=9223372036854775807 | 16 | KONYOK__ATTN__FA__MMA_MINQ, KONYOK_FA_MMA_MINQ | Fewest queries for the CUDA tensor-core attention. |
| attn.fa.mma_qb | int 0..=9223372036854775807 | 16 | KONYOK__ATTN__FA__MMA_QB, KONYOK_FA_MMA_QB | Query block of the Metal 4 tensor-op attention. |
| attn.fa.mma_rows | int 0..=9223372036854775807 | 128 | KONYOK__ATTN__FA__MMA_ROWS, KONYOK_FA_MMA_ROWS | Rows per block of the cooperative-matrix prefill attention (64 or 128). |
| attn.fa.msl_min | int 0..=9223372036854775807 | 0 | KONYOK__ATTN__FA__MSL_MIN, KONYOK_FA_MSL_MIN | Fewest keys for the MSL prefill attention. |
| attn.fa.msl_tgs | int 0..=9223372036854775807 | 2048 | KONYOK__ATTN__FA__MSL_TGS, KONYOK_FA_MSL_TGS | Target threadgroups in flight of the MSL prefill attention. |
| attn.fa.no_int_cache | bool | false | KONYOK__ATTN__FA__NO_INT_CACHE, KONYOK_ATTN_NO_INT_CACHE | No cached device copies of small int tables. |
| attn.fa.planes | int 0..=9223372036854775807 | 2048 | KONYOK__ATTN__FA__PLANES, KONYOK_FA_PLANES | Target planes in flight of the vec kernel. |
| attn.fa.qpp | int 0..=9223372036854775807 | 4 | KONYOK__ATTN__FA__QPP, KONYOK_FA_QPP | Queries per plane of the vec kernel for prefill: 1, 2, 4, 8. |
| attn.fa.seg32 | int 0..=9223372036854775807 | 0 | KONYOK__ATTN__FA__SEG32, KONYOK_FA_SEG32 | Vec kernel planes as 32-lane segments of wider planes (0 = off). |
| attn.fa.splits | text |  | KONYOK__ATTN__FA__SPLITS, KONYOK_FA_SPLITS | Key splits of the vec kernel: `legacy` (unset), `auto` (by key length and compute units) or a count. |
| attn.fa.tile | int 0..=9223372036854775807 | 16 | KONYOK__ATTN__FA__TILE, KONYOK_FA_TILE | Query rows per tile of the tiled prefill attention. |
| attn.fa.tile_bk | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__TILE_BK, KONYOK_FA_TILE_BK | Key block of the tiled prefill attention: 8, 16, 32 (unset = by shape). |
| attn.fa.tile_dh | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__TILE_DH, KONYOK_FA_TILE_DH | Head-dim halves of the tiled prefill attention: 1, 2 (unset = by shape). |
| attn.fa.tile_hpt | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__TILE_HPT, KONYOK_FA_TILE_HPT | Heads per threadgroup of the tiled prefill attention (benches). |
| attn.fa.tile_qblk | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__TILE_QBLK, KONYOK_FA_TILE_QBLK | Query blocks per threadgroup of the tiled prefill attention (benches). |
| attn.fa.tile_tgs | int 0..=9223372036854775807 | 256 | KONYOK__ATTN__FA__TILE_TGS, KONYOK_FA_TILE_TGS | Target threadgroups of the tiled prefill attention. |
| attn.fa.trace | bool | false | KONYOK__ATTN__FA__TRACE, KONYOK_FA_TRACE | Log each flash attention launch. |
| attn.fa.vec | int 0..=9223372036854775807 | 1 | KONYOK__ATTN__FA__VEC, KONYOK_FA_VEC | Vec flash attention kernel (0 = off). |
| attn.fa.wide | bool | true | KONYOK__ATTN__FA__WIDE, KONYOK_FA_WIDE | Wide-head MSL prefill attention. |
| attn.fa.wide_nsg | int 0..=9223372036854775807 |  | KONYOK__ATTN__FA__WIDE_NSG, KONYOK_FA_WIDE_NSG | Simdgroups of the wide-head attention: 4, 8 (unset = 4). |
| attn.rescale_threshold | float | 0.0 | KONYOK__ATTN__RESCALE_THRESHOLD, KONYOK_ATTN_RESCALE_THRESHOLD | Lazy rescale threshold of the flash kernels, log2 units: 0 (default) = exact softmax. |
| backend.test_gate | bool |  | KONYOK__BACKEND__TEST_GATE, KONYOK_GPU_TEST_GATE | Gate test threads on one GPU at a time (unset = in test binaries only). |
| backend.wave | one of auto, 32, 64 |  | KONYOK__BACKEND__WAVE, KONYOK_VK_WAVE | Vulkan compute wave pin: `auto` (the driver\'s own width), `32` or `64`. `32` runs compute at wave32 so the fixed-width kernels are eligible on drivers that report a varying plane range; the exact preset keeps the pin off. |
| backend.wgpu_debug | bool | false | KONYOK__BACKEND__WGPU_DEBUG, KONYOK_WGPU_DEBUG | Log the wgpu runtime setup. |
| backend.wgpu_memory | one of adaptive, exclusive |  | KONYOK__BACKEND__WGPU_MEMORY, KONYOK_WGPU_MEMORY | wgpu memory pools: `adaptive` or `exclusive` (unset = adaptive on macOS and on cards with their own memory, exclusive pages elsewhere). |
| backend.wgpu_tasks_max | int 1..=4294967295 | 128 | KONYOK__BACKEND__WGPU_TASKS_MAX, KONYOK_WGPU_TASKS_MAX | wgpu runtime: queued tasks before a flush. |
| cache.kv_pool | one of auto, f16, f32 | auto | KONYOK__CACHE__KV_POOL, KONYOK_KV_POOL | KV pool element type. |
| decode.spec.graph | bool | true | KONYOK__DECODE__SPEC__GRAPH, KONYOK_DS41_SPEC_GRAPH | Pipelined (graph) stretches for plain steps (`false`: per-token forwards). |
| decode.spec.requests | int 1..=1024 | 1024 | KONYOK__DECODE__SPEC__REQUESTS | Requests on the device at once up to which they draft; with more, all decode plainly. |
| decode.spec.rows | bool | true | KONYOK__DECODE__SPEC__ROWS | Drafts of the model head in decode rows shared with other requests, where they pay for their time (a request alone drafts either way). |
| engine.bench.cache | text |  | KONYOK__ENGINE__BENCH__CACHE, KONYOK_BENCH_CACHE | KV cache of `bench` / `dump`: `paged` (unset = the model\'s own). |
| engine.bench.dump_state | bool | false | KONYOK__ENGINE__BENCH__DUMP_STATE, KONYOK_DUMP_STATE | `dump`: also write each case\'s cache right after the prompt (KV per attention slot, conv + SSM state per recurrent slot) as `<id>.state.<name>` golden files. |
| engine.bench.host_device | bool | false | KONYOK__ENGINE__BENCH__HOST_DEVICE, KONYOK_HOST_DEVICE | Drive a scheduler-driven model through the host device decode. |
| engine.bench.page_tokens | int 0..=9223372036854775807 | 256 | KONYOK__ENGINE__BENCH__PAGE_TOKENS, KONYOK_BENCH_PAGE_TOKENS | Page tokens of the paged bench cache. |
| engine.bench.trace | path |  | KONYOK__ENGINE__BENCH__TRACE, KONYOK_BENCH_TRACE | File the per-step tg trace is appended to. |
| exec.cube_replay | one of auto, on, off | auto | KONYOK__EXEC__CUBE_REPLAY, KONYOK_CUBE_REPLAY | Decode replay on wgpu devices (Vulkan, wgpu-Metal) through the software graph of the vendored CubeCL wgpu runtime: `auto` (CUDA replays as `exec.graph_replay` says, wgpu stays eager until VKM-REPLAY measures it), `on` (CUDA and wgpu), `off` (no device replays). |
| exec.dev_step | one of on, off, all | on | KONYOK__EXEC__DEV_STEP, KONYOK_DEV_STEP | Device-resident decode step: `on`, `off`, `all` (every device). |
| exec.device_argmax | bool | true | KONYOK__EXEC__DEVICE_ARGMAX, KONYOK_DEVICE_ARGMAX | Greedy argmax on the device. |
| exec.direct_host_sampling | bool | false | KONYOK__EXEC__DIRECT_HOST_SAMPLING, KONYOK_DIRECT_HOST_SAMPLING | Sample on the host from the logits buffer. |
| exec.dispatch_trace | path |  | KONYOK__EXEC__DISPATCH_TRACE, KONYOK_DISPATCH_TRACE | File for the dispatch trace. |
| exec.graph | bool | true | KONYOK__EXEC__GRAPH, KONYOK_GRAPH | Recorded decode graphs. |
| exec.graph_replay | one of on, off, all | on | KONYOK__EXEC__GRAPH_REPLAY, KONYOK_GRAPH_REPLAY | Replay decode graphs in the graph-model executor (konyok-exec): `on` (CUDA devices only), `off`, `all` (every device). On for CUDA since R03 (bonsai 27B: bit-equal to eager, +21 % decode tok/s on a 3090); `exec.graph` still governs the old qwen35 runner. |
| exec.graph_trace | bool | false | KONYOK__EXEC__GRAPH_TRACE, KONYOK_GRAPH_TRACE | Log refused graph writes. |
| exec.plan_dump | bool | false | KONYOK__EXEC__PLAN_DUMP, KONYOK_PLAN_DUMP | Print the tilings and runtime declines of the graph-model executor (konyok-exec). |
| exec.profile | text |  | KONYOK__EXEC__PROFILE, KONYOK_PROFILE | Profile mode (`kernels`, ...; the site keeps its parser). |
| exec.stamps_trace | path |  | KONYOK__EXEC__STAMPS_TRACE, KONYOK_STAMPS_TRACE | Directory for per-dispatch stamp CSVs. |
| exec.warmup | bool | true | KONYOK__EXEC__WARMUP, KONYOK_WARMUP | Warm the model before serving. |
| fusion.disable | list |  | KONYOK__FUSION__DISABLE, KONYOK_UNFUSED | Fusion parts turned off (`q8_multi`, MoE parts, ...). |
| fusion.disable_combine_gate | bool | false | KONYOK__FUSION__DISABLE_COMBINE_GATE, KONYOK_UNFUSED_COMBINE_GATE | Attention combine + gate unfused. |
| fusion.disable_rope_kv | bool | false | KONYOK__FUSION__DISABLE_ROPE_KV, KONYOK_UNFUSED_ROPE_KV | RoPE + KV append unfused. |
| fusion.disable_rope_pair | bool | false | KONYOK__FUSION__DISABLE_ROPE_PAIR, KONYOK_UNFUSED_ROPE_PAIR | Paired RoPE unfused. |
| gdn.kernels.conv_qkv | bool | true | KONYOK__GDN__KERNELS__CONV_QKV, KONYOK_CONV_QKV | Fused conv + QKV split. |
| gdn.kernels.decode_planes | int 0..=9223372036854775807 |  | KONYOK__GDN__KERNELS__DECODE_PLANES, KONYOK_GDN_DECODE_PLANES | Planes per cube of the decode step: 1..32, powers of 2 (unset = the most that fit). |
| gdn.kernels.gate_preload | bool | true | KONYOK__GDN__KERNELS__GATE_PRELOAD, KONYOK_GDN_GATE_PRELOAD | Gate GEMV issues every load up front (`false`: a load per pair). |
| gdn.kernels.tile | text |  | KONYOK__GDN__KERNELS__TILE, KONYOK_GDN_TILE | Chunked step tile `w,r,tl`, or `0` / `off` (the site keeps its parser; unset = 4,8,16). |
| gdn.kernels.wide | bool | true | KONYOK__GDN__KERNELS__WIDE, KONYOK_GDN_WIDE | Wide-plane GDN step kernels. |
| gdn.test.devices | text |  | KONYOK__GDN__TEST__DEVICES, KONYOK_GDN_DEVICES | Devices to test on, comma list of selectors (unset or empty = flex and the CubeCL CPU). |
| gdn.test.golden | path |  | KONYOK__GDN__TEST__GOLDEN, KONYOK_GDN_GOLDEN | Directory of full llama.cpp dumps. |
| gdn.test.golden_dir | path |  | KONYOK__GDN__TEST__GOLDEN_DIR, KONYOK_GOLDEN_DIR | Root of the large goldens (dumps under `gdn/`). |
| gpu.cb_ms | float |  | KONYOK__GPU__CB_MS, KONYOK_GPU_CB_MS | Target command buffer length, ms. |
| gpu.gap | float |  | KONYOK__GPU__GAP, KONYOK_GPU_GAP | Idle gap as a fraction of the busy time (clamped to 0..=4). |
| gpu.inflight | int 0..=9223372036854775807 |  | KONYOK__GPU__INFLIGHT, KONYOK_GPU_INFLIGHT | Command buffers in flight at most (at least 1). |
| gpu.polite | bool |  | KONYOK__GPU__POLITE, KONYOK_GPU_POLITE | Polite GPU use: two buffers in flight, short buffers, idle gaps (unset = off, except in gated test binaries, where konyok-backend turns it on unless `false`). |
| kernel.test.devices | text |  | KONYOK__KERNEL__TEST__DEVICES, KONYOK_KERNEL_DEVICES | Devices the kernel tests open, comma list of specs (unset or blank = every cube device). |
| kernels.force | list |  | KONYOK__KERNELS__FORCE | `site=kernel` pins, over the tuner and the rank. |
| kernels.knobs | list |  | KONYOK__KERNELS__KNOBS | `kernel.knob=value` pins of kernel knobs. |
| kernels.lock | text | off | KONYOK__KERNELS__LOCK | `plan.lock`: `off`, `auto` (the built-in lock that matches) or a file. |
| laya.l1_max_call_s | float |  | KONYOK__LAYA__L1_MAX_CALL_S, KONYOK_L1_MAX_CALL_S | Longest answered call the L1 corpus allows, s (unset = no limit). |
| laya.l1_report | path |  | KONYOK__LAYA__L1_REPORT, KONYOK_L1_REPORT | File the L1 corpus report is written to. |
| laya.models | path |  | KONYOK__LAYA__MODELS, KONYOK_MODELS_LAYA | HF cache root holding the Laya snapshot (bench, tests). |
| laya.profile | bool | false | KONYOK__LAYA__PROFILE, KONYOK_LAYA_PROFILE | Per-stage timings of each call. |
| mdf.dir | path |  | KONYOK__MDF__DIR, KONYOK_MDF_DIR | Directory of sidecar `<id>.mdf.yaml` files (layer 2). |
| mdf.embedded | one of prefer_rev, deny | prefer_rev | KONYOK__MDF__EMBEDDED | MDF embedded in the GGUF: `prefer_rev` or `deny`. |
| mdf.set | text |  | KONYOK__MDF__SET, KONYOK_MDF_SET | `path=value;...` overrides (layer 5). |
| mem.embed_resident | bool | true | KONYOK__MEM__EMBED_RESIDENT, KONYOK_EMBED_MMAP | Embedding table copied to RAM (`false` = rows from the mmap). |
| mem.expert_budget | text |  | KONYOK__MEM__EXPERT_BUDGET, KONYOK_EXPERT_BUDGET | Expert budget override: bytes or `24G`; `0` forces every expert resident. |
| mem.guard | bool | true | KONYOK__MEM__GUARD, KONYOK_MEM_GUARD | Admission guard on. |
| mem.guard_min_mib | int 0..=9223372036854775807 |  | KONYOK__MEM__GUARD_MIN_MIB, KONYOK_MEM_GUARD_MIN_MIB | Smallest load the guard checks, MiB. |
| mem.ledger | text |  | KONYOK__MEM__LEDGER, KONYOK_MEM_LEDGER | Cross-process ledger: a file, or `off`. |
| mem.load_persistent | bool | true | KONYOK__MEM__LOAD_PERSISTENT, KONYOK_LOAD_PERSISTENT | Keep loaded weights resident across reloads. |
| mem.pressure | text |  | KONYOK__MEM__PRESSURE, KONYOK_MEM_PRESSURE | Forced pressure level (the site keeps its parser). |
| mem.pressure_file | path |  | KONYOK__MEM__PRESSURE_FILE, KONYOK_MEM_PRESSURE_FILE | File holding the pressure level. |
| mem.reserve | text |  | KONYOK__MEM__RESERVE, KONYOK_MEM_RESERVE | RAM kept free (`16G`, `8192M`, `12%`, `0`; the site keeps its parser). |
| mem.trace | int 0..=2 | 0 | KONYOK__MEM__TRACE, KONYOK_MEM_TRACE | Memory trace: 0 off, 1 totals, 2 with device pools. |
| mem.upload_sync_mib | int 0..=1048576 | 256 | KONYOK__MEM__UPLOAD_SYNC_MIB, KONYOK_UPLOAD_SYNC_MIB | Sync uploads every this many MiB (0 = never). |
| numerics | one of default, exact, fast | default | KONYOK__NUMERICS | Kernel numerics: `exact` = decode calls keep the exact products (on Metal prompts are rounded all the same), `fast` = any kernel inside the quality gate. |
| ops.kernels.gemv_q8 | bool |  | KONYOK__OPS__KERNELS__GEMV_Q8, KONYOK_GEMV_Q8 | Q8_0 fast-mode GEMV (unset = on CUDA only); konyok-quant\'s `q8f::fast_on` reads it too. |
| ops.kernels.ngpt_plane | bool | true | KONYOK__OPS__KERNELS__NGPT_PLANE, KONYOK_NGPT_PLANE | The fused RMSNorm reduces over planes (`false`: shared memory). |
| ops.kernels.norm_gated_256 | bool | false | KONYOK__OPS__KERNELS__NORM_GATED_256, KONYOK_NORM_GATED_256 | The gated RMSNorm always runs 256 units per cube. |
| ops.kernels.norm_had_bpc | int 0..=9223372036854775807 |  | KONYOK__OPS__KERNELS__NORM_HAD_BPC, KONYOK_NORM_HAD_BPC | Hadamard blocks per cube of the norm + Hadamard kernel (unset = by rows). |
| ops.kernels.norm_pf | text |  | KONYOK__OPS__KERNELS__NORM_PF, KONYOK_NORM_PF | Norm prefetch: the column-prefetch depth (0-3; unset = 3), and `1` also issues every load of the Hadamard norm up front (each site keeps its reading). |
| ops.kernels.plain_acc | one of f32, f64 |  | KONYOK__OPS__KERNELS__PLAIN_ACC, KONYOK_PLAIN_ACC | Plain GEMM / GEMV accumulator (unset = by profile and runtime); konyok-quant and konyok-gdn read it. |
| ops.kernels.plain_gemv | text |  | KONYOK__OPS__KERNELS__PLAIN_GEMV, KONYOK_PLAIN_GEMV | Plain GEMV: `shared` (konyok-quant: the shared-memory kernel), `exact` / `f64` (the exact accumulator on CUDA too); each site keeps its words. |
| ops.kernels.q8_fuse | bool | true | KONYOK__OPS__KERNELS__Q8_FUSE, KONYOK_Q8_FUSE | Fused producers write Q8_1 codes where the Q8_0 fast GEMV runs. |
| ops.run.gdn_gates_gemv | bool | false | KONYOK__OPS__RUN__GDN_GATES_GEMV, KONYOK_GDN_GATES | GDN gate projections as separate GEMVs (`KONYOK_GDN_GATES=gemv`). |
| ops.run.graph_prep_steps | int 0..=9223372036854775807 | 2 | KONYOK__OPS__RUN__GRAPH_PREP_STEPS, KONYOK_GRAPH_PREP_STEPS | Eager steps between preparing and recording the graph (at least 1). |
| ops.run.graph_warmup | int 0..=9223372036854775807 | 2 | KONYOK__OPS__RUN__GRAPH_WARMUP, KONYOK_GRAPH_WARMUP | Eager persistent steps before the graph is prepared. |
| ops.run.kvq8_compose | bool | false | KONYOK__OPS__RUN__KVQ8_COMPOSE, KONYOK_KVQ8_COMPOSE | Q8 KV through the composed bricks (no fused kernel). |
| ops.run.moe_hostmap | bool | false | KONYOK__OPS__RUN__MOE_HOSTMAP, KONYOK_MOE_HOSTMAP | MoE expert ids mapped through the host. |
| ops.run.moe_ref | bool | false | KONYOK__OPS__RUN__MOE_REF, KONYOK_MOE | MoE through the reference path (`KONYOK_MOE=ref`). |
| ops.run.skip_normed | bool | true | KONYOK__OPS__RUN__SKIP_NORMED, KONYOK_SKIP_NORMED | Skip writing `normed` where nothing reads it (`false`: always write it). |
| ops.run.zeros_fresh | bool | false | KONYOK__OPS__RUN__ZEROS_FRESH, KONYOK_ZEROS_FRESH | Fresh zero buffers instead of reused ones (A/B). |
| pull.connections | text |  | KONYOK__PULL__CONNECTIONS, KONYOK_PULL_CONNECTIONS | Parallel connections per download. |
| pull.models_dir | text |  | KONYOK__PULL__MODELS_DIR, KONYOK_MODELS_DIR | Model cache directory (unset = `$XDG_CACHE_HOME/konyok/models`). |
| pull.no_foreign_cache | text |  | KONYOK__PULL__NO_FOREIGN_CACHE, KONYOK_NO_FOREIGN_CACHE | Do not reuse the Hugging Face / Ollama caches (1/true/yes/on). |
| pull.offline | text |  | KONYOK__PULL__OFFLINE, KONYOK_OFFLINE | No network: only what is cached (1/true/yes/on). |
| pull.ollama_registry | text |  | KONYOK__PULL__OLLAMA_REGISTRY, KONYOK_OLLAMA_REGISTRY | Ollama registry base URL. |
| quant.bench.all_shapes | bool | false | KONYOK__QUANT__BENCH__ALL_SHAPES, KONYOK_BENCH_ALL_SHAPES | Every bench shape, not only the default subset. |
| quant.bench.bw | bool | false | KONYOK__QUANT__BENCH__BW, KONYOK_BENCH_BW | Bandwidth-only bench. |
| quant.bench.copies | int 0..=9223372036854775807 |  | KONYOK__QUANT__BENCH__COPIES, KONYOK_BENCH_COPIES | Weight copies cycled per bench (unset = enough for 1 GiB). |
| quant.bench.dbg_gemm | text |  | KONYOK__QUANT__BENCH__DBG_GEMM, KONYOK_DBG_GEMM | Universal GEMM shape of the debug test (`GemmShape::parse`). |
| quant.bench.device | text |  | KONYOK__QUANT__BENCH__DEVICE, KONYOK_BENCH_DEVICE | Bench device (unset = the bench\'s own default). |
| quant.bench.host | bool | false | KONYOK__QUANT__BENCH__HOST, KONYOK_BENCH_HOST | Host-side bench. |
| quant.bench.kernels | text |  | KONYOK__QUANT__BENCH__KERNELS, KONYOK_BENCH_KERNELS | GEMV kernels to bench, comma list (`GemvKernel::parse`). |
| quant.bench.lmhead | bool | false | KONYOK__QUANT__BENCH__LMHEAD, KONYOK_BENCH_LMHEAD | The LM-head shape in the plain bench. |
| quant.bench.mmq | text |  | KONYOK__QUANT__BENCH__MMQ, KONYOK_BENCH_MMQ | MMQ shapes to bench, `;` list (`MmqShape::parse`). |
| quant.bench.multi | text |  | KONYOK__QUANT__BENCH__MULTI, KONYOK_BENCH_MULTI | Multi-weight groups to bench, comma list. |
| quant.bench.no_native | bool | false | KONYOK__QUANT__BENCH__NO_NATIVE, KONYOK_BENCH_NO_NATIVE | Skip the native kernels in the bench. |
| quant.bench.q8f | text |  | KONYOK__QUANT__BENCH__Q8F, KONYOK_BENCH_Q8F | Q8_0 fast-mode shapes to bench, `;` list (`Q8fShape::parse`). |
| quant.bench.rows | text |  | KONYOK__QUANT__BENCH__ROWS, KONYOK_BENCH_ROWS | Bench shapes `rowsxcols`, comma list. |
| quant.bench.shapes | text |  | KONYOK__QUANT__BENCH__SHAPES, KONYOK_BENCH_SHAPES | Bench shapes `rowsxcols`, comma list. |
| quant.bench.tiles | text |  | KONYOK__QUANT__BENCH__TILES, KONYOK_BENCH_TILES | Tensor-op tiles to bench, `;` list (`TopsTile::parse`). |
| quant.bench.tiny | bool | false | KONYOK__QUANT__BENCH__TINY, KONYOK_BENCH_TINY | Tiny shapes only. |
| quant.bench.tokens | int 0..=9223372036854775807 | 512 | KONYOK__QUANT__BENCH__TOKENS, KONYOK_BENCH_TOKENS | Prefill tokens of the GEMM benches. |
| quant.bench.what | text |  | KONYOK__QUANT__BENCH__WHAT, KONYOK_BENCH_WHAT | What to bench, comma list (unset = `gemv,gemm`). |
| quant.gemm.half_xt | bool | true | KONYOK__QUANT__GEMM__HALF_XT, KONYOK_HALF_XT | No effect; kept so that older configs start. |
| quant.gemm.i8_tile | text |  | KONYOK__QUANT__GEMM__I8_TILE, KONYOK_QGEMM_I8_TILE | Tile of the int8 tensor-op GEMM, `ra,rt,sg` (the site keeps its parser). |
| quant.gemm.mma | bool | false | KONYOK__QUANT__GEMM__MMA, KONYOK_QGEMM_MMA | Int8 MMA GEMM where the device has it. |
| quant.gemm.plain_tpt | int 1..=8 |  | KONYOK__QUANT__GEMM__PLAIN_TPT, KONYOK_PLAIN_TPT | Tokens per thread of the plain tensor-op GEMM (1, 2, 4, 8; unset = 1). |
| quant.gemm.q8_depth | int 0..=4 | 0 | KONYOK__QUANT__GEMM__Q8_DEPTH, KONYOK_Q8_DEPTH | Loads in flight of the Q8_0 fast GEMV (0 = the plain plane GEMV). |
| quant.gemm.q8_uni | text |  | KONYOK__QUANT__GEMM__Q8_UNI, KONYOK_Q8_UNI | Q8_0 launches on the portable kernels: `gemm`, `gemv` (comma list; unset = `gemm`). |
| quant.gemm.sg | bool | true | KONYOK__QUANT__GEMM__SG, KONYOK_QGEMM_SG | F32-mode GEMM on 8×8×8 f32 cooperative matrices where available. |
| quant.gemm.sg_tile | text |  | KONYOK__QUANT__GEMM__SG_TILE, KONYOK_QGEMM_SG_TILE | Tile of the f32 cooperative-matrix GEMM, `ft,fr,sg_t,sg_r` (the site keeps its parser). |
| quant.gemm.tops | text |  | KONYOK__QUANT__GEMM__TOPS, KONYOK_QGEMM_TOPS | Tensor-op GEMM: `int8`, `half`, `hilo`, `half-big`, `off` (`TopsSelect::parse`). |
| quant.gemm.tops_group | bool | true | KONYOK__QUANT__GEMM__TOPS_GROUP, KONYOK_QGEMM_TOPS_GROUP | One launch for a group of tensor-op GEMMs. |
| quant.gemm.tops_tile | text |  | KONYOK__QUANT__GEMM__TOPS_TILE, KONYOK_QGEMM_TOPS_TILE | Tensor-op GEMM tile (`TopsTile::parse`). |
| quant.gemm.tops_tile_long | text |  | KONYOK__QUANT__GEMM__TOPS_TILE_LONG, KONYOK_QGEMM_TOPS_TILE_LONG | Tensor-op GEMM tile for long K (`TopsTile::parse`). |
| quant.gemm.tops_v1 | bool | false | KONYOK__QUANT__GEMM__TOPS_V1, KONYOK_QGEMM_TOPS_V1 | The interleaved hi/lo tensor-op GEMM of r3-int1 (A/B). |
| quant.gemv.depth | int 1..=16 |  | KONYOK__QUANT__GEMV__DEPTH, KONYOK_QGEMV_DEPTH | Pair steps per loop iteration of the pair GEMV (1, 2, 4, 8, 16; unset = 1). |
| quant.gemv.force | text |  | KONYOK__QUANT__GEMV__FORCE, KONYOK_QGEMV | Forced GEMV kernel (`GemvKernel::parse`; unset or not understood = auto). |
| quant.gemv.ksplit | int 1..=16 |  | KONYOK__QUANT__GEMV__KSPLIT, KONYOK_QGEMV_KSPLIT | K slices per row group of the pair GEMV (1, 2, 4, 8, 16; unset = by shape). |
| quant.gemv.lv | bool | true | KONYOK__QUANT__GEMV__LV, KONYOK_QGEMV_LV | Two weight loads plus a scale shuffle per row and pair step (`lv`). |
| quant.gemv.pf_m | bool | false | KONYOK__QUANT__GEMV__PF_M, KONYOK_QGEMV_PF_M | Rolling prefetch in the multi-weight pair GEMV. |
| quant.gemv.pf_s | bool | true | KONYOK__QUANT__GEMV__PF_S, KONYOK_QGEMV_PF_S | Rolling prefetch in the single-weight pair GEMV. |
| quant.gemv.planes | int 1..=16 |  | KONYOK__QUANT__GEMV__PLANES, KONYOK_QGEMV_PLANES | Planes per cube of the pair GEMV (1, 2, 4, 8, 16; unset = 2). |
| quant.gemv.rpw4_from | int 0..=9223372036854775807 | 32768 | KONYOK__QUANT__GEMV__RPW4_FROM, KONYOK_QGEMV_RPW4_FROM | Rows from which the pair GEMV takes the reference rows per plane. |
| quant.gemv.rpw_mid_m | int 1..=8 |  | KONYOK__QUANT__GEMV__RPW_MID_M, KONYOK_QGEMV_RPW_MID_M | Rows per plane of the multi-weight pair GEMV below `rpw4_from` (1, 2, 4, 8; unset = 4). |
| quant.gemv.rpw_mid_s | int 1..=8 |  | KONYOK__QUANT__GEMV__RPW_MID_S, KONYOK_QGEMV_RPW_MID_S | Rows per plane of the single-weight pair GEMV below `rpw4_from` (1, 2, 4, 8; unset = 4). |
| quant.gemv.rpw_verify | int 1..=8 |  | KONYOK__QUANT__GEMV__RPW_VERIFY, KONYOK_QGEMV_RPW_VERIFY | Rows per plane of the pair GEMV for several tokens (1, 2, 4, 8; unset = 2). |
| quant.gemv.seg32 | bool | true | KONYOK__QUANT__GEMV__SEG32, KONYOK_QGEMV_SEG32 | 32-lane segments of wider planes run the plane GEMV. |
| quant.kq.cube | bool |  | KONYOK__QUANT__KQ__CUBE, KONYOK_KQ_CUBE | `#[cube]` ports: `true` every one, `false` none (hand MSL); unset = each path\'s default. |
| quant.kq.cube_db | bool | false | KONYOK__QUANT__KQ__CUBE_DB, KONYOK_KQ_CUBE_DB | Double-buffered stages of the `#[cube]` Q4_K GEMM where they fit. |
| quant.kq.dsk_const | bool | true | KONYOK__QUANT__KQ__DSK_CONST, KONYOK_DSK_CONST | DeepSeek GEMV tables in Metal `constant` memory. |
| quant.kq.dsk_gemv | text |  | KONYOK__QUANT__KQ__DSK_GEMV, KONYOK_DSK_GEMV | Forced DeepSeek GEMV config (`DskCfg::parse`). |
| quant.kq.dump_msl | path |  | KONYOK__QUANT__KQ__DUMP_MSL, KONYOK_KQ_DUMP_MSL | Directory the generated GEMM sources are written to (offline compile check). |
| quant.kq.gemv | text |  | KONYOK__QUANT__KQ__GEMV, KONYOK_KQ_GEMV | Forced `#[cube]` GEMV config (`GemvCfg::parse`). |
| quant.kq.msl_out | path |  | KONYOK__QUANT__KQ__MSL_OUT, KONYOK_KQ_MSL_OUT | Directory for the generated sources of the `kq_sources_generate` test. |
| quant.kq.nr_f32 | int 1..=8 | 2 | KONYOK__QUANT__KQ__NR_F32, KONYOK_KQ_NR_F32 | GEMV rows per simdgroup, F32. |
| quant.kq.nr_gen | int 1..=8 | 2 | KONYOK__QUANT__KQ__NR_GEN, KONYOK_KQ_NR_GEN | GEMV rows per simdgroup, the generic formats. |
| quant.kq.nr_mxfp4 | int 1..=8 | 2 | KONYOK__QUANT__KQ__NR_MXFP4, KONYOK_KQ_NR_MXFP4 | GEMV rows per simdgroup, MXFP4. |
| quant.kq.nr_q3k | int 1..=8 | 2 | KONYOK__QUANT__KQ__NR_Q3K, KONYOK_KQ_NR_Q3K | GEMV rows per simdgroup, Q3_K. |
| quant.kq.nr_q4k | int 1..=8 | 2 | KONYOK__QUANT__KQ__NR_Q4K, KONYOK_KQ_NR_Q4K | GEMV rows per simdgroup, Q4_K. |
| quant.kq.nr_q5k | int 1..=8 | 1 | KONYOK__QUANT__KQ__NR_Q5K, KONYOK_KQ_NR_Q5K | GEMV rows per simdgroup, Q5_K. |
| quant.kq.nr_q6k | int 1..=8 | 1 | KONYOK__QUANT__KQ__NR_Q6K, KONYOK_KQ_NR_Q6K | GEMV rows per simdgroup, Q6_K. |
| quant.kq.nr_q8 | int 1..=8 | 1 | KONYOK__QUANT__KQ__NR_Q8, KONYOK_KQ_NR_Q8 | GEMV rows per simdgroup, Q8_0. |
| quant.kq.nsg | int 1..=8 | 2 | KONYOK__QUANT__KQ__NSG, KONYOK_KQ_NSG | GEMV simdgroups per threadgroup. |
| quant.kq.nsg_ks | int 1..=8 | 4 | KONYOK__QUANT__KQ__NSG_KS, KONYOK_KQ_NSG_KS | GEMV simdgroups per threadgroup for K-split formats. |
| quant.kq.q8u2 | bool | false | KONYOK__QUANT__KQ__Q8U2, KONYOK_KQ_Q8U2 | Q8_0 GEMV: two blocks per iteration, all loads first. |
| quant.kq.q8v | bool | true | KONYOK__QUANT__KQ__Q8V, KONYOK_KQ_Q8V | Q8_0 GEMV loads a lane\'s quants as half-words (`false`: bytes). |
| quant.kq.sg_f32x | bool | false | KONYOK__QUANT__KQ__SG_F32X, KONYOK_KQ_SG_F32X | Metal 3 half GEMM reads raw f32 activations. |
| quant.kq.sg_tile | text |  | KONYOK__QUANT__KQ__SG_TILE, KONYOK_KQ_SG_TILE | Metal 3 GEMM tile (`TopsTile::parse`). |
| quant.kq.sg_wpad | int 0..=64 |  | KONYOK__QUANT__KQ__SG_WPAD, KONYOK_KQ_SG_WPAD | Halves of padding per staged weight row of the Metal 3 GEMM (multiple of 8; unset = 24). |
| quant.kq.sg_xpad | int 0..=64 |  | KONYOK__QUANT__KQ__SG_XPAD, KONYOK_KQ_SG_XPAD | Halves of padding per transposed activation row of the Metal 3 GEMM (multiple of 8; unset = 8). |
| quant.kq.sg_xt | bool | true | KONYOK__QUANT__KQ__SG_XT, KONYOK_KQ_SG_XT | Metal 3 GEMM transposes the activations. |
| quant.kq.splitk | int 1..=65536 |  | KONYOK__QUANT__KQ__SPLITK, KONYOK_KQ_SPLITK | Forced K splits of the Metal 3 GEMM on small grids (unset = 1). |
| quant.kq.stage | int 0..=4 | 4 | KONYOK__QUANT__KQ__STAGE, KONYOK_KQ_STAGE | Weight staging of the GEMM: 0 scalar, 1 vectorised, 2 constant (diagnostic), 3 vectorised 32 per thread, 4 the default. |
| quant.kq.tile | text |  | KONYOK__QUANT__KQ__TILE, KONYOK_KQ_TILE | GEMM tile (`TopsTile::parse`). |
| quant.moe.ctile | text |  | KONYOK__QUANT__MOE__CTILE, KONYOK_MOE_CTILE | Portable GEMM-id tile, `T,R,pt,pr,ks[,m,n,k]` (`GemmShape::parse`). |
| quant.moe.gemv | text |  | KONYOK__QUANT__MOE__GEMV, KONYOK_MOE_GEMV | Portable GEMV launch shape, `groups,rpc` (the site keeps its parser; unset = 4,2). |
| quant.moe.gemv_ps | int 0..=4 |  | KONYOK__QUANT__MOE__GEMV_PS, KONYOK_MOE_GEMV_PS | Down GEMV with the slots in parallel: rows per cube 1, 2, 4 (0 or unset = off). |
| quant.moe.gemv_su | int 1..=8 |  | KONYOK__QUANT__MOE__GEMV_SU, KONYOK_MOE_GEMV_SU | Down GEMV slots per load step: 1, 2, 4, 8 (unset = 1). |
| quant.moe.gridx | int 0..=9223372036854775807 |  | KONYOK__QUANT__MOE__GRIDX, KONYOK_MOE_GRIDX | Cap of the GEMM-id token-tile grid width (0 or unset = every tile). |
| quant.moe.int8 | bool |  | KONYOK__QUANT__MOE__INT8, KONYOK_MOE_INT8 | GEMM-id on int8 dots (unset = on Vulkan only; `false` = the exact half GEMM). |
| quant.moe.portable | bool | false | KONYOK__QUANT__MOE__PORTABLE, KONYOK_MOE_PORTABLE | The portable MoE kernels where the MSL ones would run. |
| quant.moe.q8_ctile | text |  | KONYOK__QUANT__MOE__Q8_CTILE, KONYOK_Q8_CTILE | Portable dense Q8_0 GEMM tile (`GemmShape::parse`). |
| quant.moe.q8_direct | bool | true | KONYOK__QUANT__MOE__Q8_DIRECT, KONYOK_Q8_DIRECT | Dense Q8_0 GEMM stores fragments straight to the output (`false`: through shared memory). |
| quant.moe.q8s | text |  | KONYOK__QUANT__MOE__Q8S, KONYOK_MOE_Q8S | Q8S GEMM-id shapes `t,tm[,t2,tm2]`, or `0` = off (the site keeps its parser). |
| quant.moe.q8s_bps | bool | false | KONYOK__QUANT__MOE__Q8S_BPS, KONYOK_MOE_Q8S_BPS | Q8S GEMM-id stages one 256-value block at a time for K = 512. |
| quant.moe.q8vec | bool | true | KONYOK__QUANT__MOE__Q8VEC, KONYOK_MOE_Q8VEC | 128-bit weight staging of the int8 GEMM-id where blocks are aligned. |
| quant.moe.qtile | text |  | KONYOK__QUANT__MOE__QTILE, KONYOK_MOE_QTILE | Int8 GEMM-id tile `T,R,ks[,tm]` (the site keeps its parser). |
| quant.moe.rt | int 0..=9223372036854775807 |  | KONYOK__QUANT__MOE__RT, KONYOK_MOE_RT | Token tile rows of the GEMM-id (unset = by the expected count). |
| quant.moe.sg_tile | text |  | KONYOK__QUANT__MOE__SG_TILE, KONYOK_MOE_SG_TILE | Metal 3 GEMM-id tile, `ra,rt,sg[,ks]` (`TopsTile::parse`). |
| quant.moe.tile | text |  | KONYOK__QUANT__MOE__TILE, KONYOK_MOE_TILE | GEMM-id tile (`TopsTile::parse`). |
| quant.plain.gemm | text |  | KONYOK__QUANT__PLAIN__GEMM, KONYOK_PLAIN_GEMM | Plain GEMM path: `cubek`, `exact` / `f64`, `tiled`, `tiled16`, `reg` (unset = by runtime). |
| quant.plain.gemm_q8 | bool |  | KONYOK__QUANT__PLAIN__GEMM_Q8, KONYOK_GEMM_Q8 | Prefill GEMM on int8 activations (unset = on CUDA with the int8 MMA, and in place of the universal GEMM on Metal 4 tensor ops; `exact` = off). |
| quant.plain.many | bool | true | KONYOK__QUANT__PLAIN__MANY, KONYOK_PLAIN_MANY | Several plain weights in one launch. |
| quant.plain.mmq | text |  | KONYOK__QUANT__PLAIN__MMQ, KONYOK_MMQ | Int8 MMA GEMM launch shape (`MmqShape::parse`). |
| quant.plain.q8f | text |  | KONYOK__QUANT__PLAIN__Q8F, KONYOK_Q8F | Q8_0 fast-mode GEMV shape (`Q8fShape::parse`). |
| quant.plain.skinny | bool | true | KONYOK__QUANT__PLAIN__SKINNY, KONYOK_SKINNY | The skinny GEMM for few tokens. |
| quant.plain.uni_f16 | bool | true | KONYOK__QUANT__PLAIN__UNI_F16, KONYOK_UNI_F16 | Universal kernels use hardware f16 where supported (`false`: the int path). |
| quant.plain.uni_gemm | text |  | KONYOK__QUANT__PLAIN__UNI_GEMM, KONYOK_UNI_GEMM | Forced universal GEMM shape (`GemmShape::parse`). |
| quant.plain.uni_gemv | text |  | KONYOK__QUANT__PLAIN__UNI_GEMV, KONYOK_UNI_GEMV | Forced universal GEMV shape (`GemvShape::parse`). |
| quant.plain.uni_tune | bool | true | KONYOK__QUANT__PLAIN__UNI_TUNE, KONYOK_UNI_TUNE | The universal kernels\' shapes are tuned. |
| quant.plain.universal | text |  | KONYOK__QUANT__PLAIN__UNIVERSAL, KONYOK_UNIVERSAL | Universal kernel selection (`UniSelect::parse`; unset = auto). |
| spec.adaptive | bool | false | KONYOK__SPEC__ADAPTIVE | Draft length follows acceptance. |
| spec.min_accept | float | 0.45 | KONYOK__SPEC__MIN_ACCEPT | Acceptance below which drafting pauses. |
| spec.mode | one of off, mtp, drafter, ngram, auto | off | KONYOK__SPEC__MODE | Draft source. |
| spec.n_max | int 1..=7 | 3 | KONYOK__SPEC__N_MAX | Draft tokens per verify at most. |
| spec.n_min | int 1..=7 | 1 | KONYOK__SPEC__N_MIN | Draft tokens per verify at least. |
| spec.ngram_max | int 1..=64 | 9 | KONYOK__SPEC__NGRAM_MAX | Match length from which `n_max` tokens are drafted. |
| spec.ngram_min | int 1..=64 | 3 | KONYOK__SPEC__NGRAM_MIN | Shortest n-gram suffix match that drafts. |
| spec.p_min | float | 0.0 | KONYOK__SPEC__P_MIN | Least draft probability to keep drafting. |
| spec.retry_after | int 0..=1048576 | 96 | KONYOK__SPEC__RETRY_AFTER | Tokens drafting stays off after the gate closes (0: off for the request). |
| spec.window | int 1..=4096 | 12 | KONYOK__SPEC__WINDOW | Drafted tokens the acceptance is measured over. |
| testkit.fake_exit_ms | int 0..=9223372036854775807 |  | KONYOK__TESTKIT__FAKE_EXIT_MS, KONYOK_FAKE_UPSTREAM_EXIT_MS | Fake upstream: ms after which it exits. |
| testkit.fake_port | int 0..=65535 |  | KONYOK__TESTKIT__FAKE_PORT, KONYOK_FAKE_UPSTREAM_PORT | Port the fake upstream serves on (unset = not a fake upstream process). |
| testkit.fake_ready_ms | int 0..=9223372036854775807 |  | KONYOK__TESTKIT__FAKE_READY_MS, KONYOK_FAKE_UPSTREAM_READY_MS | Fake upstream: ms before it answers health checks. |
| testkit.fake_stats | path |  | KONYOK__TESTKIT__FAKE_STATS, KONYOK_FAKE_UPSTREAM_STATS | Fake upstream: file its request counts are written to. |
| testkit.fixtures_update | bool | false | KONYOK__TESTKIT__FIXTURES_UPDATE, KONYOK_FIXTURES_UPDATE | Rewrite the header fixtures from the current output. |
| testkit.golden_dir | path |  | KONYOK__TESTKIT__GOLDEN_DIR, KONYOK_GOLDEN_DIR | Large goldens, never committed (empty = none). |
| testkit.mdf_resolve_ggufs | text |  | KONYOK__TESTKIT__MDF_RESOLVE_GGUFS, KONYOK_MDF_RESOLVE_GGUFS | GGUFs the MDF conformance resolves, `:` list. |
| testkit.models_bonsai | path |  | KONYOK__TESTKIT__MODELS_BONSAI, KONYOK_MODELS_BONSAI | Directory holding the bonsai GGUF. |
| testkit.models_laya | path |  | KONYOK__TESTKIT__MODELS_LAYA, KONYOK_MODELS_LAYA | HF cache root holding the Laya snapshot. |
| testkit.real_gguf | text |  | KONYOK__TESTKIT__REAL_GGUF, KONYOK_REAL_GGUF | Real GGUFs for the chat template test, `:` list. |
| testkit.test_cube_device | text |  | KONYOK__TESTKIT__TEST_CUBE_DEVICE, KONYOK_TEST_CUBE_DEVICE | Cube device of the conformance and claim tests (unset = each test\'s default). |
| testkit.test_devices | text |  | KONYOK__TESTKIT__TEST_DEVICES, KONYOK_TEST_DEVICES | Extra conformance devices, comma list. |
| tune.cache | text |  | KONYOK__TUNE__CACHE, KONYOK_TUNE_CACHE | Tuner DB: unset/`0` = none, `1` = `~/.cache/konyok/tune`, else a directory (the site keeps its parser). |
| tune.cold | bool | true | KONYOK__TUNE__COLD, KONYOK_COLD_TUNE | Tune with cold caches. |
| tune.cold_mb | int 0..=65536 | 256 | KONYOK__TUNE__COLD_MB, KONYOK_TUNE_COLD_MB | Weight copies cycled to defeat caches, MiB. |
| tune.debug | bool | false | KONYOK__TUNE__DEBUG, KONYOK_TUNE_DEBUG | Print every candidate\'s time. |
| tune.flush_mb | int 0..=65536 | 64 | KONYOK__TUNE__FLUSH_MB, KONYOK_TUNE_FLUSH_MB | Cache flush buffer between reps, MiB (0 = copies instead). |
| tune.reps | int 0..=240 | 0 | KONYOK__TUNE__REPS, KONYOK_TUNE_REPS | Timed reps per candidate (0 = auto: 15 with a flush, else 5). |
