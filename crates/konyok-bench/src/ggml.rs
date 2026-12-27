// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! llama.cpp/ggml's own Metal GEMV kernels as the reference column, on the same buffers.
//!
//! The source is llama.cpp's `ggml/src/ggml-metal/kernels/mul_mv.metal` from a llama.cpp checkout
//! (`KONYOK_GGML_SRC`, default `~/src/llama.cpp`: llama.cpp-hh, the build llama-swap serves,
//! which also has PQ2_0 / Q2_0), its quoted includes inlined (as
//! `tools/mv-metal-bench/inline_ggml.py` on the dsk-kernels branch does), then specialised the way
//! `ggml_metal_library_get_pipeline_mul_mv` specialises it:
//!
//! * the function constants (`FC_mul_mv_nsg`, `_ne12`, `_r2`, `_r3`) become `constexpr` values
//!   (CubeCL's MSL passthrough sets no function constants);
//! * the kernel arguments (`ggml_metal_kargs_mul_mv{,_id}`, set with `setBytes` by ggml) travel in
//!   the info buffer and are copied into a thread-local struct;
//! * the threadgroup memory ggml sizes on the host (`smem`) is a static threadgroup array of the
//!   same size;
//! * a small wrapper kernel calls ggml's `kernel_mul_mv_<type>_f32_impl<N_R0_<TYPE>>` (the body of
//!   ggml's own kernel), and for MoE replays `kernel_mul_mv_id`'s routing (verbatim, MIT) around it.
//!
//! Grid and threadgroup sizes are ggml's (`ggml_metal_op_mul_mat` / `_mul_mat_id`): `32 · nsg`
//! threads, `rows / (nr0 · nsg)` threadgroups (`rows / nr0` for Q8_0), one grid layer per token or
//! per routed slot. Explicit `template [[host_name(…)]]` instantiations of the other kernels are
//! dropped before compiling (they are most of the compile time and unused here).

use crate::formats::Fmt;
use cubecl::ir::{UIntKind, metadata::Info, settings::Dim3};
use cubecl::prelude::*;
use cubecl::server::{Handle, KernelArguments, MetadataBindingInfo};
use konyok_backend::cubecl;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// The llama.cpp source tree the reference kernels are compiled from.
pub fn src_root() -> PathBuf {
    if let Some(p) = &crate::knobs::bench::get().ggml_src {
        return p.clone();
    }
    let home = konyok_config::foreign("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join("src/llama.cpp")
}

/// A kernel file of llama.cpp's Metal source with its quoted includes inlined, and the explicit
/// `template [[host_name("…")]] kernel … f<…>;` instantiations taken out (`(host name, line)`).
struct Inlined {
    text: String,
    instances: Vec<(String, String)>,
}

fn inline(root: &std::path::Path, file: &str, prelude: &str) -> Result<Inlined, String> {
    let dirs = [
        root.join("ggml/src/ggml-metal/kernels"),
        root.join("ggml/src/ggml-metal"),
        root.join("ggml/src"),
        root.join("ggml/include"),
    ];
    let find = |name: &str| dirs.iter().map(|d| d.join(name)).find(|p| p.exists());
    fn emit(
        path: &std::path::Path,
        find: &dyn Fn(&str) -> Option<PathBuf>,
        seen: &mut Vec<PathBuf>,
        out: &mut Inlined,
    ) -> Result<(), String> {
        if seen.iter().any(|p| p == path) {
            return Ok(());
        }
        seen.push(path.to_path_buf());
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for line in text.lines() {
            let t = line.trim_start();
            if let Some(rest) = t
                .strip_prefix("#include \"")
                .or_else(|| t.strip_prefix("#include\""))
            {
                let name = rest.split('"').next().unwrap_or_default();
                let p = find(name).ok_or_else(|| format!("include {name} not found"))?;
                emit(&p, find, seen, out)?;
            } else if t.starts_with("#pragma once") {
                continue;
            } else if let Some(rest) = t.strip_prefix("template [[host_name(\"") {
                let name = rest.split('"').next().unwrap_or_default().to_string();
                out.instances.push((name, t.to_string()));
            } else {
                out.text.push_str(line);
                out.text.push('\n');
            }
        }
        Ok(())
    }
    let main =
        find(file).ok_or_else(|| format!("{}: no ggml-metal/kernels/{file}", root.display()))?;
    let mut out = Inlined {
        text: format!("{prelude}#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n"),
        instances: Vec::new(),
    };
    emit(&main, &find, &mut Vec::new(), &mut out)?;
    Ok(out)
}

/// The inlined `mul_mv.metal`, or why it is not available.
pub fn mul_mv_source() -> Result<&'static str, String> {
    static SRC: OnceLock<Result<Inlined, String>> = OnceLock::new();
    SRC.get_or_init(|| inline(&src_root(), "mul_mv.metal", ""))
        .as_ref()
        .map(|i| i.text.as_str())
        .map_err(|e| e.clone())
}

/// Whether the reference GEMM is ggml's classic simdgroup 8×8 `kernel_mul_mm` (64 × 32 tiles, the
/// kernel ggml runs on M1–M4 and wherever `GGML_METAL_TENSOR_DISABLE` is set) instead of the
/// tensor-API one: the same variable as ggml's, read once.
pub fn mm_classic() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| konyok_config::foreign("GGML_METAL_TENSOR_DISABLE").is_some())
}

/// The prefill GEMM's source, inlined, with the kernel made an ordinary function (the wrapper is
/// the kernel), its instantiations, and the kernel's name. Tensor API (`GGML_METAL_HAS_TENSOR`, as
/// ggml compiles it on an M5/M6): llama.cpp ≥ v1.1.0 keeps it in `mul_mm_tensor.metal` as
/// `kernel_mul_mm_tensor` (`mul_mm.metal`'s `kernel_mul_mm` there is the classic simdgroup 8×8
/// kernel, 64 × 32 tiles: launching it on the tensor kernel's 64 × 128 grid computes a quarter of
/// the output); older trees have it in `mul_mm.metal` as `kernel_mul_mm`. Classic
/// ([`mm_classic`]): `mul_mm.metal`'s `kernel_mul_mm` without `GGML_METAL_HAS_TENSOR`.
fn mul_mm_source(classic: bool) -> Result<&'static (Inlined, &'static str), String> {
    static SRC: OnceLock<Result<(Inlined, &'static str), String>> = OnceLock::new();
    static CLASSIC: OnceLock<Result<(Inlined, &'static str), String>> = OnceLock::new();
    let cell = if classic { &CLASSIC } else { &SRC };
    cell.get_or_init(|| {
        let root = src_root();
        let split = root.join("ggml/src/ggml-metal/kernels/mul_mm_tensor.metal");
        let (file, func, def) = if classic {
            ("mul_mm.metal", "kernel_mul_mm", "")
        } else if split.exists() {
            (
                "mul_mm_tensor.metal",
                "kernel_mul_mm_tensor",
                "#define GGML_METAL_HAS_TENSOR 1\n",
            )
        } else {
            (
                "mul_mm.metal",
                "kernel_mul_mm",
                "#define GGML_METAL_HAS_TENSOR 1\n",
            )
        };
        let mut i = inline(&root, file, def)?;
        let sig = format!("kernel void {func}(");
        let mut text = String::with_capacity(i.text.len());
        let mut in_sig = false;
        for line in i.text.lines() {
            let mut l = line.to_string();
            if l.trim_start().starts_with(&sig) {
                l = l.replacen("kernel void", "void", 1);
                in_sig = true;
            }
            if in_sig {
                while let (Some(a), Some(b)) = (l.find("[["), l.find("]]")) {
                    if b < a {
                        break;
                    }
                    l.replace_range(a..b + 2, "");
                }
                l = l.replace(
                    "constant ggml_metal_kargs_mul_mm & args",
                    "thread const ggml_metal_kargs_mul_mm & args",
                );
                if l.contains('{') {
                    in_sig = false;
                }
            }
            text.push_str(&l);
            text.push('\n');
        }
        i.text = text;
        Ok((i, func))
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// `constant T FC_x [[function_constant(…)]];` → `constexpr constant T FC_x = v;`: `nsg` for
/// `FC_mul_mv_nsg`, 1 for the batch broadcast constants (`_ne12`, `_ne13`, `_r2`, `_r3`), the
/// value in `flags` for a named bool, else false / 0.
fn specialise(src: &str, nsg: usize, flags: &[(&str, bool)]) -> String {
    let mut out = String::with_capacity(src.len() + 1024);
    for line in src.lines() {
        if line.contains("[[function_constant(") && line.trim_start().starts_with("constant ") {
            let decl = line.split("[[").next().unwrap_or_default().trim();
            let mut parts = decl.split_whitespace().skip(1);
            let (ty, name) = (
                parts.next().unwrap_or("short"),
                parts.next().unwrap_or("FC_unknown"),
            );
            let value = if name == "FC_mul_mv_nsg" {
                nsg.to_string()
            } else if ["_ne12", "_ne13", "_r2", "_r3"]
                .iter()
                .any(|s| name.ends_with(s))
            {
                "1".into()
            } else if let Some(&(_, v)) = flags.iter().find(|(n, _)| *n == name) {
                v.to_string()
            } else if ty == "bool" {
                "false".into()
            } else {
                "0".into()
            };
            out.push_str(&format!("constexpr constant {ty} {name} = {value};\n"));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// ggml's launch parameters for a format's GEMV (`ggml_metal_library_get_pipeline_mul_mv`).
#[derive(Debug, Clone, Copy)]
pub struct MvParams {
    pub nsg: usize,
    pub nr0: usize,
    /// Threadgroup memory, bytes.
    pub smem: usize,
    /// Rows per threadgroup (`nr0`, or `nr0 · nsg` except for Q8_0).
    pub rows_per_tg: usize,
}

/// The `N_R0_*` / `N_SG_*` constants of llama.cpp's `ggml-metal-impl.h` for `f`.
pub fn mv_params(f: Fmt) -> MvParams {
    let (nr0, nsg, smem) = match f {
        Fmt::Pq2_0 | Fmt::Q2_0 => (8, 2, 0),
        Fmt::Q8_0 => (2, 4, 32 * 4 * 2),
        Fmt::Mxfp4 => (2, 2, 32 * 4),
        Fmt::Q4K | Fmt::Q5K | Fmt::Q6K => (2, 2, 0),
        Fmt::Iq3Xxs => (4, 2, 256 * 4 + 128),
        Fmt::Q3K => (2, 2, 0),
        Fmt::Iq2Xxs => (4, 2, 256 * 8 + 128),
        Fmt::Iq2Xs => (4, 2, 512 * 8 + 128),
        Fmt::Iq2S => (4, 2, 0),
        Fmt::Iq3S => (4, 2, 512 * 4),
    };
    let rows_per_tg = if f == Fmt::Q8_0 { nr0 } else { nr0 * nsg };
    MvParams {
        nsg,
        nr0,
        smem,
        rows_per_tg,
    }
}

/// A hand-written MSL kernel launched through CubeCL's precompiled-source path (the same
/// mechanism as `konyok_quant::cube::tensor_ops`): `key` identifies it in CubeCL's cache.
#[derive(Clone)]
struct Msl {
    key: String,
    entry: String,
    source: Arc<String>,
    threads: u32,
}

impl Msl {
    /// Launch over `grid` with `buffers` bound in order, then `info` as the info buffer.
    fn launch<const COUNT: usize>(
        &self,
        client: &cubecl::client::Client,
        grid: CubeCount,
        buffers: [&Handle; COUNT],
        info: Vec<u64>,
    ) {
        let arguments = buffers
            .into_iter()
            .fold(KernelArguments::new(), |arguments, buffer| {
                arguments.with_buffer(buffer.clone().binding())
            })
            .with_info(MetadataBindingInfo::custom(info));
        client.launch(Box::new(self.clone()), grid, arguments);
    }
}

impl std::fmt::Debug for Msl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Msl({})", self.key)
    }
}

impl KernelMetadata for Msl {
    fn name(&self) -> &'static str {
        "ggml_reference"
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .info(self.key.clone())
            .cube_dim(CubeDim::new_1d(self.threads).into())
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for Msl {
    fn define(&self) -> KernelDefinition {
        let mut settings = KernelSettings::new(
            Dim3::from(CubeDim::new_1d(self.threads)),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        settings.kernel_name = self.entry.clone();
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: (*self.source).clone(),
            entrypoint_name: self.entry.clone(),
            lang: "msl",
        })
    }
}

/// C struct packing (natural alignment), as the kernel reads `ggml_metal_kargs_*`.
#[derive(Default)]
struct Packed(Vec<u8>);

impl Packed {
    fn align(&mut self, a: usize) {
        while !self.0.len().is_multiple_of(a) {
            self.0.push(0);
        }
    }
    fn i16(&mut self, v: i64) -> &mut Self {
        self.align(2);
        self.0.extend((v as i16).to_le_bytes());
        self
    }
    fn i32(&mut self, v: usize) -> &mut Self {
        self.align(4);
        self.0.extend((v as i32).to_le_bytes());
        self
    }
    fn u64(&mut self, v: usize) -> &mut Self {
        self.align(8);
        self.0.extend((v as u64).to_le_bytes());
        self
    }
    fn words(&mut self) -> Vec<u64> {
        self.align(8);
        self.0
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect()
    }
}

/// The parameters both dense wrapper kernels start with: weights, activations, output, the info
/// buffer and the threadgroup position.
const DENSE_PARAMETERS: &str = r"        device const char * src0 [[buffer(0)]],
        device const char * src1 [[buffer(1)]],
        device       char * dst  [[buffer(2)]],
        device const ulong * info [[buffer(3)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
";

/// One format's reference GEMV (`konyok_ggml_mv`) and expert-indexed GEMV (`konyok_ggml_mv_id`).
#[derive(Debug, Clone)]
pub struct Mv {
    fmt: Fmt,
    p: MvParams,
    mv: Msl,
    mv_id: Msl,
}

#[allow(
    clippy::too_many_arguments,
    reason = "the operands and shape of one launch"
)]
impl Mv {
    /// The kernels for `fmt`, or why there is no reference (no llama.cpp source).
    pub fn new(fmt: Fmt) -> Result<Mv, String> {
        let base = mul_mv_source()?;
        let p = mv_params(fmt);
        let (t, tu) = (fmt.ggml_name(), fmt.ggml_upper());
        let threads = 32 * p.nsg;
        let sm16 = p.smem.div_ceil(16).max(1);
        let wrappers = format!(
            r#"
[[max_total_threads_per_threadgroup({threads})]] kernel void konyok_ggml_mv(
{DENSE_PARAMETERS}        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float4 konyok_shmem[{sm16}];
    const ggml_metal_kargs_mul_mv args = *((device const ggml_metal_kargs_mul_mv *) info);
    kernel_mul_mv_{t}_f32_impl<N_R0_{tu}>(args, src0, src1, dst, (threadgroup char *) konyok_shmem, tgpig, tiisg, sgitg);
}}
[[max_total_threads_per_threadgroup({threads})]] kernel void konyok_ggml_mv_id(
        device const char * src0s [[buffer(0)]],
        device const char * src1  [[buffer(1)]],
        device       char * dst   [[buffer(2)]],
        device const char * ids   [[buffer(3)]],
        device const ulong * info [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float4 konyok_shmem[{sm16}];
    const ggml_metal_kargs_mul_mv_id args = *((device const ggml_metal_kargs_mul_mv_id *) info);
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;
    tgpig.z = 0;
    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];
    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;
    const int64_t i1 = idx;
    const int64_t i2 = i12;
    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;
    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);
    ggml_metal_kargs_mul_mv args0 = {{
        args.ne00, args.ne01, 1, args.nb00, args.nb01, args.nb02, args.nb02,
        args.ne10, 1, 1, args.nb10, args.nb11, args.nb12, args.nb12,
        args.ne0, 1, args.nr0, 1, 1,
    }};
    mmv_fn<kernel_mul_mv_{t}_f32_impl<N_R0_{tu}>>(args0, src0_cur, src1_cur, dst_cur, (threadgroup char *) konyok_shmem, tgpig, tiitg, tiisg, sgitg);
}}
"#
        );
        let source = Arc::new(format!("{}{wrappers}", specialise(base, p.nsg, &[])));
        let key = format!("ggml-mv-{t}-nsg{}-{}", p.nsg, fnv(&source));
        let k = |entry: &str| Msl {
            key: format!("{key}-{entry}"),
            entry: entry.into(),
            source: source.clone(),
            threads: threads as u32,
        };
        Ok(Mv {
            fmt,
            p,
            mv: k("konyok_ggml_mv"),
            mv_id: k("konyok_ggml_mv_id"),
        })
    }
    pub fn params(&self) -> MvParams {
        self.p
    }
    /// ggml's `ggml_metal_kargs_mul_mv` of a dense launch.
    fn arguments(&self, rows: usize, cols: usize, tokens: usize) -> Vec<u64> {
        let rb = self.fmt.row_bytes(cols);
        Packed::default()
            .i32(cols)
            .i32(rows)
            .i32(1)
            .u64(self.fmt.block_bytes())
            .u64(rb)
            .u64(rb * rows)
            .u64(rb * rows)
            .i32(cols)
            .i32(tokens)
            .i32(1)
            .u64(4)
            .u64(4 * cols)
            .u64(4 * cols * tokens)
            .u64(4 * cols * tokens)
            .i32(rows)
            .i32(tokens)
            .i32(self.p.nr0)
            .i16(1)
            .i16(1)
            .words()
    }
    /// `out[t·rows + r] = Σ_c W[r, c]·x[t, c]`: `w` rows of `fmt` blocks (row r at r · row_bytes),
    /// `x` `[tokens, cols]` f32, `out` `[tokens, rows]` f32.
    pub fn launch(
        &self,
        client: &cubecl::client::Client,
        w: &Handle,
        x: &Handle,
        out: &Handle,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) {
        let grid = CubeCount::Static(rows.div_ceil(self.p.rows_per_tg) as u32, tokens as u32, 1);
        let info = self.arguments(rows, cols, tokens);
        self.mv.launch(client, grid, [w, x, out], info);
    }
    /// The expert-indexed GEMV (`kernel_mul_mv_id`): `bank` holds `experts` matrices of
    /// `rows × cols` back to back; `ids` `[tokens, k]` i32; `x` `[tokens, x_rows, cols]` with
    /// `x_rows` = 1 (every slot reads the token's row) or `k` (one row per slot); `out` `[tokens,
    /// k, rows]` f32.
    pub fn launch_id(
        &self,
        client: &cubecl::client::Client,
        bank: &Handle,
        x: &Handle,
        out: &Handle,
        ids: &Handle,
        rows: usize,
        cols: usize,
        experts: usize,
        k: usize,
        tokens: usize,
        x_per_slot: bool,
    ) {
        let rb = self.fmt.row_bytes(cols);
        let x_rows = if x_per_slot { k } else { 1 };
        let info = Packed::default()
            .i32(k)
            .i32(tokens)
            .u64(4 * k)
            .i32(cols)
            .i32(rows)
            .i32(experts)
            .u64(self.fmt.block_bytes())
            .u64(rb)
            .u64(rb * rows)
            .i32(cols)
            .i32(x_rows)
            .i32(tokens)
            .i32(1)
            .u64(4)
            .u64(4 * cols)
            .u64(4 * cols * x_rows)
            .i32(rows)
            .i32(k)
            .u64(4 * rows)
            .i32(self.p.nr0)
            .words();
        let grid = CubeCount::Static(
            rows.div_ceil(self.p.rows_per_tg) as u32,
            1,
            (k * tokens) as u32,
        );
        self.mv_id.launch(client, grid, [bank, x, out, ids], info);
    }
}
/// ggml's prefill GEMM (`kernel_mul_mm_<type>_f32`, the Metal 4 tensor-API path ggml takes on
/// an M5: 64 rows × 128 tokens per threadgroup of 4 simdgroups, 4 KiB of threadgroup memory),
/// for one shape (its boundary-check constants are compiled in).
#[derive(Debug, Clone)]
pub struct Mm {
    fmt: Fmt,
    /// Tokens per threadgroup.
    nrb: usize,
    k: Msl,
}
/// Rows and tokens per threadgroup of the tensor-API `kernel_mul_mm` (`NRA`, `NRB`).
const MM_NRA: usize = 64;
const MM_NRB: usize = 128;
/// Tokens per threadgroup of the classic kernel (rows: [`MM_NRA`] too).
const MM_NRB_CLASSIC: usize = 32;
#[allow(
    clippy::too_many_arguments,
    reason = "the operands and shape of one launch"
)]
impl Mm {
    /// The kernel for one shape, or why there is no reference. The instantiation
    /// (`template [[host_name("…")]] kernel mul_mm_t kernel_mul_mm<ARGS>;`) gives the template
    /// arguments. Threadgroup memory is ggml's host size: `NRA · 32` halves for the tensor kernel;
    /// 4096 + 2048 bytes for the classic one, 8192 with `bc_out`.
    pub fn new(fmt: Fmt, rows: usize, cols: usize, tokens: usize) -> Result<Mm, String> {
        let classic = mm_classic();
        let nrb = if classic { MM_NRB_CLASSIC } else { MM_NRB };
        let (src, func) = mul_mm_source(classic)?;
        let t = fmt.ggml_name();
        let host = format!("{func}_{t}_f32");
        let inst = src
            .instances
            .iter()
            .find(|(n, _)| *n == host)
            .map(|(_, l)| l)
            .ok_or_else(|| format!("{host}: not in this llama.cpp's mul_mm.metal"))?;
        let targs = inst
            .split_once(&format!("{func}<"))
            .and_then(|(_, r)| r.rsplit_once(">;"))
            .map(|(a, _)| a.to_string())
            .ok_or_else(|| format!("{host}: cannot parse `{inst}`"))?;
        let bc_inp = !cols.is_multiple_of(32);
        let bc_out = !rows.is_multiple_of(MM_NRA) || !tokens.is_multiple_of(nrb);
        let smem16 = if classic {
            if bc_out { 8192 } else { 6144 }
        } else {
            MM_NRA * 32 * 2
        } / 16;
        let wrapper = format!(
            r#"
[[max_total_threads_per_threadgroup(128)]] kernel void konyok_ggml_mm(
{DENSE_PARAMETERS}        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float4 konyok_shmem[{smem16}];
    const ggml_metal_kargs_mul_mm args = *((device const ggml_metal_kargs_mul_mm *) info);
    {func}<{targs}>(args, src0, src1, dst, (threadgroup char *) konyok_shmem, tgpig, tiitg, sgitg);
}}
"#
        );
        let source = Arc::new(format!(
            "{}{wrapper}",
            specialise(
                &src.text,
                0,
                &[("FC_mul_mm_bc_inp", bc_inp), ("FC_mul_mm_bc_out", bc_out)]
            )
        ));
        let key = format!("ggml-mm-{t}-{}", fnv(&source));
        Ok(Mm {
            fmt,
            nrb,
            k: Msl {
                key,
                entry: "konyok_ggml_mm".into(),
                source,
                threads: 128,
            },
        })
    }
    /// ggml's `ggml_metal_kargs_mul_mm`.
    fn arguments(&self, rows: usize, cols: usize, tokens: usize) -> Vec<u64> {
        let rb = self.fmt.row_bytes(cols);
        Packed::default()
            .i32(cols)
            .i32(1)
            .u64(rb)
            .u64(rb * rows)
            .u64(rb * rows)
            .i32(1)
            .u64(4)
            .u64(4 * cols)
            .u64(4 * cols * tokens)
            .u64(4 * cols * tokens)
            .i32(rows)
            .i32(tokens)
            .i16(1)
            .i16(1)
            .words()
    }
    /// `out[t·rows + r] = Σ_c W[r, c]·x[t, c]` (ggml's `mul_mm`: half operands, f32 accumulation).
    pub fn launch(
        &self,
        client: &cubecl::client::Client,
        w: &Handle,
        x: &Handle,
        out: &Handle,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) {
        let info = self.arguments(rows, cols, tokens);
        let grid = CubeCount::Static(
            tokens.div_ceil(self.nrb) as u32,
            rows.div_ceil(MM_NRA) as u32,
            1,
        );
        self.k.launch(client, grid, [w, x, out], info);
    }
}
fn fnv(s: &str) -> String {
    let h = s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    format!("{h:016x}")
}