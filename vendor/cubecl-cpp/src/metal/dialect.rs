use super::arch::MetalArchitecture;
use crate::shared::{CppValue, SupportedMmaCombinations};
use cubecl_core::ir::{
    ElemType, FloatKind, IntKind,
    dialect::{
        general::PrintfOp,
        synchronization::{SyncOp, SyncScope},
    },
    features::MmaConfig,
};
use itertools::Itertools;

macro_rules! metal_op {
    ($ty: ty, $impl: expr) => {
        #[pliron::derive::op_interface_impl]
        impl $crate::shared::operation::OpToCPP<$crate::target::Metal> for $ty {
            fn to_cpp(&self, ctx: &pliron::context::Context) -> String {
                $crate::shared::closure_inference_hack::<$ty, String>(self, ctx, $impl)
            }
        }
    };
}
pub(super) use metal_op;

macro_rules! metal_op_with_out {
    ($ty: ty, $impl: expr) => {
        #[pliron::derive::op_interface_impl]
        impl $crate::shared::operation::OpToCPP<$crate::target::Metal> for $ty {
            fn to_cpp(&self, ctx: &pliron::context::Context) -> String {
                use cubecl_core::ir::prelude::*;
                use $crate::shared::CppValue;
                let op = $crate::shared::closure_inference_hack::<$ty, String>(self, ctx, $impl);
                let out = self.get_result(ctx).fmt_left(ctx);
                format!("{out} = {op};\n")
            }
        }
    };
}
pub(super) use metal_op_with_out;

metal_op!(PrintfOp, |op, ctx| {
    let format_string = String::from(op.format_string(ctx).clone());
    let args = op.args(ctx);
    let args = args.iter().map(|it| format!(", {}", it.name(ctx))).join("");
    format!("os_log_default.log({format_string:?}{});\n", args)
});

metal_op!(SyncOp, |op, ctx| {
    match op.scope(ctx).0 {
        SyncScope::Plane => "simdgroup_barrier(mem_flags::mem_threadgroup);\n",
        SyncScope::Cube => "threadgroup_barrier(mem_flags::mem_threadgroup);\n",
        // Three instructions, each measured on an M2 to be doing something. The barrier is the
        // cube's half, and on its own it leaves one threadgroup's writes unseen by the next. The
        // fence at `thread_scope_device` is the device half, and *which side of the barrier it
        // sits on* decides what it covers: with the fence only after, a store made by one unit
        // before the barrier still reached no other threadgroup, and the same kernel with one
        // more `threadgroup_barrier` in front of it did. So the release is stated before the
        // cube meets and the acquire after, and the barrier between them is what makes both the
        // whole cube's. `atomic_thread_fence` is MSL 3.2, the version this backend compiles at.
        SyncScope::Device => {
            "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n\
             threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n\
             atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"
        }
        SyncScope::Unit => "",
    }
    .into()
});

// Coop Matrices dialect

/// The plane-scope tensor-op fragment shapes (m, n, k) advertised on
/// [`MetalArchitecture::Metal4`], `f16 × f16 → f32` (see `metal::mma`).
///
/// MPP accepts a `matmul2d` whose two inputs are cooperative tensors for m, n, k each 16 or 32
/// with at least one 32 (static asserts in `MPPTensorOpsMatMul2dImpl.h`, macOS 27 SDK): all seven
/// shapes. The three with n = 16 run on the n = 32 op (`metal::mma::op_shape`): MPP's own n = 16
/// `run`s return zeros in multi-fragment kernels (`METAL4.md`, "n = 16"). They do the matrix-unit
/// work of n = 32 and exist for tile shapes, not speed.
pub const TENSOR_OP_SHAPES: [(u32, u32, u32); 7] = [
    (32, 32, 16),
    (32, 32, 32),
    (16, 32, 16),
    (16, 32, 32),
    (32, 16, 16),
    (32, 16, 32),
    (16, 16, 32),
];

pub fn supported_cmma_combinations_metal(arch: &MetalArchitecture) -> SupportedMmaCombinations {
    let mut combinations = supported_simdgroup_combinations_metal();
    if matches!(arch, MetalArchitecture::Metal4) {
        combinations.extend(tensor_op_combinations(&TENSOR_OP_SHAPES));
        combinations.extend(tensor_op_int8_combinations());
    }
    combinations
}

/// The `f16 × f16 → f32` combinations of tensor-op fragment shapes.
pub fn tensor_op_combinations(shapes: &[(u32, u32, u32)]) -> SupportedMmaCombinations {
    let h = ElemType::Float(FloatKind::F16);
    let f = ElemType::Float(FloatKind::F32);
    shapes
        .iter()
        .map(|&(m, n, k)| MmaConfig {
            a_type: h,
            b_type: h,
            cd_type: f,
            m,
            n,
            k,
        })
        .collect()
}

/// The plane-scope tensor-op fragment shapes (m, n, k) advertised on
/// [`MetalArchitecture::Metal4`] for `i8 × i8 → i32`: MPP's shapes with n = 32. The n = 16 ones
/// stay out whatever [`TENSOR_OP_SHAPES`] lists (`METAL4.md`, "n = 16").
pub const TENSOR_OP_INT8_SHAPES: [(u32, u32, u32); 4] = [(32, 32, 16), (32, 32, 32), (16, 32, 16), (16, 32, 32)];

/// The `i8 × i8 → i32` combinations of [`TENSOR_OP_INT8_SHAPES`].
pub fn tensor_op_int8_combinations() -> SupportedMmaCombinations {
    let operand = ElemType::Int(IntKind::I8);
    TENSOR_OP_INT8_SHAPES
        .iter()
        .map(|&(m, n, k)| MmaConfig {
            a_type: operand,
            b_type: operand,
            cd_type: ElemType::Int(IntKind::I32),
            m,
            n,
            k,
        })
        .collect()
}

/// `simdgroup_matrix` 8×8×8, every Metal 3 GPU.
fn supported_simdgroup_combinations_metal() -> SupportedMmaCombinations {
    let types = vec![
        (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
        ),
        (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        ),
        (
            ElemType::Float(FloatKind::BF16),
            ElemType::Float(FloatKind::BF16),
            ElemType::Float(FloatKind::BF16),
        ),
        (
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F32),
        ),
    ];
    types
        .into_iter()
        .map(|(a_type, b_type, cd_type)| MmaConfig {
            a_type,
            b_type,
            cd_type,
            m: 8,
            n: 8,
            k: 8,
        })
        .collect()
}
