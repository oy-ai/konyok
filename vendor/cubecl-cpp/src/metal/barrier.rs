//! Staged copies on Metal: the bulk-copy half of CubeCL's `Barrier` (konyok patch, see
//! `METAL4.md`, "Staged copies").
//!
//! MSL compiled from source has no copy that runs beside the kernel, so `memcpy_async` copies in
//! order and the wait is the threadgroup barrier a plain staging loop needs anyway. A kernel
//! written against `Barrier` for CUDA runs unchanged; it gains nothing from a second buffer.

use cubecl_core::{
    self as cubecl,
    ir::{
        ContextExt, Scope, cube_op,
        dialect::{
            barrier::{ArriveAndWaitOp, InitOp, MemCopyAsyncOp},
            base::OperationPtrExt,
        },
        interfaces::side_effects::{MemoryEffect, MemoryEffectsOp},
        prelude::*,
        types::{
            PointerType,
            barrier::{BarrierLevel, BarrierType},
        },
    },
    prelude::*,
};
use pliron::{
    attribute::attr_cast, builtin::ops::ConstantOp, opts::dce::SideEffects, value::Value,
};

use crate::{
    error::{CompileError, EmissionErrors},
    metal::{metal_op, ty::metal_ty},
    shared::{CompilationState, CppConstantAttr, CppValue, lowering::LowerOp, ty::TypeToCPP},
    target::Metal,
};

metal_ty!(BarrierType, |_, _| "ulong".into());

metal_op!(InitOp, |_, _| String::new());

/// Unit `unit` of `units` copies its share of the `length` elements of `source` to the same
/// positions of `destination`: one contiguous run of `ceil(length / units)` elements.
///
/// The trip count is the share itself, and the bound is tested only when the length does not
/// divide by the units: with a constant length the compiler sees a constant loop without a test.
#[cube_op(name = "msl.copy_elements")]
#[result_ty(none)]
pub struct CopyElementsOp {
    pub source: Value,
    pub destination: Value,
    pub length: Value,
    pub unit: Value,
    pub units: Value,
}

#[op_interface_impl]
impl MemoryEffectsOp for CopyElementsOp {
    fn memory_effects(&self, ctx: &Context) -> Vec<MemoryEffect> {
        vec![
            MemoryEffect::Read(self.source(ctx)),
            MemoryEffect::Write(self.destination(ctx)),
        ]
    }
}

#[op_interface_impl]
impl SideEffects for CopyElementsOp {
    fn has_side_effects(&self, _ctx: &Context) -> bool {
        true
    }
}

metal_op!(CopyElementsOp, |op, ctx| {
    let source = op.source(ctx).name(ctx);
    let destination = op.destination(ctx).name(ctx);
    let length = op.length(ctx).name(ctx);
    let unit = op.unit(ctx).name(ctx);
    let units = op.units(ctx).name(ctx);
    format!(
        "{{\n\
         const uint share = (uint({length}) + {units} - 1) / {units};\n\
         const bool whole = share * {units} == uint({length});\n\
         for (uint step = 0; step < share; ++step) {{\n\
         const uint element = {unit} * share + step;\n\
         if (whole || element < uint({length})) {{ {destination}[element] = {source}[element]; }}\n\
         }}\n\
         }}\n"
    )
});

/// The calling unit's index among the units that share a copy, and their number.
#[cube]
fn copying_units(#[comptime] cooperative: bool) -> (u32, u32) {
    if comptime![cooperative] {
        (UNIT_POS, CUBE_DIM)
    } else {
        (0u32.runtime(), 1u32.runtime())
    }
}

#[op_interface_impl]
impl LowerOp<Metal> for MemCopyAsyncOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        let (source, destination) = (self.source(ctx), self.destination(ctx));
        let length = self.source_length(ctx);
        let cooperative = self.cooperative(ctx).0;
        let (unit, units) = copying_units::expand(scope, cooperative);
        let (unit, units) = (unit.read_value(scope), units.read_value(scope));
        let copy = CopyElementsOp::new(scope.ctx_mut(), source, destination, length, unit, units);
        scope.register(&copy);
        vec![]
    }
}

/// The constant arrival count `barrier` was initialized with.
fn arrival_count(ctx: &Context, barrier: Value) -> Option<u32> {
    let init = barrier
        .uses(ctx)
        .into_iter()
        .find_map(|user| user.user_op().as_op::<InitOp>(ctx))?;
    let count = init.arrival_count(ctx).defining_op()?;
    let count = count.as_op::<ConstantOp>(ctx)?;
    let count = count.get_attr_builtin_constant_value(ctx)?;
    let count = attr_cast::<dyn CppConstantAttr>(&**count)?.as_f64(ctx);
    Some(count as u32)
}

metal_op!(ArriveAndWaitOp, |op, ctx| {
    let barrier = op.barrier(ctx);
    let level = {
        let pointer = barrier.get_type(ctx).deref(ctx);
        let inner = pointer.downcast_ref::<PointerType>().unwrap().inner;
        inner.deref(ctx).downcast_ref::<BarrierType>().unwrap().0
    };
    let units = ctx.aux_ty::<CompilationState>().cube_dim.num_elems();
    match level {
        BarrierLevel::Unit => String::new(),
        BarrierLevel::Cube if arrival_count(ctx, barrier) == Some(units) => {
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n".into()
        }
        BarrierLevel::Cube => {
            ctx.aux_ty::<EmissionErrors>()
                .record(CompileError::UnsupportedOp(
                    "a shared barrier on Metal whose arrival count is not CUBE_DIM".into(),
                ));
            String::new()
        }
    }
});
