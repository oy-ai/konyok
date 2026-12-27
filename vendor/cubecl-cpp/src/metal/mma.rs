//! Cooperative matrices (`cmma`) on Metal.
//!
//! Two lowerings, chosen by the fragment shape alone:
//!
//! * **8×8×8** (every Apple GPU since the A14 / M1): `simdgroup_matrix` — `simdgroup_load`,
//!   `simdgroup_multiply_accumulate`, `simdgroup_store`.
//! * **any other plane-scope shape** (only advertised where the device runs Metal 4 tensor ops on
//!   matrix hardware, see [`supported_cmma_combinations_metal`](super::supported_cmma_combinations_metal)
//!   with [`MetalArchitecture::Metal4`](super::super::arch::MetalArchitecture::Metal4)): Metal
//!   Performance Primitives tensor ops. The op is `mpp::tensor_ops::matmul2d` with the descriptor
//!   `(m, n, k, transpose_left = false, transpose_right = false, relaxed, multiply_accumulate)`
//!   and the scope `execution_simdgroup` (one CubeCL plane). Every fragment is a cooperative
//!   tensor of that op: A its left input, B its right input, the accumulator its destination.
//!   `load` / `store` copy between the slice and the fragment, so the fragment owns its values
//!   exactly as with `cmma` everywhere else (a later write to the slice does not change it): row
//!   major through a `metal::tensor` view (`dextents<int32_t, 2>(columns, rows)`, strides
//!   `{1, stride}`), column major element by element at `get_multidimensional_index` (a view
//!   with a non-unit first stride loads wrong values, see `move_fragment`). `execute` is
//!   `op.run(a, b, d)` after copying `c` into `d` when they differ.
//! * **n = 16** fragments run on the n = 32 op ([`op_shape`]): B is that op's `k × 32` right
//!   input with columns 16.. zero, the accumulator its `m × 32` destination of which columns 16..
//!   are never stored; both move element by element, bounded to the 16 columns. MPP's own n = 16
//!   `run`s return zeros or wrong sums once a plane holds several fragments (`METAL4.md`,
//!   "n = 16"). The matrix units do the n = 32 work.
//!
//! The descriptor never transposes: the layout is handled at `load` / `store`, so the
//! cooperative-tensor types of A, B and the accumulator depend only on the shape and on the three
//! element types. A fragment names one of the three; the other two follow from it
//! ([`TensorOpElems`]), because only two families are advertised and they share no type:
//! `f16 × f16 → f32` and `i8 × i8 → i32` (exact 32-bit sums, twice the products per clock).

use core::cell::Ref;

use cubecl_core::{
    cmma::{MatrixIdent, MatrixLayout, MatrixShape, MatrixType},
    ir::{
        dialect::matrix::{CastOp, FillOp, LoadOp, MultiplyAccumulateOp, StoreOp},
        interfaces::{TypeExt, TypedExt},
        prelude::*,
        types::{MatrixScope, PointerType},
    },
};

use crate::{
    metal::{
        metal_op,
        ty::{metal_ty, ptr_space},
    },
    shared::{
        CompilationOptions, CppValue, DeclareMatrixOp,
        signature::RequiresIncludesType,
        ty::{TypeExtCPP, TypeToCPP},
        wmma_api_base::{self, as_scalar_ptr},
    },
    target::Metal,
};

pub fn compile_cmma_includes_metal() -> String {
    "#include <metal_simdgroup_matrix>\n".into()
}

/// Whether `relaxed_precision` is set on the tensor-op descriptor. Off: `half × half` products
/// are exact and summed in `float`, the numerics `cmma` promises on every other backend.
pub const TENSOR_OP_RELAXED_PRECISION: bool = false;

/// Whether a fragment of this type lowers to Metal 4 tensor ops (any plane-scope shape other
/// than the `simdgroup_matrix` 8×8×8).
pub fn is_tensor_op(ty: &MatrixType) -> bool {
    let MatrixShape { m, n, k } = ty.shape;
    ty.scope == MatrixScope::Plane && !(m == 8 && n == 8 && k == 8)
}

/// The `matmul2d` shape a tensor-op fragment shape runs on: its own, except n = 16 on n = 32
/// (see the module docs).
pub fn op_shape(shape: &MatrixShape) -> MatrixShape {
    MatrixShape {
        n: if shape.n == 16 { 32 } else { shape.n },
        ..*shape
    }
}

/// Whether a fragment holds fewer columns than its cooperative tensor (B or the accumulator of an
/// n = 16 shape, see [`op_shape`]).
fn is_padded(ty: &MatrixType) -> bool {
    ty.ident != MatrixIdent::A && op_shape(&ty.shape) != ty.shape
}

/// The `matmul2d` op type of a tensor-op fragment shape (on its [`op_shape`]).
fn tensor_op(shape: &MatrixShape) -> String {
    let MatrixShape { m, n, k } = op_shape(shape);
    format!(
        "mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor({m}, {n}, {k}, false, false, {TENSOR_OP_RELAXED_PRECISION}, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroup>"
    )
}

/// The cooperative-tensor type of a tensor-op fragment (see the module docs for the element
/// types).
fn tensor_op_fragment(shape: &MatrixShape, ident: MatrixIdent, elems: TensorOpElems) -> String {
    let op = tensor_op(shape);
    let [a, b, acc] = elems.msl();
    let left = format!("{op}::cooperative_tensor_left_input_t<{a}, {b}, {acc}>");
    let right = format!("{op}::cooperative_tensor_right_input_t<{a}, {b}, {acc}>");
    match ident {
        MatrixIdent::A => left,
        MatrixIdent::B => right,
        MatrixIdent::Accumulator => {
            format!("{op}::cooperative_tensor_destination_t<{left}, {right}, {acc}>")
        }
    }
}

metal_ty!(MatrixType, |ty, ctx| {
    let MatrixShape { m, n, k } = ty.shape;
    if is_tensor_op(ty) {
        return tensor_op_fragment(&ty.shape, ty.ident, TensorOpElems::of(ctx, ty));
    }
    let elem = ty.elem_ty.to_cpp(ctx);
    if m != 8 || n != 8 || k != 8 {
        panic!(
            "{m}x{n}x{k} {:?}-scope fragments are not supported on Metal: simdgroup matrices are 8x8x8, tensor ops are plane scope.",
            ty.scope
        );
    }
    format!("simdgroup_{elem}8x8")
});

#[pliron::derive::type_interface_impl]
impl RequiresIncludesType<Metal> for MatrixType {
    fn includes(&self, _ctx: &Context) -> Vec<String> {
        if is_tensor_op(self) {
            vec![
                "metal_tensor".into(),
                "MetalPerformancePrimitives/MetalPerformancePrimitives.h".into(),
            ]
        } else {
            vec![]
        }
    }
}

metal_op!(DeclareMatrixOp, |op, ctx| {
    wmma_api_base::compile_matrix_declaration(
        ctx,
        op.get_result(ctx),
        op.value_ty(ctx).get_type(ctx),
    )
});

/// Sets every slot of a cooperative tensor this thread holds: `valid` for the valid elements,
/// zero for the slots past them (as MPP's own tensor `load` leaves them), so no write path of a
/// fragment leaves a slot undefined for a later `run`.
fn set_every_slot(mat: &str, elem: &str, valid: &str) -> String {
    format!(
        "\n#pragma unroll\nfor (uint16_t e = 0; e < {mat}->get_capacity(); ++e) {{ if ({mat}->is_valid_element(e)) {{ {valid} }} else {{ (*{mat})[e] = {elem}(0); }} }}\n"
    )
}

/// `for` over the elements of a cooperative tensor this thread holds.
fn for_each_element(mat: &str, body: &str) -> String {
    format!(
        "\n#pragma unroll\nfor (uint16_t e = 0; e < {mat}->get_capacity(); ++e) {{ if ({mat}->is_valid_element(e)) {{ {body} }} }}\n"
    )
}

metal_op!(FillOp, |op, ctx| {
    let mat = op.matrix(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let ty = op.value(ctx).get_type(ctx).to_cpp(ctx);
    let mat_ty = matrix_ty(ctx, op.matrix(ctx));
    if is_tensor_op(&mat_ty) {
        let elem = mat_ty.elem_ty.to_cpp(ctx);
        return set_every_slot(
            &mat.to_string(),
            &elem,
            &format!("(*{mat})[e] = {elem}({value});"),
        );
    }

    format!("*{mat} = make_filled_simdgroup_matrix<{ty}, 8, 8>({value});\n",)
});

/// `(space elem*)(ptr)` for a pointer value (constness dropped: MPP's tensors take mutable
/// pointers).
fn raw_ptr(ctx: &Context, ptr: Value) -> String {
    let PointerType {
        inner,
        address_space,
    } = ptr.get_type(ctx).as_ptr(ctx);
    let elem = inner.scalar_ty(ctx).to_cpp(ctx);
    let space = ptr_space(ctx, address_space);
    format!("(({space} {elem}*)({}))", ptr.name(ctx))
}

/// Moves a fragment from (`load`) or to (`!load`) the `rows × cols` matrix at `ptr` with
/// `stride` elements between rows (row major) or columns (column major).
///
/// Row major (unit stride along a row) goes through a `metal::tensor` view (`tensor_inline`,
/// extents `(cols, rows)`, strides `{1, stride}`) and the cooperative tensor's own `load` /
/// `store`. Column major does not: on macOS 27 a view whose first stride is not 1 loads wrong
/// values into an input cooperative tensor (measured on an M5). It is moved element by element
/// instead, at the coordinates `get_multidimensional_index` gives each thread's elements
/// (index 0 = column, 1 = row), which measured as fast as `load` for a 32×32×32 fragment.
/// A `padded` fragment ([`is_padded`]) moves element by element in both layouts, its columns
/// from `cols` on zeroed by a load and skipped by a store.
#[allow(clippy::too_many_arguments)]
fn move_fragment(
    ctx: &Context,
    frag: &str,
    ptr: Value,
    (rows, cols): (usize, usize),
    stride: &str,
    layout: MatrixLayout,
    load: bool,
    elem: &str,
    padded: bool,
) -> String {
    let p = raw_ptr(ctx, ptr);
    if padded {
        let at = match layout {
            MatrixLayout::ColMajor => format!("{p}[(uint)id[0] * (uint)({stride}) + (uint)id[1]]"),
            _ => format!("{p}[(uint)id[1] * (uint)({stride}) + (uint)id[0]]"),
        };
        let id = format!("auto id = {frag}->get_multidimensional_index(e);");
        return if load {
            let body = format!("{id} (*{frag})[e] = id[0] < {cols} ? {elem}({at}) : {elem}(0);");
            set_every_slot(frag, elem, &body)
        } else {
            for_each_element(
                frag,
                &format!("{id} if (id[0] < {cols}) {{ {at} = (*{frag})[e]; }}"),
            )
        };
    }
    match layout {
        MatrixLayout::RowMajor | MatrixLayout::Undefined => {
            let view = format!(
                "metal::tensor({p}, metal::dextents<int32_t, 2>({cols}, {rows}), metal::array<int32_t, 2>({{1, (int32_t)({stride})}}))"
            );
            if load {
                format!("{frag}->load({view});\n")
            } else {
                format!("{frag}->store({view});\n")
            }
        }
        MatrixLayout::ColMajor => {
            let at = format!("{p}[(uint)id[0] * (uint)({stride}) + (uint)id[1]]");
            if load {
                // the slots past the valid elements zeroed, as MPP's tensor `load` leaves them
                let body = format!(
                    "auto id = {frag}->get_multidimensional_index(e); (*{frag})[e] = {elem}({at});"
                );
                set_every_slot(frag, elem, &body)
            } else {
                let body = format!(
                    "auto id = {frag}->get_multidimensional_index(e); {at} = (*{frag})[e];"
                );
                for_each_element(frag, &body)
            }
        }
    }
}

/// (rows, columns) of a fragment.
fn fragment_dims(ty: &MatrixType) -> (usize, usize) {
    let MatrixShape { m, n, k } = ty.shape;
    match ty.ident {
        MatrixIdent::A => (m, k),
        MatrixIdent::B => (k, n),
        MatrixIdent::Accumulator => (m, n),
    }
}

metal_op!(LoadOp, |op, ctx| {
    let frag = op.matrix(ctx).name(ctx);
    let stride = op.stride(ctx).name(ctx);
    let mat_ty = matrix_ty(ctx, op.matrix(ctx));
    // A and B carry their layout in the type; an accumulator is loaded with the op's.
    let layout = match mat_ty.ident {
        MatrixIdent::A | MatrixIdent::B => mat_ty.layout,
        MatrixIdent::Accumulator => op.layout(ctx).0,
    };
    if is_tensor_op(&mat_ty) {
        let elem = mat_ty.elem_ty.to_cpp(ctx);
        let dims = fragment_dims(&mat_ty);
        let (f, st) = (frag.to_string(), stride.to_string());
        let padded = is_padded(&mat_ty);
        return move_fragment(
            ctx,
            &f,
            op.source(ctx),
            dims,
            &st,
            layout,
            true,
            &elem,
            padded,
        );
    }
    let ptr = as_scalar_ptr(ctx, op.source(ctx));
    let transpose = match layout {
        MatrixLayout::RowMajor | MatrixLayout::Undefined => false,
        MatrixLayout::ColMajor => true,
    };
    format!("simdgroup_load(*{frag}, {ptr}, {stride}, 0, {transpose});\n")
});

metal_op!(StoreOp, |op, ctx| {
    let mat = op.matrix(ctx).name(ctx);
    let stride = op.stride(ctx).name(ctx);
    let mat_ty = matrix_ty(ctx, op.matrix(ctx));
    let layout = op.layout(ctx).0;
    if is_tensor_op(&mat_ty) {
        let elem = mat_ty.elem_ty.to_cpp(ctx);
        let dims = fragment_dims(&mat_ty);
        let (f, st) = (mat.to_string(), stride.to_string());
        let mv = move_fragment(
            ctx,
            &f,
            op.destination(ctx),
            dims,
            &st,
            layout,
            false,
            &elem,
            is_padded(&mat_ty),
        );
        return format!("{mv}simdgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
    let destination = as_scalar_ptr(ctx, op.destination(ctx));
    let transpose = matches!(layout, MatrixLayout::ColMajor);
    format!(
        "
simdgroup_store(*{mat}, {destination}, {stride}, 0, {transpose});
simdgroup_barrier(mem_flags::mem_threadgroup);"
    )
});

metal_op!(MultiplyAccumulateOp, |op, ctx| {
    let a = op.mat_a(ctx).name(ctx);
    let b = op.mat_b(ctx).name(ctx);
    let c = op.mat_c(ctx).name(ctx);
    let d = op.mat_d(ctx).name(ctx);
    let d_ty = matrix_ty(ctx, op.mat_d(ctx));
    if is_tensor_op(&d_ty) {
        let copy = if c == d {
            String::new()
        } else {
            let elem = d_ty.elem_ty.to_cpp(ctx);
            set_every_slot(&d.to_string(), &elem, &format!("(*{d})[e] = (*{c})[e];"))
        };
        let tensor_op = tensor_op(&d_ty.shape);
        return format!("{copy}{{ {tensor_op} op; op.run(*{a}, *{b}, *{d}); }}\n");
    }
    format!("simdgroup_multiply_accumulate(*{d}, *{a}, *{b}, *{c});\n")
});

metal_op!(CastOp, |op, ctx| {
    let input = op.input(ctx).name(ctx);
    let output = op.output(ctx).name(ctx);
    let input_ty = matrix_ty(ctx, op.input(ctx));
    let output_ty = matrix_ty(ctx, op.output(ctx));
    let ty = output_ty.elem_ty.to_cpp(ctx);
    if is_tensor_op(&input_ty) || is_tensor_op(&output_ty) {
        let tensor_op = tensor_op(&output_ty.shape);
        let elems = [&input_ty, &output_ty].map(|ty| TensorOpElems::of(ctx, ty));
        if elems != [TensorOpElems::Half; 2] && input_ty.elem_ty != output_ty.elem_ty {
            panic!(
                "cmma cast between int8 tensor-op fragments of different element types is not supported on Metal: store the i32 accumulator and convert the values"
            );
        }
        return match (input_ty.ident, output_ty.ident) {
            // Same cooperative-tensor layout: element by element.
            (i, o) if i == o && input_ty.shape == output_ty.shape => set_every_slot(
                &output.to_string(),
                &ty,
                &format!("(*{output})[e] = {ty}((*{input})[e]);"),
            ),
            (MatrixIdent::Accumulator, _) if is_padded(&input_ty) || is_padded(&output_ty) => {
                panic!(
                    "cmma cast from an n = 16 tensor-op fragment into a multiply input is not supported on Metal (n = 16 runs on the n = 32 op)"
                )
            }
            // An accumulator (e.g. attention scores) as the next multiply's left / right input:
            // MPP redistributes it into the input layout.
            (MatrixIdent::Accumulator, MatrixIdent::A) => format!(
                "{{ {tensor_op} op; *{output} = op.get_left_input_cooperative_tensor<half, half, float>(*{input}); }}\n"
            ),
            (MatrixIdent::Accumulator, MatrixIdent::B) => format!(
                "{{ {tensor_op} op; *{output} = op.get_right_input_cooperative_tensor<half, half, float>(*{input}); }}\n"
            ),
            (i, o) => panic!(
                "cmma cast from a {i:?} to a {o:?} fragment is not supported with Metal tensor ops"
            ),
        };
    }
    let threads_per_simdgroup = ctx.aux_ty::<CompilationOptions>().warp_size;
    let elements_held_by_each_thread =
        elements_held_by_each_thread(&output_ty.shape, threads_per_simdgroup);
    format!(
        "
simdgroup_barrier(mem_flags::mem_none);
for(int e=0; e<{elements_held_by_each_thread}; e++) {{
    {output}->thread_elements()[e] = {ty}({input}->thread_elements()[e]);
}}"
    )
});

fn elements_held_by_each_thread(shape: &MatrixShape, threads_per_simdgroup: usize) -> usize {
    (shape.m * shape.n) / threads_per_simdgroup
}

fn matrix_ty(ctx: &Context, ty: impl Typed) -> Ref<'_, MatrixType> {
    let ty = ty.unwrap_ptr(ctx).deref(ctx);
    Ref::map(ty, |ty| {
        ty.downcast_ref::<MatrixType>().expect("Should be matrix")
    })
}

/// The element types of a tensor op: MPP's cooperative-tensor types depend on all three.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorOpElems {
    /// `f16 × f16 → f32`.
    Half,
    /// `i8 × i8 → i32`.
    Int8,
}

impl TensorOpElems {
    /// The family of a tensor-op fragment, by its own element type.
    fn of(ctx: &Context, ty: &MatrixType) -> Self {
        if ty.elem_ty.is_int(ctx) {
            Self::Int8
        } else {
            Self::Half
        }
    }

    /// The MSL types of A, B and the accumulator.
    fn msl(self) -> [&'static str; 3] {
        match self {
            Self::Half => ["half", "half", "float"],
            Self::Int8 => ["int8_t", "int8_t", "int32_t"],
        }
    }
}
