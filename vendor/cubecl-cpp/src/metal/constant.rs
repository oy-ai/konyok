//! Opt-in `constant` address space for read-only kernel buffers on Metal (konyok patch, see
//! `METAL4.md`, "constant buffers").
//!
//! Upstream emits every global buffer as `device` (`const device T*` when read-only). Small
//! lookup tables indexed by data (the IQ2/IQ3 quantization grids) are faster from Metal's
//! `constant` address space, which goes through the constant cache: llama.cpp keeps them there
//! as program-scope arrays. A `#[cube]` kernel cannot say so, so this registry does: a kernel
//! name and the positions of the buffers (`[[buffer(n)]]`, the kernel's array/tensor arguments in
//! order) to emit as `constant T const*`. Every pointer derived from such a buffer carries its
//! `AddressSpace::Global(n)` and is emitted in the same space.
//!
//! Register before the kernel's first compilation in the process (compiled kernels are cached
//! by id, which does not include this registry). Writable buffers are never moved. Only the
//! Metal dialect reads the registry: CUDA / HIP / SPIR-V / WGSL output is unchanged.

use cubecl_core::ir::{
    ContextExt, GlobalState,
    attributes::{ATTR_BUFFER_BINDING, ATTR_BUFFER_IO, BufferBindingAttr, BufferIOAttr, FuncInterface},
    prelude::*,
};
use std::collections::HashMap;
use std::sync::RwLock;

static CONSTANT_BUFFERS: RwLock<Option<HashMap<String, Vec<usize>>>> = RwLock::new(None);

/// Emit buffers `positions` of kernel `kernel` (the `#[cube]` function's name) in Metal's
/// `constant` address space. Adds to earlier registrations of the same kernel.
pub fn register_constant_buffers(kernel: &str, positions: &[usize]) {
    let mut g = CONSTANT_BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    let v = g.get_or_insert_with(HashMap::new).entry(kernel.to_string()).or_default();
    for &p in positions {
        if !v.contains(&p) {
            v.push(p);
        }
    }
}

/// The kernel name a symbol was generated from: `name_<8 hex digits>` → `name`.
fn base_name(symbol: &str) -> &str {
    match symbol.rsplit_once('_') {
        Some((base, h)) if h.len() == 8 && h.bytes().all(|b| b.is_ascii_hexdigit()) => base,
        _ => symbol,
    }
}

/// Whether global buffer `idx` of the kernel being compiled is registered as `constant` (and
/// read-only).
pub fn is_constant_buffer(ctx: &Context, idx: usize) -> bool {
    let g = CONSTANT_BUFFERS.read().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.as_ref() else {
        return false;
    };
    let func = ctx.aux_ty::<GlobalState>().entry_func;
    let symbol = func.get_symbol_name(ctx).to_string();
    let Some(positions) = map.get(base_name(&symbol)) else {
        return false;
    };
    if !positions.contains(&idx) {
        return false;
    }
    let num_args = func.get_entry_block(ctx).deref(ctx).get_num_arguments();
    (0..num_args)
        .filter_map(|i| {
            let b = func.get_arg_attr::<BufferBindingAttr>(ctx, i, &ATTR_BUFFER_BINDING)?;
            (b.buffer_pos == idx).then_some(i)
        })
        .next()
        .and_then(|i| func.get_arg_attr::<BufferIOAttr>(ctx, i, &ATTR_BUFFER_IO))
        .is_some_and(|io| !io.is_writable())
}

#[cfg(test)]
mod tests {
    #[test]
    fn base_name_strips_the_hash() {
        assert_eq!(super::base_name("qgemv_dsk_426a10ae"), "qgemv_dsk");
        assert_eq!(super::base_name("qgemv_dsk_id_0badf00d"), "qgemv_dsk_id");
        assert_eq!(super::base_name("qgemv_dsk"), "qgemv_dsk");
        assert_eq!(super::base_name("k_dsk_id"), "k_dsk_id");
    }
}
