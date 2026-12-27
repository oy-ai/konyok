// SPDX-License-Identifier: Apache-2.0

//! Task M4-L48 (H), template T-L: launcher `q.moe_glu` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `glu_merged_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7; gemma4).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule):
//! `[act, w.fmt.id(), nr, nsg, z, cols, half, rb, stride, xdiv]` (`act` as its discriminant,
//! M4-S7h). Bufs: `[w, x, ids, out]`.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::portable_on;
use crate::cube::kq::{ALL_FMTS, KqFmt, gen_src};
use crate::cube::moe::GluAct;
use crate::cube::tensor_ops::MslKernel;

/// The expert count of the bank the launch fixtures carry (gemma4: `gemma4.expert_count` = 128,
/// `fixtures/headers/gemma4-metal.json`): the M4-S7h scope line carries no expert count, and the
/// `w` binding is the whole uploaded bank (`DeviceBank::words`, two padding words —
/// `upload_words`), so the fixtures' bank bytes come from their model. (`q.moe_cube_gemv`'s
/// header notes the same gap for the portable kernels.)
const N_EXPERT: u64 = 128;

/// The scope line's `act` as the enum (`Silu` 0, `GeluTanh` 1).
fn glu_act(v: u32) -> Option<GluAct> {
    match v {
        0 => Some(GluAct::Silu),
        1 => Some(GluAct::GeluTanh),
        _ => None,
    }
}

/// The scope line's `w.fmt.id()` as the format.
fn kq_fmt(v: u32) -> Option<KqFmt> {
    ALL_FMTS.get(v as usize).copied()
}

/// `GluAct::tag` (`moe.rs` — private there, copied).
fn act_tag(act: GluAct) -> &'static str {
    match act {
        GluAct::Silu => "silu",
        GluAct::GeluTanh => "gelu",
    }
}

/// `GluAct::msl("gv")` (`moe.rs` — private there, copied): the activation over `gv`.
fn act_msl(act: GluAct) -> &'static str {
    match act {
        GluAct::Silu => "(gv / (1.0f + exp(-gv)))",
        GluAct::GeluTanh => {
            "(0.5f * gv * (1.0f + precise::tanh(0.7978845608f * gv * (1.0f + 0.044715f * gv * gv))))"
        }
    }
}

/// `q.moe_glu`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_glu"
    }
}

impl Launcher for L {
    /// The MSL branch of the wrapper [`gemv_id_glu_merged`](crate::cube::moe::gemv_id_glu_merged)
    /// (`4c1df10:q:moe.rs`:1439–1502; the dispatch itself moved to
    /// [`glu_merged_into`](crate::cube::moe::glu_merged_into) `:1828–1885`, M4-S7h). Its
    /// applicability checks: the wrapper's shapes (`xdiv`, `z / xdiv`, `half` — the rest are on
    /// tensors not in `a`), the `act` / format discriminants, and the hand MSL on a device that
    /// compiles it (`msl_only`); off Metal (`msl`) the hand MSL cannot launch, and the portable
    /// kernels take the launch where they run (`KONYOK_MOE_PORTABLE` plus `moe_cube::runs_on`) —
    /// `q.moe_cube_gemv`'s branch, not this one. The launch: one `32·nsg`-thread `konyok_moe_glu`
    /// dispatch, grid `[half.div_ceil(nr·nsg), 1, z]`, bindings `w` the whole bank as the
    /// uploaded words (two padding words, `upload_words`; its expert count is not in `a`),
    /// `x [z / xdiv, cols]` f32, `ids [z]` i32 (`T·k = z`), `out [z, half]` f32, the info words
    /// `[cols, half, rb, stride, xdiv]`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [act, fmt, nr, nsg, z, cols, half, rb, stride, xdiv] = *a.first_chunk::<10>()?;
        if glu_act(act).is_none() || kq_fmt(fmt).is_none() {
            return None;
        }
        if nr == 0 || nsg == 0 || xdiv == 0 || half == 0 || z == 0 || z % xdiv != 0 {
            return None;
        }
        if !caps.msl || (crate::knobs::moe::get().portable && portable_on(caps)) {
            return None;
        }
        let words = (u64::from(stride) * N_EXPERT).div_ceil(4) * 4 + 8;
        let x = u64::from(z) / u64::from(xdiv) * u64::from(cols) * 4;
        let ids = u64::from(z) * 4;
        let out = u64::from(z) * u64::from(half) * 4;
        let tiles = u32::try_from(u64::from(half).div_ceil(u64::from(nr) * u64::from(nsg))).ok()?;
        Some(vec![Disp {
            name: "konyok_moe_glu".into(),
            grid: [tiles, 1, z],
            sizes: vec![words, x, ids, out],
            info: vec![cols, half, rb, stride, xdiv],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [act, fmt, nr, nsg, z, cols, half, rb, stride, xdiv] = *a
            .first_chunk::<10>()
            .ok_or_else(|| Error::InvalidInput(format!("q.moe_glu: {} args, want 10", a.len())))?;
        let [w, x, ids, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.moe_glu: {} bufs, want 4",
                bufs.len()
            )));
        };
        if !cx.caps.msl {
            return Err(Error::Unsupported(
                "q.moe_glu: hand-written MSL, this device is not Metal".into(),
            ));
        }
        let act =
            glu_act(act).ok_or_else(|| Error::InvalidInput(format!("q.moe_glu: act {act}")))?;
        let fmt =
            kq_fmt(fmt).ok_or_else(|| Error::InvalidInput(format!("q.moe_glu: fmt {fmt}")))?;
        if nr == 0 || nsg == 0 || xdiv == 0 || half == 0 {
            return Err(Error::InvalidInput("q.moe_glu: empty shape".into()));
        }
        let tag = fmt.tag();
        let entry = format!("konyok_moe_glu_{}_s{nsg}r{nr}_{tag}", act_tag(act));
        let a = act_msl(act);
        let common = gen_src();
        let source = format!(
            r#"{common}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const ulong* info [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int rows = (int)info[1];
    const ulong z = tg.z;
    const int e = ids[z];
    device const float* y = x + (z / info[4]) * (ulong)K;
    device float* o = out + z * (ulong)rows;
    const int r0 = ((int)tg.x * {nsg} + (int)sgitg) * {nr};
    device const uchar* wg = w + (ulong)e * info[3];
    device const uchar* wu = wg + (ulong)rows * info[2];
    float ru[{nr}];
    float rg[{nr}];
    mv_{tag}<{nr}>(wu, info[2], rows, r0, y, K, tiisg, ru);
    mv_{tag}<{nr}>(wg, info[2], rows, r0, y, K, tiisg, rg);
    if (tiisg == 0) {{ for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ const float gv = rg[r]; o[r0 + r] = {a} * ru[r]; }} }} }}
}}
"#,
            threads = 32 * nsg,
        );
        let info = vec![
            u64::from(cols),
            u64::from(half),
            u64::from(rb),
            u64::from(stride),
            u64::from(xdiv),
        ];
        let args = KernelArguments::new()
            .with_buffer(w.handle.clone().binding())
            .with_buffer(x.handle.clone().binding())
            .with_buffer(ids.handle.clone().binding())
            .with_buffer(out.handle.clone().binding());
        let tiles = u32::try_from(u64::from(half).div_ceil(u64::from(nr) * u64::from(nsg)))
            .map_err(|_| Error::InvalidInput("q.moe_glu: row tiles overflow".into()))?;
        let kernel = MslKernel {
            name: "konyok_moe_glu",
            entry,
            source,
            threads: 32 * nsg,
        };
        cx.client.launch(
            Box::new(kernel),
            CubeCount::Static(tiles, 1, z),
            args.with_info(MetadataBindingInfo::custom(info)),
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
