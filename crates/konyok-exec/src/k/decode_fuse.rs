// SPDX-License-Identifier: Apache-2.0

//! Decode small-op fusion: the `rms_norm → rope` and `rms_norm → rope → kv_append` chains of a
//! step run in one dispatch instead of one per op. The patterns sit above the single-op kernels
//! (`k_rms_norm`, `k_rope`, `k_kv_append`) with a higher rank, so the maximal-munch tiler takes
//! them wherever the chain closes (every inner value read only inside the chain); everywhere
//! else the single-op kernels still serve the ops. The `rms_norm → rope` chain runs as the one
//! portable `norm_rope_kernel` launch where the dtype, shape and rope mode it covers; it reads the
//! heads in place, reduces with the same `rms_norm` partial sums and rotates with the same angle
//! table the links build, so its output matches the per-link composition within the kernel's
//! documented `order(1.0)` tolerance. The fused launch is not bit-identical to the per-link
//! composition, so under exact numerics (`konyok_kernel::tune::exact()`) it never runs and the
//! chain keeps the per-link path. A chain the kernel does not cover (the `kv_append` link, a
//! rope kind it does not rotate, a `rope` node with `freqs: true` whose per-pair divisors it
//! leaves out, a layout it cannot read) keeps the per-link path, each link running the single-op
//! kernel of its brick in graph order, and `fusion.disable` on the kernel id restores the
//! unfused steps.

use crate::Dyn;
use crate::eager::cx::{float, int, loader, node, parts};
use crate::k::kv_append::K_KV_APPEND;
use crate::k::norm::K_RMS_NORM;
use crate::k::rope::K_ROPE;
use burn::tensor::{Tensor, TensorData};
use konyok_attn::rope::{FreqConvention, RopeKind, RopeParams};
use konyok_core::{Error, Result};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::{Attrs, Dim};
use konyok_ir::{Graph, Kernel, MNode, Match, Pat, SelectCx};

eager_kernels! {
    NORM_ROPE = "k_norm_rope", PAT_NORM_ROPE, 1, false, None;
    NORM_ROPE_KV = "k_norm_rope_kv", PAT_NORM_ROPE_KV, 2, false, None;
}

/// The `rms_norm` link of the fused chains (one input).
const NORM: Pat = Pat::Op {
    brick: "rms_norm",
    args: &[Pat::Any("in0")],
    bind: "rms_norm",
    export: false,
};

/// `rope(rms_norm(x))`: the norm and the rotation in one dispatch.
const PAT_NORM_ROPE: Pat = Pat::Op {
    brick: "rope",
    args: &[NORM],
    bind: "rope",
    export: false,
};

/// `kv_append(rope(rms_norm(k)), v)`: the norm, the rotation and the cache write in one dispatch.
const PAT_NORM_ROPE_KV: Pat = Pat::Op {
    brick: "kv_append",
    args: &[
        Pat::Op {
            brick: "rope",
            args: &[NORM],
            bind: "rope",
            export: false,
        },
        Pat::Any("in1"),
    ],
    bind: "kv_append",
    export: false,
};

/// The input binding names a single-op pattern binds (`eager::cx::single`).
const INPUT_NAMES: [&str; 4] = ["in0", "in1", "in2", "in3"];

/// One link of a fused chain: the single-op kernel's match and its prepared state.
struct Link {
    matched: Match,
    prep: Prep,
}

/// The single-op kernel of a brick of the fused chains.
fn sub_kernel(op: &str) -> Result<&'static dyn Kernel> {
    match op {
        "rms_norm" => Ok(&K_RMS_NORM),
        "rope" => Ok(&K_ROPE),
        "kv_append" => Ok(&K_KV_APPEND),
        other => Err(Error::Internal(format!("not fusable: {other}"))),
    }
}

/// The state of the one-launch fused kernel, prepared when the chain's `rms_norm → rope` links are
/// covered by the portable `norm_rope_kernel`. `heads` and `head_dim` read the projection output's
/// heads in place (contiguous: `head_stride = head_dim`, `head_off = 0`).
struct Fused {
    /// The `rope` node: the chain's output value.
    out: konyok_ir::NodeId,
    /// The norm weight, `[head_dim]`, on the model's device.
    w: Tensor<1>,
    /// The rotation of the `rope` node.
    rope: RopeParams,
    /// The angle convention of the run's numerics profile.
    conv: FreqConvention,
    /// The heads of the projection output.
    heads: usize,
    /// The width of one head (the norm's group width).
    head_dim: usize,
    /// The norm's epsilon.
    eps: f32,
}

/// The prepared chain: the per-link state and, when the fused kernel covers it, the one-launch state.
struct Chain {
    links: Vec<Link>,
    fused: Option<Fused>,
}

/// The one-launch norm + rope of the heads of `src`'s rows `rows`, at the text positions
/// `first_position ..`: the `rms_norm → rope` links as a single `norm_rope_kernel` launch, read in
/// place and written head-major `[1, heads, rows.len(), head_dim]`. This reuses the existing
/// portable launcher of `konyok-attn` (no kernel code is copied here). `None` where the fused
/// kernel does not cover the call — off a CubeCL device, a rope kind it does not rotate, a head
/// wider than it supports — and the caller keeps the per-link path.
#[allow(clippy::too_many_arguments)]
fn one_launch_norm_rope(
    src: &Tensor<2>,
    w: &Tensor<1>,
    rope: &RopeParams,
    conv: FreqConvention,
    heads: usize,
    head_dim: usize,
    rows: std::ops::Range<usize>,
    first_position: usize,
    eps: f32,
) -> Result<Option<Tensor<4>>> {
    konyok_attn::rope::norm_rope_heads(
        rope,
        conv,
        src,
        konyok_attn::rope::HeadLayout {
            heads,
            head_dim,
            head_stride: head_dim,
            head_off: 0,
        },
        rows,
        first_position,
        w,
        eps,
    )
}

/// Whether the chain may run as the one `norm_rope_kernel` launch: the kernel is not bit-identical
/// to the per-link composition, so exact numerics keep the per-link path.
fn one_launch_allowed(exact: bool) -> bool {
    !exact
}

/// Whether the chain's `rope` node may run in the one launch: a `freqs: true` node divides the
/// angle of pair i by the learned divisor `freqs[i]`, which the fused launch leaves out, so such
/// a node keeps the per-link path.
fn one_launch_rope_allowed(rope_attrs: &Attrs) -> bool {
    !crate::k::rope::freqs_on(rope_attrs)
}

konyok_backend::with_cube! {
    /// Whether the products must be bit-identical to the per-link path.
    fn exact_numerics() -> bool {
        konyok_kernel::tune::exact()
    }
}
konyok_backend::without_cube! {
    /// Without a CubeCL runtime there is no fused kernel, so the chain keeps its per-link path.
    const fn exact_numerics() -> bool {
        true
    }
}

/// The one-launch state of the chain, `None` where the fused kernel does not cover it: a chain that
/// is not `rms_norm → rope` (the `kv_append` link keeps the per-link path, the pair kernel fusing a
/// KV append reads two projection outputs while this chain has one), a rope kind other than `neox`
/// or `normal`, a `rope` node with `freqs: true` (the one launch leaves the per-pair divisors
/// out), a projection width that is not a whole number of heads, or exact numerics (the fused
/// kernel is not bit-identical to the per-link path).
fn fused_state(matched: &Match, load: &mut LoadCx<'_>) -> Result<Option<Fused>> {
    if !one_launch_allowed(exact_numerics()) {
        return Ok(None);
    }
    let links = chain(matched, load.g)?;
    if links.len() != 2 {
        return Ok(None);
    }
    let norm_node = node(load.g, links[0].1.root)?;
    let rope_node = node(load.g, links[1].1.root)?;
    if !one_launch_rope_allowed(&rope_node.attrs) {
        return Ok(None);
    }
    let rope = crate::k::rope::rope_params(&rope_node.attrs)?;
    if !matches!(rope.kind, RopeKind::Neox | RopeKind::Normal) {
        return Ok(None);
    }
    let width = match norm_node
        .ins
        .first()
        .and_then(|&v| load.g.vals.get(v as usize))
        .and_then(|v| v.ty.dims.last())
    {
        Some(Dim::C(c)) => *c as usize,
        _ => return Ok(None),
    };
    let head_dim = if norm_node.attrs.get("over").is_some() {
        int(&norm_node.attrs, "over")? as usize
    } else {
        width
    };
    if head_dim == 0 || width % head_dim != 0 {
        return Ok(None);
    }
    let l = loader(load)?;
    let w = match crate::eager::cx::weight(norm_node, "g")? {
        Some(wi) => l.norm(wi, head_dim)?.tensor,
        None => Tensor::from_data(
            TensorData::new(vec![1.0f32; head_dim], [head_dim]),
            &l.device,
        ),
    };
    Ok(Some(Fused {
        out: links[1].1.root,
        w,
        rope,
        conv: FreqConvention::for_profile(l.ops.profile),
        heads: width / head_dim,
        head_dim,
        eps: if norm_node.attrs.get("eps").is_some() {
            float(&norm_node.attrs, "eps")? as f32
        } else {
            1e-6
        },
    }))
}

/// Run the chain as the one fused launch. `Some(Ran::Done)` when it ran; `None` when the fused
/// kernel declines the call (the per-link path then serves it, which is side-effect free here: the
/// `rms_norm → rope` chain only writes its output value).
fn fused_run(fused: &Fused, matched: &Match, context: &mut RunCx<'_, '_>) -> Result<Option<Ran>> {
    let mut pa = parts(context)?;
    let links = chain(matched, pa.g)?;
    let norm_node = node(pa.g, links[0].1.root)?;
    let src = pa.input(norm_node, 0)?.a2()?;
    let [tokens, width] = src.dims();
    if width != fused.heads * fused.head_dim {
        return Ok(None);
    }
    let mut outs = Vec::new();
    for seq in pa.pass.seqs {
        let len = seq.rows.len();
        let Some(got) = one_launch_norm_rope(
            &src,
            &fused.w,
            &fused.rope,
            fused.conv,
            fused.heads,
            fused.head_dim,
            seq.rows.clone(),
            seq.pos0,
            fused.eps,
        )?
        else {
            return Ok(None);
        };
        outs.push(
            got.reshape([fused.heads, len, fused.head_dim])
                .swap_dims(0, 1),
        );
    }
    if outs.iter().map(|o| o.dims()[0]).sum::<usize>() != tokens {
        return Ok(None);
    }
    let rope_node = node(pa.g, fused.out)?;
    pa.output(rope_node, 0, Dyn::A3(Tensor::cat(outs, 0)))?;
    Ok(Some(Ran::Done))
}

/// The fused match's nodes as the single-op matches they stand for, in run order: a pattern's
/// nodes come root first, so the chain runs reversed.
fn chain(matched: &Match, graph: &Graph) -> Result<Vec<(&'static dyn Kernel, Match)>> {
    let mut out = Vec::new();
    for mn in matched.nodes.iter().rev() {
        let link_node = node(graph, mn.id)?;
        out.push((
            sub_kernel(link_node.op)?,
            Match {
                root: mn.id,
                nodes: vec![MNode {
                    bind: link_node.op,
                    id: mn.id,
                    export: false,
                }],
                vals: link_node
                    .ins
                    .iter()
                    .enumerate()
                    .map(|(index, &value)| (INPUT_NAMES[index], value))
                    .collect(),
            },
        ));
    }
    Ok(out)
}

/// The chain serves the call only when every link's own kernel serves it.
fn guard(_kernel: &K, matched: &Match, context: &SelectCx<'_>) -> bool {
    chain(matched, context.g)
        .is_ok_and(|links| links.iter().all(|(kernel, sm)| kernel.guard(sm, context)))
}

/// Prepare every link of the chain with its own kernel, and the one-launch fused state when the
/// portable `norm_rope_kernel` covers the `rms_norm → rope` links.
fn prepare(_kernel: &K, matched: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let mut links = Vec::new();
    for (kernel, sm) in chain(matched, load.g)? {
        let prep = kernel.prepare(&sm, load)?;
        links.push(Link { matched: sm, prep });
    }
    let fused = fused_state(matched, load)?;
    Ok(Prep(Box::new(Chain { links, fused })))
}

/// Run the chain as the one fused launch where it is covered; otherwise run the links in graph
/// order, a link that declines the call declining the chain with it. The `norm_rope_kernel` reduces
/// each head with the same `rms_norm` partial sums and rotates with the same angle table the links
/// build, so its output matches the per-link composition within the kernel's documented
/// `order(1.0)` tolerance; the fused rotation is FMA-contracted where the links' tensor composition
/// is not, so the two agree to within that band rather than bit for bit. Under exact numerics the
/// fused launch does not run (the two are not bit for bit). Where the fused kernel does not cover
/// the chain the per-link path serves it, each link the single-op kernel of its brick in graph
/// order, bit-identical to the unfused tiling.
fn run(_kernel: &K, matched: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    let chain = prep
        .0
        .downcast_ref::<Chain>()
        .ok_or_else(|| Error::Internal("k_norm_rope: foreign prep".into()))?;
    if let Some(fused) = &chain.fused && fused_run(fused, matched, context)?.is_some() {
        return Ok(Ran::Done);
    }
    for link in &chain.links {
        let link_node = node(context.g, link.matched.root)?;
        let ran = sub_kernel(link_node.op)?.run(&link.matched, &link.prep, context)?;
        if ran == Ran::Declined {
            return Ok(Ran::Declined);
        }
    }
    Ok(Ran::Done)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eager::lightops::{LightOps, NormWeight};
    use konyok_attn::rope::text_pos;
    use konyok_ir::kernel::{Backend, Numerics};
    use konyok_ir::ty::{Attrs, Sig, VKind, VTy, Value};
    use konyok_ir::{CallClass, SeqBucket, TBucket};
    use konyok_mdf::resolved::{AttrVal, Val};
    use konyok_ops::NumericsProfile;
    use std::collections::BTreeSet;

    /// The kernels the tiler chooses between: the three single-op kernels and the two chains.
    fn kernels() -> Vec<&'static dyn Kernel> {
        vec![
            &crate::k::norm::K_RMS_NORM,
            &crate::k::rope::K_ROPE,
            &crate::k::kv_append::K_KV_APPEND,
            &NORM_ROPE,
            &NORM_ROPE_KV,
        ]
    }

    /// The decode call class: one row, one sequence, nothing special.
    fn decode() -> CallClass {
        CallClass {
            t: TBucket::One,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        }
    }

    /// An activation value.
    fn act() -> VTy {
        VTy::new(VKind::Act, &[])
    }

    /// One node of a test graph: brick `op`, reading values `ins`, writing value `out`.
    fn node(op: &'static str, name: &str, ins: &[u32], out: u32, attrs: Attrs) -> konyok_ir::Node {
        konyok_ir::Node {
            op,
            name: name.into(),
            layer: None,
            ins: ins.to_vec(),
            outs: vec![out],
            attrs,
            sig: Sig {
                outs: vec![act()],
                weights: vec![],
                state: None,
            },
            w: vec![],
            state_id: None,
            state: None,
        }
    }

    /// The attrs `k_rope`'s guard accepts: a kind, a rotation width and a base.
    fn rope_attrs() -> Attrs {
        Attrs(vec![
            (
                "kind".to_string(),
                AttrVal::Val(Val::Str("neox".to_string())),
            ),
            ("n_rot".to_string(), AttrVal::Val(Val::Int(64))),
            ("theta".to_string(), AttrVal::Val(Val::Float(10000.0))),
        ])
    }

    /// `kv_append(rope(rms_norm(k)), v)`: values 0 = k and 1 = v, then one value per node.
    fn chain_graph() -> Graph {
        Graph {
            nodes: vec![
                node("rms_norm", "norm", &[0], 2, Attrs::default()),
                node("rope", "rope", &[2], 3, rope_attrs()),
                node("kv_append", "kv_append", &[3, 1], 4, Attrs::default()),
            ],
            vals: vec![
                Value {
                    ty: act(),
                    src: None,
                },
                Value {
                    ty: act(),
                    src: None,
                },
                Value {
                    ty: act(),
                    src: Some(0),
                },
                Value {
                    ty: act(),
                    src: Some(1),
                },
                Value {
                    ty: act(),
                    src: Some(2),
                },
            ],
            ..Default::default()
        }
    }

    /// `rope(rms_norm(x))`: the chain without the cache write, its output read outside it.
    fn norm_rope_graph() -> Graph {
        Graph {
            nodes: vec![
                node("rms_norm", "norm", &[0], 1, Attrs::default()),
                node("rope", "rope", &[1], 2, rope_attrs()),
            ],
            vals: vec![
                Value {
                    ty: act(),
                    src: None,
                },
                Value {
                    ty: act(),
                    src: Some(0),
                },
                Value {
                    ty: act(),
                    src: Some(1),
                },
            ],
            ..Default::default()
        }
    }

    /// The kernel ids of the steps of the tiling of `graph` with the kernels `off` excluded, in
    /// run order.
    fn tiled(graph: &Graph, off: &[&str]) -> Result<Vec<&'static str>> {
        let select = SelectCx {
            g: graph,
            class: decode(),
            numerics: Numerics::Exact,
            backend: Backend::Burn,
            caps: None,
        };
        let off: BTreeSet<&str> = off.iter().copied().collect();
        Ok(konyok_plan::fuse::tile(graph, &kernels(), &select, &off)?
            .iter()
            .map(|step| step.kernel.id())
            .collect())
    }

    /// The maximal-munch tiler takes the fused chain where it closes: `k_norm_rope_kv` for
    /// `kv_append(rope(rms_norm(k)), v)` and `k_norm_rope` for `rope(rms_norm(x))` alone.
    #[test]
    fn decode_fuse_tiles_the_chain() -> Result<()> {
        let chain = chain_graph();
        assert_eq!(tiled(&chain, &[])?, vec!["k_norm_rope_kv"]);
        let alone = norm_rope_graph();
        assert_eq!(tiled(&alone, &[])?, vec!["k_norm_rope"]);
        Ok(())
    }

    /// With the fused kernel ids in `fusion.disable`, the single-op kernels serve the three ops.
    #[test]
    fn decode_fuse_disabled_falls_back() -> Result<()> {
        let chain = chain_graph();
        assert_eq!(
            tiled(&chain, &["k_norm_rope", "k_norm_rope_kv"])?,
            vec!["k_rms_norm", "k_rope", "k_kv_append"]
        );
        Ok(())
    }

    /// The device the comparison test runs on: `cpu` where the CPU backend is registered, else
    /// `metal:0` where only Metal is, else `None` and the test skips. `registered` reports whether
    /// a backend name is one of the compiled-in plugins, as `konyok_backend::BackendRegistry::get`
    /// does.
    fn one_launch_device(registered: impl Fn(&str) -> bool) -> Option<&'static str> {
        if registered("cpu") {
            Some("cpu")
        } else if registered("metal") {
            Some("metal:0")
        } else {
            None
        }
    }

    /// The one-launch `norm_rope_kernel` matches the per-link `rms_norm` → `rope` composition on a
    /// CubeCL device: `one_launch_device` picks `cpu` where it is registered and `metal:0` where
    /// only Metal is, and the test skips where no CubeCL device is registered or it does not open.
    /// The fused launch reduces each head with the same `rms_norm` partial sums
    /// (`total · inv_n`, the links' fused kernel) and rotates with the same angle table the links'
    /// `rope` builds, so the two agree within the kernel's documented `order(1.0)` tolerance; the
    /// fused kernel's rotation is FMA-contracted where the links' tensor composition is not, so the
    /// outputs are equal to within that band rather than bit for bit — `1e-5` on `cpu`, the wider
    /// `2e-4` of the same kernel's Metal test on `metal:0` — and the per-link path stays the
    /// fallback wherever the fused kernel does not cover the chain.
    #[test]
    fn decode_fuse_one_launch_matches_links() -> Result<()> {
        let registered = |name: &str| konyok_backend::BackendRegistry::get(name).is_some();
        let Some(device_name) = one_launch_device(registered) else {
            println!("decode_fuse_one_launch_matches_links: skip, no CubeCL device is compiled in");
            return Ok(());
        };
        let Ok((device, _caps)) = konyok_backend::open_with_caps(&device_name.parse().unwrap())
        else {
            println!(
                "decode_fuse_one_launch_matches_links: skip, the {device_name} device did not open"
            );
            return Ok(());
        };
        let (tokens, heads, head_dim, rotation_width, first_position, eps) =
            (4usize, 3usize, 16usize, 16usize, 5usize, 1e-6f32);
        let width = heads * head_dim;
        let input_data: Vec<f32> = (0..tokens * width)
            .map(|element| (((element * 7919) % 1013) as f32) / 300.0 - 1.7)
            .collect();
        let weight_data: Vec<f32> = (0..head_dim)
            .map(|element| (element as f32) * 0.3 + 1.0)
            .collect();
        let src = Tensor::<2>::from_data(
            TensorData::new(input_data.clone(), [tokens, width]),
            &device,
        );
        let w = Tensor::<1>::from_data(TensorData::new(weight_data.clone(), [head_dim]), &device);
        let rope = RopeParams {
            kind: RopeKind::Neox,
            n_rot: rotation_width,
            theta: 10000.0,
            freq_scale: 1.0,
        };
        let conv = FreqConvention::Hf;
        let Some(fused) = one_launch_norm_rope(
            &src,
            &w,
            &rope,
            conv,
            heads,
            head_dim,
            0..tokens,
            first_position,
            eps,
        )?
        else {
            return Err(Error::Internal(
                "the fused kernel must cover this input".into(),
            ));
        };
        assert_eq!(fused.dims(), [1, heads, tokens, head_dim]);
        let ops = LightOps::new(NumericsProfile::F32);
        let norm_weight = NormWeight::new(weight_data.clone(), &device)?;
        let normed = ops.rms_norm(src.reshape([tokens * heads, head_dim]), &norm_weight, eps)?;
        let head_major = normed
            .reshape([tokens, heads, head_dim])
            .swap_dims(0, 1)
            .reshape([1, heads, tokens, head_dim]);
        let positions: Vec<_> = (first_position..first_position + tokens)
            .map(|position| text_pos(position as i64))
            .collect();
        let links = ops.rope(&rope, head_major, &positions)?;
        let got = konyok_ops::tensor::to_host(fused)?;
        let want = konyok_ops::tensor::to_host(links)?;
        let tolerance = if device_name == "metal:0" { 2e-4f32 } else { 1e-5f32 };
        assert_eq!(got.len(), want.len());
        for (index, (fused_value, link_value)) in got.iter().zip(&want).enumerate() {
            assert!(
                (fused_value - link_value).abs() <= tolerance * link_value.abs().max(1.0),
                "element {index}: fused {fused_value} vs links {link_value}"
            );
        }
        Ok(())
    }

    /// Exact numerics keep the per-link path: the one-launch decision refuses the fused launch
    /// when exact numerics are on and allows it when they are off.
    #[test]
    fn decode_fuse_exact_mode_keeps_links() {
        assert!(!one_launch_allowed(true));
        assert!(one_launch_allowed(false));
    }

    /// A `rms_norm → rope` chain with `freqs: true` keeps the per-link path: the one launch
    /// leaves the per-pair divisors out, so the decision refuses such a `rope` node and allows
    /// the same chain without `freqs`.
    #[test]
    fn decode_fuse_rope_divisors_keep_links() {
        let mut with_divisors = rope_attrs();
        with_divisors
            .0
            .push(("freqs".to_string(), AttrVal::Val(Val::Bool(true))));
        assert!(!one_launch_rope_allowed(&with_divisors));
        assert!(one_launch_rope_allowed(&rope_attrs()));
    }

    /// The comparison test's device choice through `one_launch_device`: `cpu` when both backends
    /// are registered, `metal:0` when only Metal is, `None` when neither is.
    #[test]
    fn decode_fuse_comparison_uses_a_cube_device() {
        let both_registered = |name: &str| name == "cpu" || name == "metal";
        let only_metal = |name: &str| name == "metal";
        let none_registered = |_name: &str| false;
        assert_eq!(one_launch_device(both_registered), Some("cpu"));
        assert_eq!(one_launch_device(only_metal), Some("metal:0"));
        assert_eq!(one_launch_device(none_registered), None);
    }
}
