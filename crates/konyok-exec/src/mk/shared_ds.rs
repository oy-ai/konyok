// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! What the ds, dsp, hy and vis plan kernels do the same way: the hparam reads, the bindings of
//! an attention block and of the expert weights, and the launches several fragments emit under
//! their own names.

use super::ds::{self, Act, DsEnc, Hp};
use super::ds_attn::k_path;
use super::shared_matmul::{ExpertWeights, same_formats};
use crate::plan::cx::{B, PlanLoad, Pso, Wt};
use konyok_core::{Error, Result};
use konyok_ir::{Graph, Match, NodeId, ValId};
use konyok_mdf::resolved::Val;

/// The names a seam file needs to write its kernels as plain functions ([`super::seam::PK`]).
pub(crate) mod prelude {
    pub(crate) use crate::plan::{B, Frag, PlanLoad, Wt};
    pub(crate) use konyok_core::{Error, Result};
    pub(crate) use konyok_ir::kernel::{Encoder, Prep};
    pub(crate) use konyok_ir::pat::{Match, Pat};
    pub(crate) use konyok_ir::ty::{Graph, NodeId};
    pub(crate) use konyok_ir::{KernelRegistry, SelectCx};
}

/// Hparam `name`; an absent one is an error that names the `family`.
pub(crate) fn required<'load>(
    load: &'load PlanLoad,
    family: &str,
    name: &str,
) -> Result<&'load Val> {
    load.hp(name)
        .ok_or_else(|| Error::Format(format!("{family}: hparam {name} is missing")))
}

/// Hparam `name` as an unsigned size.
pub(crate) fn required_count(load: &PlanLoad, family: &str, name: &str) -> Result<usize> {
    required(load, family, name)?
        .as_i64()
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| Error::Format(format!("{family}: hparam {name}: not a count")))
}

/// Hparam `name` as `f32`.
pub(crate) fn required_number(load: &PlanLoad, family: &str, name: &str) -> Result<f32> {
    required(load, family, name)?
        .as_f64()
        .map(|number| number as f32)
        .ok_or_else(|| Error::Format(format!("{family}: hparam {name}: not a number")))
}

/// The shape hparams a ds graph and its drafter both carry; every other field is the default.
pub(crate) fn shape_hparams(load: &PlanLoad, family: &str) -> Result<Hp> {
    let count = |name: &str| required_count(load, family, name);
    let number = |name: &str| required_number(load, family, name);
    Ok(Hp {
        n_layer: count("n_layer")?,
        n_embd: count("n_embd")?,
        n_head: count("n_head")?,
        head_dim: count("head_dim")?,
        n_rot: count("n_rot")?,
        q_lora: count("q_lora")?,
        o_groups: count("o_groups")?,
        o_lora: count("o_lora")?,
        n_vocab: count("n_vocab")?,
        n_expert: count("n_expert")?,
        n_used: count("n_used")?,
        n_ff_exp: count("n_ff_exp")?,
        eps: number("rms_eps")?,
        hc: count("hc")?,
        sinkhorn_iters: count("hc_iters")?,
        hc_eps: number("hc_eps")?,
        n_swa: count("n_swa")?,
        ..Hp::default()
    })
}

/// The first output of `node`.
pub(crate) fn out0(graph: &Graph, node: NodeId) -> Result<ValId> {
    ds::node(graph, node)?
        .outs
        .first()
        .copied()
        .ok_or_else(|| Error::Internal(format!("node n{node} has no output")))
}

/// The weights of the `hc_mix` node `mix`: `[fn, scale, base]`.
pub(crate) fn mix_w(load: &mut PlanLoad, mix: NodeId) -> Result<[B; 3]> {
    Ok([
        load.wt(mix, "fn")?.buf,
        load.wt(mix, "scale")?.buf,
        load.wt(mix, "base")?.buf,
    ])
}

/// The nodes of the attention block a match of `wo_b(wo_a(derope(attend(..))))` covers, with
/// the key path of its layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnNodes {
    /// `attn`.
    pub attend: NodeId,
    /// `wq_a`, `q_a_norm`, `wq_b`.
    pub query_down: NodeId,
    pub query_norm: NodeId,
    pub query_up: NodeId,
    /// `wkv`, `kv_norm`.
    pub key: NodeId,
    pub key_norm: NodeId,
    /// `wo_a`, `wo_b`.
    pub output_down: NodeId,
    pub output_up: NodeId,
}

impl AttnNodes {
    pub fn of(graph: &Graph, matched: &Match) -> Result<AttnNodes> {
        let attend = ds::bound(matched, "attn")?;
        let (_, key, key_norm) = k_path(graph, attend)?;
        Ok(AttnNodes {
            attend,
            query_down: ds::bound(matched, "wq_a")?,
            query_norm: ds::bound(matched, "q_a_norm")?,
            query_up: ds::bound(matched, "wq_b")?,
            key,
            key_norm,
            output_down: ds::bound(matched, "wo_a")?,
            output_up: matched.root,
        })
    }

    /// Binds the block's input `h` and the output of each of its nodes to their `Act` fields.
    pub fn bind_values(
        &self,
        load: &mut PlanLoad,
        hparams: &Hp,
        graph: &Graph,
        matched: &Match,
        act: &mut Act,
    ) -> Result<()> {
        act.cur = Act::val(load, hparams, ds::val(matched, "h")?, 0, "cur")?;
        let mut output = |node: NodeId, field: &'static str| {
            Act::val(load, hparams, out0(graph, node)?, 0, field)
        };
        act.qr_raw = output(self.query_down, "qr_raw")?;
        act.qr = output(self.query_norm, "qr")?;
        act.kvr = output(self.key, "kvr")?;
        act.q = output(self.query_up, "q")?;
        act.ao = output(self.attend, "ao")?;
        act.oa = output(self.output_down, "oa")?;
        act.att = output(self.output_up, "att")?;
        Ok(())
    }
}

/// The weights of the routed and shared experts of a match: `[gate, up, down]` of the banks,
/// then of the shared expert. Refused where a gate and its up differ in format ([`same_formats`]).
pub(crate) fn expert_weights(load: &mut PlanLoad, matched: &Match) -> Result<[Wt; 6]> {
    let mut weight = |bind: &str, slot: &str| ds::wt(load, ds::bound(matched, bind)?, slot);
    let weights = [
        weight("ffn_gate_exps", "bank")?,
        weight("ffn_up_exps", "bank")?,
        weight("ffn_down_exps", "bank")?,
        weight("ffn_gate_shexp", "w")?,
        weight("ffn_up_shexp", "w")?,
        weight("ffn_down_shexp", "w")?,
    ];
    let [gate, up, down, shared_gate, shared_up, shared_down] = &weights;
    same_formats(
        load,
        ExpertWeights {
            gate,
            up,
            down,
            shared_gate,
            shared_up,
            shared_down,
        },
    )?;
    Ok(weights)
}

/// The scratch buffer `name` at its size in `sizes`; `missing` starts the error of a name the
/// table does not list.
pub(crate) fn named_scratch(
    load: &mut PlanLoad,
    sizes: &[(&'static str, usize)],
    name: &str,
    missing: &str,
) -> Result<B> {
    let &(field, bytes) = sizes
        .iter()
        .find(|entry| entry.0 == name)
        .ok_or_else(|| Error::Internal(format!("{missing} {name}")))?;
    Ok(load.scratch(field, bytes as u64))
}

/// The words of an `embed` launch that writes rows of `width` floats into each of `lanes`.
pub(crate) fn embed_words(table: &Wt, width: usize, lanes: usize) -> [u64; 4] {
    [
        width as u64,
        table.rb as u64,
        lanes as u64,
        table.rows as u64,
    ]
}

/// Two GEMVs over the same input rows in one launch: the threadgroups of the first weight, then
/// those of the second.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemvPair<'pair> {
    pub weights: [&'pair Wt; 2],
    pub input: &'pair B,
    /// Floats per input row.
    pub width: usize,
    pub outputs: [&'pair B; 2],
    /// Depth of the grid: the token rows, or 1 for a kernel that takes them all at once.
    pub depth: usize,
}

impl GemvPair<'_> {
    pub fn emit(&self, encoder: &mut DsEnc<'_>, name: &str, pipeline: &Pso) -> Result<()> {
        let [first, second] = self.weights;
        let format = first.fmt()?;
        let tiles = format.tiles(first.rows);
        encoder.dispatch(
            name,
            pipeline,
            &[
                &first.buf,
                &second.buf,
                self.input,
                self.outputs[0],
                self.outputs[1],
            ],
            &[
                self.width as u64,
                first.rows as u64,
                second.rows as u64,
                first.rb as u64,
                second.rb as u64,
                tiles as u64,
                self.width as u64,
            ],
            (tiles + format.tiles(second.rows), 1, self.depth),
            format.threads(),
        );
        Ok(())
    }
}

/// The partial dots of the mix `weights` over `stream`, written to `dots`: the post kernel
/// `pipeline` (`ds_hc_post_d`) with no post before the mix. `scalars` are its first four words:
/// the row width, the two epsilons and the sinkhorn iterations.
pub(crate) fn mix_dots(
    encoder: &mut DsEnc<'_>,
    name: &str,
    pipeline: &Pso,
    stream: &B,
    weights: &[B; 3],
    dots: &B,
    scalars: [u64; 4],
) {
    let [width, eps, mix_eps, iterations] = scalars;
    let rows = encoder.step().nt;
    encoder.dispatch(
        name,
        pipeline,
        &[
            stream,
            stream,
            dots,
            &weights[1],
            &weights[2],
            stream,
            &weights[0],
            dots,
        ],
        &[width, eps, mix_eps, iterations, 0, 1],
        (20, rows, 4),
        256,
    );
}
