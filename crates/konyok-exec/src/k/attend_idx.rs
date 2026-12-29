// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `k_attend_idx` and `k_attend_block`: `attend` through the portable launcher `attn.attend_idx`,
//! whose module doc says what a selection and a block mask mean. The keys and values are read in
//! place from the pages of each sequence's cache, one launch per sequence. `k_attend_idx` takes a
//! selection (q `a[T, H, D]`, idx `[T, K]`, optional weight `sinks[H]`), mask causal with or
//! without a window. `k_attend_block` takes one input and `mask: block:N` (N >= 1) with the
//! optional attrs `window`, `window_from_block` and `scale`; its selection is zeros (count 0 = no
//! restriction). The forms with compressed rows and with a version input are refused, and so is a
//! device without CubeCL.
//!

use crate::eager::cx::cache_slot;
use crate::eager::launch::{self, DevBuf, Site};
use crate::eager::prelude::*;
use crate::k::attend::mask_of;
use burn::tensor::{DType, Int};
use konyok_graph::PagedView;
use konyok_ir::VKind;
use konyok_ir::ty::SeqRows;
use konyok_mdf::resolved::StateTy;

const LAUNCHER: &str = "attn.attend_idx";

/// Units a launch aims for, and the fewest keys worth a split of their own.
const TARGET_UNITS: usize = 4096;
const SPLIT_KEYS: usize = 64;
const MAX_SPLITS: usize = 256;

eager_kernels! {
    ATTEND_IDX = "k_attend_idx", single("attend", 2), 0, false, None;
    ATTEND_BLOCK = "k_attend_block", single("attend", 1), 0, false, None;
}

/// The `block:N` of the `mask` attr: `Some(N)`, any other mask or a missing one: `None`.
fn block_rows(attrs: &Attrs) -> Option<usize> {
    text(attrs, "mask")
        .ok()?
        .strip_prefix("block:")?
        .parse::<usize>()
        .ok()
}

/// What the node fixes.
#[derive(Clone, Copy)]
struct Form {
    heads: usize,
    key_heads: usize,
    head_dim: usize,
    list_width: usize,
    block: usize,
    /// 0: none.
    window: usize,
    /// Rows of one block mask; 0: no block mask.
    block_rows: usize,
    /// A block's window counts its own rows.
    window_from_block: bool,
    scale: f32,
    sinks: bool,
}

/// What a call adds, for one sequence.
struct Call {
    rows: usize,
    first_position: usize,
    page_tokens: usize,
    pages: usize,
    table_len: usize,
    half: bool,
}

impl Form {
    /// The parts the walk over at most `keys` keys is cut into.
    fn splits(&self, rows: usize, keys: usize) -> usize {
        TARGET_UNITS
            .div_ceil(rows * self.heads)
            .min(keys.div_ceil(SPLIT_KEYS))
            .clamp(1, MAX_SPLITS)
    }

    fn args(&self, call: &Call) -> Result<[u32; 17]> {
        launch::words([
            call.rows,
            self.heads,
            self.key_heads,
            self.head_dim,
            call.first_position,
            self.block,
            self.list_width,
            self.window,
            call.page_tokens,
            call.pages,
            call.table_len,
            usize::from(call.half),
            self.splits(call.rows, call.first_position + call.rows),
            self.scale.to_bits() as usize,
            usize::from(self.sinks),
            self.block_rows,
            usize::from(self.window_from_block),
        ])
    }
}

fn guard(kernel: &K, found: &Match, select: &SelectCx<'_>) -> bool {
    node(select.g, found.root).is_ok_and(|root| {
        if kernel.id == ATTEND_BLOCK.id {
            let known = ["mask", "window", "window_from_block", "scale"];
            root.ins.len() == 1
                && root
                    .attrs
                    .0
                    .iter()
                    .all(|(name, _)| known.contains(&name.as_str()))
                && block_rows(&root.attrs).is_some_and(|rows| rows >= 1)
        } else {
            let known = ["mask", "window", "scale", "block"];
            let selection = root
                .ins
                .get(1)
                .and_then(|&id| select.g.vals.get(id as usize));
            root.attrs
                .0
                .iter()
                .all(|(name, _)| known.contains(&name.as_str()))
                && selection.is_some_and(|value| value.ty.kind == VKind::Idx)
                && mask_of(&root.attrs).is_ok_and(|mask| mask.causal)
        }
    })
}

fn prepare(kernel: &K, found: &Match, load: &mut LoadCx<'_>) -> Result<Prep> {
    let root = node(load.g, found.root)?;
    let eager = loader(load)?;
    if Site::open(&eager.device, &eager.kctx.caps).is_none() {
        let mask = if kernel.id == ATTEND_BLOCK.id {
            "a block mask"
        } else {
            "a selection"
        };
        return Err(Error::Unsupported(format!(
            "{}: {mask} needs a CubeCL device",
            root.name
        )));
    }
    let [heads, head_dim] = launch::row_dims(load.g, root, 0)?;
    let state = root.state.and_then(|id| load.g.states.get(id as usize));
    let Some(StateTy::Kv {
        heads: key_heads, ..
    }) = state.map(|state| &state.ty)
    else {
        return Err(Error::Internal(format!("{}: no Kv state", root.name)));
    };
    let attrs = &root.attrs;
    let base = Form {
        heads,
        key_heads: *key_heads as usize,
        head_dim,
        list_width: 1,
        block: 1,
        window: 0,
        block_rows: 0,
        window_from_block: false,
        scale: match attrs.get("scale") {
            Some(_) => float(attrs, "scale")? as f32,
            None => 1.0 / (head_dim as f32).sqrt(),
        },
        sinks: weight(root, "sinks")?.is_some(),
    };
    let form = if kernel.id == ATTEND_BLOCK.id {
        let Some(rows) = block_rows(attrs).filter(|&rows| rows >= 1) else {
            return Err(Error::Internal(format!("{}: no block mask", root.name)));
        };
        Form {
            block_rows: rows,
            window: match attrs.get("window") {
                Some(_) => int(attrs, "window")? as usize,
                None => 0,
            },
            window_from_block: matches!(
                attrs.get("window_from_block"),
                Some(AttrVal::Val(Val::Bool(true)))
            ),
            ..base
        }
    } else {
        let [ids] = launch::row_dims(load.g, root, 1)?;
        Form {
            list_width: 1 + ids,
            block: match attrs.get("block") {
                Some(_) => int(attrs, "block")? as usize,
                None => 1,
            },
            window: mask_of(attrs)?.sliding_window.unwrap_or(0),
            ..base
        }
    };
    let sample = form.args(&Call {
        rows: 1,
        first_position: 0,
        page_tokens: 1,
        pages: 1,
        table_len: 1,
        half: false,
    })?;
    launch::prepare(found, load, &[(LAUNCHER, &sample)], |root, loader| {
        let sinks = weight(root, "sinks")?
            .map(|index| loader.vec1(index, heads))
            .transpose()?;
        Ok((form, sinks))
    })
}

fn run(kernel: &K, found: &Match, prep: &Prep, context: &mut RunCx<'_, '_>) -> Result<Ran> {
    let slot = cache_slot(context.g, node(context.g, found.root)?)?;
    launch::run::<(Form, Option<Tensor<1>>)>(found, prep, context, |site, data, parts, root| {
        let (form, sinks) = data;
        let query = parts.input(root, 0)?.a3(form.heads)?;
        let [rows, _, head_dim] = query.dims();
        let kept = if kernel.id == ATTEND_BLOCK.id {
            Dyn::idx_from_host(&vec![0; rows], 1, &query.device())?.idx()?.clone()
        } else {
            parts.input(root, 1)?.idx()?.clone()
        };
        if head_dim != form.head_dim || kept.dims() != [rows, form.list_width] {
            return Err(Error::InvalidInput(format!(
                "{}: q {:?} and selection {:?}, want [T, {}, {}] and [T, {}]",
                root.name,
                query.dims(),
                kept.dims(),
                form.heads,
                form.head_dim,
                form.list_width
            )));
        }
        let mut outs = Vec::new();
        for seq in parts.pass.seqs.iter().filter(|seq| !seq.rows.is_empty()) {
            let cache = parts.pass.caches.get_mut(seq.slot).ok_or_else(|| {
                Error::Internal(format!("{}: no cache for slot {}", root.name, seq.slot))
            })?;
            let view = cache.kv(slot)?.pages().ok_or_else(|| {
                Error::Unsupported(format!("{}: the cache has no pages", root.name))
            })?;
            let (start, count) = (seq.rows.start, seq.rows.len());
            let mut inputs = vec![DevBuf::of(query.clone().narrow(0, start, count))?];
            let args = bind(form, seq, view, &mut inputs)?;
            inputs.push(DevBuf::of(kept.clone().narrow(0, start, count))?);
            if let Some(sinks) = sinks {
                inputs.push(DevBuf::of(sinks.clone())?);
            }
            outs.push(attend(site, form, &args, inputs)?);
        }
        let out = match outs.len() {
            1 => outs.remove(0),
            _ => Tensor::cat(outs, 0),
        };
        parts.output(root, 0, Dyn::A3(out))
    })
}

/// Adds the pools and the page table of `view` to `inputs`; the arguments of the launch for `seq`.
fn bind(
    form: &Form,
    seq: &SeqRows,
    view: PagedView,
    inputs: &mut Vec<DevBuf>,
) -> Result<[u32; 17]> {
    view.validate(form.key_heads, form.head_dim)?;
    let rows = seq.rows.len();
    if view.len < seq.pos0 + rows {
        return Err(Error::Internal(format!(
            "attend: the cache holds {} keys, {rows} rows start at {}",
            view.len, seq.pos0
        )));
    }
    let half = match (view.k_pool.dtype(), view.v_pool.dtype()) {
        (DType::F32, DType::F32) => false,
        (DType::F16, DType::F16) => true,
        other => return Err(Error::Unsupported(format!("attend: pools of {other:?}"))),
    };
    let table = match view.device_table {
        Some(table) => table,
        None => {
            let ids: Vec<i32> = view.block_table.iter().map(|&page| page as i32).collect();
            let data = TensorData::new(ids, [view.block_table.len()]);
            Tensor::<1, Int>::from_data(data, (&view.k_pool.device(), DType::I32))
        }
    };
    let args = form.args(&Call {
        rows,
        first_position: seq.pos0,
        page_tokens: view.page_tokens,
        pages: view.k_pool.dims()[0],
        table_len: table.dims()[0],
        half,
    })?;
    inputs.push(DevBuf::of(view.k_pool)?);
    inputs.push(DevBuf::of(view.v_pool)?);
    inputs.push(DevBuf::of(table)?);
    Ok(args)
}

/// One launch: the `[rows, heads, head_dim]` output.
fn attend(site: &Site, form: &Form, args: &[u32; 17], inputs: Vec<DevBuf>) -> Result<Tensor<3>> {
    let (rows, splits) = (args[0] as usize, args[12] as usize);
    let partials = site.empty([rows, form.heads, splits, form.head_dim + 2], DType::F32);
    let out = site.empty([rows, form.heads, form.head_dim], DType::F32);
    let [_, out] = site.launch(LAUNCHER, args, inputs, [partials, out])?;
    out.into_tensor()
}
