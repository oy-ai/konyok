// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Launcher `attn.attend_idx`: attention of one sequence over the key blocks a selection keeps,
//! brick `attend` with its `idx` input, the K/V rows read in place from the cache pages.
//!
//! The selection `kept` is I32 `[rows, 1 + K]`. Row t holds `count` (`0..=K`), then `count` block
//! ids, strictly ascending; the rest of the row is padding (-1) and is never read. Block b is the
//! key positions `b * block .. (b + 1) * block`. The query row t sits at position
//! `p = first_position + t` and sees the keys `low .. p + 1`, `low` = 0 or, with a window,
//! `p + 1 - window`. Of those it attends to
//! - every key when `count` is 0 (no restriction; it never means "no keys"),
//! - else the keys of the listed blocks, plus every key from `(p + 1) / block * block` on: the last
//!   block is incomplete, so no selection can name it. A listed block that is not complete at p
//!   adds nothing.
//!
//! The keys are taken in ascending position whatever the selection, so a row that lists all its
//! complete blocks reads the keys of a row with `count` 0 in the same order. The count stays on the
//! device: the kernel splits the walk itself and nothing is read back to size the launch.
//!
//! Args `a` (u32 each; `f32` as `f32::to_bits`): `[rows, heads, key_heads, head_dim, first_position,
//! block, list_width, window, page_tokens, pages, table_len, half, splits, scale, sinks,
//! block_rows, window_from_block]`:
//! `list_width` = `1 + K`, `window` 0 = none, `pages` = the pages of a pool, `table_len` = the
//! entries of the page table, `half` 1 when the pools are f16, `splits` = the parts one row's key
//! walk is cut into, `sinks` 1 when the per-head sink logits are bound (they join the softmax
//! denominator), else 0; `block_rows` 0 = no block mask, else the rows of one block, and
//! `window_from_block` 1 when a block's window counts its own rows.
//!
//! With `block_rows > 0` the rows group into blocks of `block_rows` counted from the launch's first
//! row, and a row sees the keys `low .. first_position + end`: the prefix plus its own block, later
//! rows included, `start = row / block_rows * block_rows`, `end = min(start + block_rows, rows)`.
//! `window_from_block` adds `end - start` to `window`; `low = seen - reach` as above, 0 when the
//! window reaches further back. With `block_rows == 0` nothing changes; the selection stays as
//! above, so a block form binds zeros (count 0 = no restriction).
//! Bufs: `[query, key_pool, value_pool, page_table, kept, partials, out]`, with `sink_logits` before
//! `partials` when `sinks` is 1:
//! - `query`, `out`: f32 `[rows, heads, head_dim]`;
//! - `key_pool`, `value_pool`: f16 or f32 `[pages, key_heads, page_tokens, head_dim]`, position j in
//!   page `page_table[j / page_tokens]` (I32) at row `j % page_tokens`;
//! - `sink_logits`: f32 `[heads]`;
//! - `partials`: f32 workspace `[rows, heads, splits, head_dim + 2]` (weighted values, max, sum).
//!
//! Two dispatches: `attend_listed_kernel`, one unit per (row, head, split) whatever the plane width
//! (without sinks it binds `query` in the place of `sink_logits`), then `flash_combine_kernel`,
//! which merges the splits in ascending order.

use konyok_backend::cubecl;
use konyok_kernel::launch::prelude::*;

/// Units per cube where the device has as many.
const UNITS: u32 = 64;

/// The `#[cube]` kernel.
mod kernel {
    use super::cubecl;
    use cubecl::prelude::*;

    /// One split of one row's key walk for one head: the listed keys, then the open tail, as a
    /// running softmax over `Stored` keys and values.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn attend_listed_kernel<Stored: Float>(
        query: &Tensor<f32>,
        key_pool: &Tensor<Stored>,
        value_pool: &Tensor<Stored>,
        page_table: &Tensor<i32>,
        kept: &Tensor<i32>,
        sink_logits: &Tensor<f32>,
        partials: &mut Tensor<f32>,
        scale: f32,
        heads: u32,
        key_heads: u32,
        first_position: u32,
        rows: u32,
        block_rows: u32,
        window_from_block: u32,
        block: u32,
        list_width: u32,
        window: u32,
        page_tokens: u32,
        splits: u32,
        cells: u32,
        #[comptime] head_dim: usize,
        #[comptime] sinks: bool,
    ) {
        let cell = ABSOLUTE_POS as u32;
        if cell >= cells {
            terminate!();
        }
        let split = cell % splits;
        let lane = cell / splits;
        let head = lane % heads;
        let row = lane / heads;
        let key_head = head / (heads / key_heads);
        let group = max(block_rows, 1);
        let block_start = row / group * group;
        let last = min(block_start + group, rows);
        let seen = first_position + last;
        let mut reach = window;
        if window_from_block > 0 && block_rows > 0 && window > 0 {
            reach = reach.saturating_add(last - block_start);
        }
        let mut low = 0u32;
        if reach > 0 && seen > reach {
            low = seen - reach;
        }
        let complete = seen / block;
        let list = row * list_width;
        let count = min(kept[list as usize] as u32, list_width - 1);
        let listed = min(count, complete) * block;
        let mut open = complete * block;
        if count == 0 {
            open = low;
        }
        let walk = listed + seen - open;
        let share = (walk - 1) / splits + 1;
        let mut step = split * share;
        let end = min(step + share, walk);

        let mut sum = Array::<f32>::new(head_dim);
        for dim in 0..head_dim {
            sum[dim] = f32::new(0.0_f32);
        }
        let mut peak = f32::new(-3.0e38_f32);
        let mut mass = f32::new(0.0_f32);
        if sinks && split == 0 {
            peak = sink_logits[head as usize];
            mass = f32::new(1.0_f32);
        }
        let query_at = lane as usize * head_dim;
        while step < end {
            let mut key = seen;
            if step < listed {
                let id = kept[(list + 1 + step / block) as usize] as u32;
                if id < complete {
                    key = id * block + step % block;
                }
            } else {
                key = open + step - listed;
            }
            if key >= low && key < seen {
                let page = page_table[(key / page_tokens) as usize] as u32;
                let stored = (page * key_heads + key_head) * page_tokens + key % page_tokens;
                let stored_at = stored as usize * head_dim;
                let mut dot = f32::new(0.0_f32);
                for dim in 0..head_dim {
                    dot += query[query_at + dim] * f32::cast_from(key_pool[stored_at + dim]);
                }
                let score = dot * scale;
                let top = max(score, peak);
                let decay = (peak - top).exp();
                let weight = (score - top).exp();
                mass = mass * decay + weight;
                for dim in 0..head_dim {
                    let value = f32::cast_from(value_pool[stored_at + dim]);
                    sum[dim] = sum[dim] * decay + weight * value;
                }
                peak = top;
            }
            step += 1;
        }
        let out_at = cell as usize * (head_dim + 2);
        for dim in 0..head_dim {
            partials[out_at + dim] = sum[dim];
        }
        partials[out_at + head_dim] = peak;
        partials[out_at + head_dim + 1] = mass;
    }
}

/// The args by name, checked by [`unpack`].
struct Shape {
    rows: u32,
    heads: u32,
    key_heads: u32,
    head_dim: u32,
    first_position: u32,
    block: u32,
    list_width: u32,
    window: u32,
    page_tokens: u32,
    pages: u32,
    table_len: u32,
    half: bool,
    splits: u32,
    scale: f32,
    sinks: bool,
    /// Rows of one block mask; 0: no block mask.
    block_rows: u32,
    /// A block's window counts its own rows.
    window_from_block: bool,
    /// `rows * heads * splits`, one unit each.
    cells: u32,
}

/// `None` for a wrong number of args, an empty size, head counts that do not divide or more cells
/// than a u32 counts.
fn unpack(args: &[u32]) -> Option<Shape> {
    let &[
        rows,
        heads,
        key_heads,
        head_dim,
        first_position,
        block,
        list_width,
        window,
        page_tokens,
        pages,
        table_len,
        half,
        splits,
        scale,
        sinks,
        block_rows,
        window_from_block,
    ] = args
    else {
        return None;
    };
    let sizes = [
        rows,
        heads,
        key_heads,
        head_dim,
        block,
        list_width,
        page_tokens,
        pages,
        table_len,
        splits,
    ];
    let cells = rows.checked_mul(heads)?.checked_mul(splits)?;
    (!sizes.contains(&0) && heads.is_multiple_of(key_heads)).then_some(Shape {
        rows,
        heads,
        key_heads,
        head_dim,
        first_position,
        block,
        list_width,
        window,
        page_tokens,
        pages,
        table_len,
        half: half != 0,
        splits,
        scale: f32::from_bits(scale),
        sinks: sinks != 0,
        block_rows,
        window_from_block: window_from_block != 0,
        cells,
    })
}

impl Shape {
    /// Units per cube, and the cubes that hold every cell.
    fn units(&self, caps: &DevCaps) -> (u32, usize) {
        let units = caps.units().min(UNITS);
        (units, self.cells.div_ceil(units) as usize)
    }

    /// Bytes per binding of the walk: `[query, key_pool, value_pool, page_table, kept, sink_logits,
    /// partials]`; and of the merge: `[partials, out, kept]`.
    fn sizes(&self) -> [Vec<u64>; 2] {
        let bytes = |dims: &[u32]| 4 * dims.iter().map(|&dim| u64::from(dim)).product::<u64>();
        let query = bytes(&[self.rows, self.heads, self.head_dim]);
        let pool = bytes(&[self.pages, self.key_heads, self.page_tokens, self.head_dim]);
        let pool = if self.half { pool / 2 } else { pool };
        let kept = bytes(&[self.rows, self.list_width]);
        let sinks = if self.sinks {
            bytes(&[self.heads])
        } else {
            query
        };
        let partials = bytes(&[self.cells, self.head_dim + 2]);
        let table = bytes(&[self.table_len]);
        [
            vec![query, pool, pool, table, kept, sinks, partials],
            vec![partials, query, kept],
        ]
    }
}

/// `attn.attend_idx`.
#[derive(Debug)]
pub(crate) struct AttendIdx;

impl Plugin for AttendIdx {
    fn id(&self) -> &'static str {
        "attn.attend_idx"
    }
}

impl Launcher for AttendIdx {
    fn describe(&self, args: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let shape = unpack(args).filter(|shape| caps.f16 || !shape.half)?;
        let merged = shape.rows as usize * shape.heads as usize;
        let grids = [
            ("attend_listed_kernel", shape.units(caps).1),
            ("flash_combine_kernel", merged),
        ];
        let launches = grids.into_iter().zip(shape.sizes());
        Some(
            launches
                .map(|((name, cubes), sizes)| Disp {
                    name: name.to_string(),
                    grid: konyok_backend::padded_grid(cubes).into(),
                    sizes,
                    info: Vec::new(),
                })
                .collect(),
        )
    }

    fn launch(&self, context: &LaunchCx<'_>, args: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let refused = |why: String| Error::InvalidInput(format!("attn.attend_idx: {why}"));
        let shape = unpack(args).ok_or_else(|| refused(format!("args {args:?}")))?;
        let (inputs, sinks, partials, out) = match bufs {
            [inputs @ .., sinks, partials, out] if shape.sinks => (inputs, sinks, partials, out),
            [inputs @ .., partials, out] if !inputs.is_empty() => {
                (inputs, &inputs[0], partials, out)
            }
            _ => return Err(refused(format!("{} buffers", bufs.len()))),
        };
        let [query, key_pool, value_pool, table, kept] = inputs else {
            return Err(refused(format!("{} buffers", bufs.len())));
        };
        let bound = [
            query, key_pool, value_pool, table, kept, sinks, partials, out,
        ];
        let [mut wanted, merge] = shape.sizes();
        wanted.push(merge[1]);
        for (index, (buf, want)) in bound.iter().zip(wanted).enumerate() {
            let have = (buf.meta.shape().num_elements() * buf.dtype.size()) as u64;
            if have < want {
                return Err(refused(format!("buffer {index}: {have} of {want} bytes")));
            }
        }
        let scope = konyok_backend::ltrace::scope("attn.attend_idx", args);
        let (units, cubes) = shape.units(context.caps);
        macro_rules! walk {
            ($stored:ty) => {
                kernel::attend_listed_kernel::launch::<$stored>(
                    context.client,
                    konyok_backend::cube_count(cubes),
                    CubeDim::new_1d(units),
                    query.clone().into_tensor_arg(),
                    key_pool.clone().into_tensor_arg(),
                    value_pool.clone().into_tensor_arg(),
                    table.clone().into_tensor_arg(),
                    kept.clone().into_tensor_arg(),
                    sinks.clone().into_tensor_arg(),
                    partials.clone().into_tensor_arg(),
                    shape.scale,
                    shape.heads,
                    shape.key_heads,
                    shape.first_position,
                    shape.rows,
                    shape.block_rows,
                    u32::from(shape.window_from_block),
                    shape.block,
                    shape.list_width,
                    shape.window,
                    shape.page_tokens,
                    shape.splits,
                    shape.cells,
                    shape.head_dim as usize,
                    shape.sinks,
                )
            };
        }
        if shape.half {
            walk!(half::f16);
        } else {
            walk!(f32);
        }
        drop(scope);
        let [rows, heads, splits, head_dim] =
            [shape.rows, shape.heads, shape.splits, shape.head_dim].map(|size| size as usize);
        crate::cube::flash_combine_into(partials, kept, out, 0, [rows, heads, 1, splits, head_dim]);
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, AttendIdx);
