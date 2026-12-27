// SPDX-License-Identifier: Apache-2.0

//! Packing rule for speculative verify: the query heads of one KV head and its draft tokens are
//! packed into the rows of one tile, so a verify step reads the `K/V` of a head once instead of
//! once per draft.

/// The row shape one verify step takes for one KV head.
#[derive(Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct VerifyPack {
    /// Query rows presented per KV head: `group_size * (1 + drafts)`.
    pub rows: usize,
    /// Row tiles the rows are split into.
    pub tiles: usize,
    /// Whether the `MMA` path (`mma_rows` rows per tile) covers the rows.
    pub use_mma: bool,
}

/// Row shape of a verify step for one KV head: `rows` is `group_size * (1 + drafts)` (the query
/// heads of the group times the prompt token plus the drafts), `use_mma` is true when there are at
/// least 8 rows and `mma_rows` is set, and `tiles` is `rows` over the tile rows (`mma_rows` with
/// the `MMA` path, `scalar_max_rows` without it).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn verify_pack(
    group_size: usize,
    drafts: usize,
    mma_rows: usize,
    scalar_max_rows: usize,
) -> VerifyPack {
    let rows = group_size * (1 + drafts);
    let use_mma = rows >= 8 && mma_rows > 0;
    let tile_rows = if use_mma { mma_rows } else { scalar_max_rows.max(1) };
    VerifyPack {
        rows,
        tiles: rows.div_ceil(tile_rows),
        use_mma,
    }
}

/// Whether packing the query heads of one KV head into the rows of a tile beats leaving them
/// unpacked: pack when the unpacked efficiency `query_len / round_up(query_len, tile_rows)` is
/// below 0.9 of the packed efficiency `group_size * query_len / round_up(group_size * query_len,
/// tile_rows)` (the `FlashAttention-3` rule), compared as integers by cross-multiplying both
/// sides by 10 and the two rounded lengths.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn should_pack(group_size: usize, query_len: usize, tile_rows: usize) -> bool {
    let tile_rows = tile_rows.max(1);
    let unpacked = query_len.next_multiple_of(tile_rows);
    let packed = (group_size * query_len).next_multiple_of(tile_rows);
    10 * query_len * packed < 9 * group_size * query_len * unpacked
}

/// `K/V` bytes one verify step reads for one KV head: `2 * kv_len * head_dim * element_bytes` for
/// the `K` and `V` pools, times `1 + drafts` when the rows are not packed (every draft re-reads
/// the head), and the same for every `drafts` when they are packed.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn kv_bytes_per_step(
    kv_len: usize,
    head_dim: usize,
    element_bytes: usize,
    drafts: usize,
    packed: bool,
) -> usize {
    let head = 2 * kv_len * head_dim * element_bytes;
    if packed {
        head
    } else {
        head * (1 + drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_pack_rows() {
        let plan = verify_pack(4, 3, 16, 8);
        assert_eq!(plan.rows, 16);
        assert_eq!(plan.tiles, 1);
        assert!(plan.use_mma);
        let wide = verify_pack(8, 7, 16, 8);
        assert_eq!(wide.rows, 64);
        assert_eq!(wide.tiles, 4);
    }

    #[test]
    fn verify_pack_small_uses_scalar() {
        let plan = verify_pack(1, 1, 16, 8);
        assert_eq!(plan.rows, 2);
        assert!(!plan.use_mma);
        assert_eq!(plan.tiles, 1);
        let no_mma = verify_pack(4, 3, 0, 8);
        assert_eq!(no_mma.rows, 16);
        assert!(!no_mma.use_mma);
        assert_eq!(no_mma.tiles, 2);
    }

    #[test]
    fn verify_pack_efficiency_rule() {
        assert!(should_pack(4, 1, 16));
        assert!(!should_pack(4, 16, 16));
        assert!(!should_pack(1, 1, 16));
        assert!(should_pack(2, 5, 16));
        assert!(!should_pack(2, 5, 8));
    }

    #[test]
    fn verify_pack_kv_read_once() {
        let head = 2 * 128 * 64 * 2;
        assert_eq!(kv_bytes_per_step(128, 64, 2, 3, true), head);
        assert_eq!(kv_bytes_per_step(128, 64, 2, 0, true), head);
        assert_eq!(kv_bytes_per_step(128, 64, 2, 3, false), head * 4);
    }
}