// SPDX-License-Identifier: Apache-2.0

//! Pure stripe partition of split-K quant work: the k-tiles of every output column tile are
//! shared between the workgroups of one grid and each workgroup owns one contiguous run of
//! k-tiles per column. The workgroups that share a column reduce their partial sums serially
//! in increasing workgroup index, which is also increasing `tile_begin`, so the reduction
//! order is fixed and exact mode stays deterministic. This module only partitions; it holds
//! no device code.

/// One contiguous run of k-tiles of a single output column tile, owned by one workgroup.
///
/// `tile_begin .. tile_end` are the k-tiles of `col_tile` the workgroup computes;
/// `first_in_col` and `last_in_col` mark the workgroups that hold the column's first and
/// last k-tile, which fixes the serial reduction order of the column.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stripe {
    /// Index of the output column tile the stripe covers.
    pub col_tile: usize,
    /// First k-tile of the column the stripe covers, inclusive.
    pub tile_begin: usize,
    /// One past the last k-tile of the column the stripe covers, exclusive.
    pub tile_end: usize,
    /// True when the stripe holds the column's first k-tile (`tile_begin == 0`).
    pub first_in_col: bool,
    /// True when the stripe holds the column's last k-tile (`tile_end == depth_tiles`).
    pub last_in_col: bool,
}

/// Partition the k-tiles of every output column tile into one stripe run per workgroup.
///
/// `col_tiles` output column tiles, each with `depth_tiles` k-tiles, are shared between
/// `cubes` workgroups. The units are the `col_tiles * depth_tiles` (column, k-tile) pairs
/// flattened column-major (column outer, k-tile inner); workgroup `index` owns the units
/// `index * total / cubes .. (index + 1) * total / cubes` of that flattening, so every
/// workgroup gets the floor or the ceiling of `total / cubes` units. With `group_tiles > 1`
/// every boundary is moved down to a multiple of `group_tiles` inside its column, so stripe
/// boundaries inside a column are group aligned while each workgroup stays within
/// `group_tiles` of its share; with `group_tiles == 1` (and `group_tiles == 0`, which
/// behaves as `1`) the floor/ceiling balance is exact. Each (column, k-tile) pair is
/// covered exactly once, and the workgroups sharing a column appear in increasing
/// `tile_begin` order, which is the serial reduction order of the column.
///
/// Returns one vec of stripes per workgroup; workgroups beyond the total number of units
/// receive an empty vec and `cubes == 0` returns an empty vec.
///
/// # Example
///
/// ```ignore
/// let runs = stripes(2, 4, 3, 1);
/// assert_eq!(runs[0].len(), 1);
/// assert_eq!(runs[1].len(), 2);
/// assert_eq!(runs[2][0].col_tile, 1);
/// ```
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn stripes(
    col_tiles: usize,
    depth_tiles: usize,
    cubes: usize,
    group_tiles: usize,
) -> Vec<Vec<Stripe>> {
    if cubes == 0 {
        return Vec::new();
    }
    let total = col_tiles * depth_tiles;
    let group = group_tiles.max(1);
    let mut runs = Vec::with_capacity(cubes);
    let mut begin = 0usize;
    for cube in 0..cubes {
        let end = align_down((cube + 1) * total / cubes, depth_tiles, group);
        runs.push(cut(begin, end, depth_tiles));
        begin = end;
    }
    runs
}

/// Wave waste of the classic and the striped split-K layout, as fractions.
///
/// Classic: one workgroup per output column tile over the full k depth, so
/// `waves = col_tiles.div_ceil(cubes)` waves of `cubes` run and the waste is
/// `1 - col_tiles / (waves * cubes)`. Striped: the k-tiles are shared evenly over the
/// workgroups, the largest share is `total.div_ceil(cubes)` and the waste is
/// `1 - total / (cubes * share)`. Returns `(classic, striped)`; `cubes == 0` returns
/// `(0.0, 0.0)`.
///
/// # Example
///
/// ```ignore
/// let (classic, striped) = waste(23, 64, 22);
/// assert!(classic > 0.45);
/// assert!(striped < 0.01);
/// ```
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn waste(col_tiles: usize, depth_tiles: usize, cubes: usize) -> (f32, f32) {
    if cubes == 0 {
        return (0.0, 0.0);
    }
    let classic = if col_tiles == 0 {
        0.0
    } else {
        let waves = col_tiles.div_ceil(cubes);
        1.0 - col_tiles as f32 / (waves * cubes) as f32
    };
    let total = col_tiles * depth_tiles;
    let striped = if total == 0 {
        0.0
    } else {
        let share = total.div_ceil(cubes);
        1.0 - total as f32 / (cubes * share) as f32
    };
    (classic, striped)
}

/// Moves a unit boundary down to a group-aligned k-tile offset inside its column.
#[cfg_attr(not(test), allow(dead_code))]
fn align_down(unit: usize, depth_tiles: usize, group: usize) -> usize {
    if depth_tiles == 0 || group <= 1 {
        return unit;
    }
    let col = unit / depth_tiles;
    let offset = unit % depth_tiles;
    col * depth_tiles + offset / group * group
}

/// Cuts the unit range `begin .. end` at the column edges into one stripe per column.
#[cfg_attr(not(test), allow(dead_code))]
fn cut(begin: usize, end: usize, depth_tiles: usize) -> Vec<Stripe> {
    let mut run = Vec::new();
    let mut at = begin;
    while at < end {
        let col_tile = at / depth_tiles;
        let col_first = col_tile * depth_tiles;
        let col_last = col_first + depth_tiles;
        let stop = end.min(col_last);
        run.push(Stripe {
            col_tile,
            tile_begin: at - col_first,
            tile_end: stop - col_first,
            first_in_col: at == col_first,
            last_in_col: stop == col_last,
        });
        at = stop;
    }
    run
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cells_of(col_tiles: usize, depth_tiles: usize, runs: &[Vec<Stripe>]) -> Vec<u32> {
        let mut cells = vec![0u32; col_tiles * depth_tiles];
        for run in runs {
            for stripe in run {
                assert!(stripe.col_tile < col_tiles);
                assert!(stripe.tile_begin < stripe.tile_end && stripe.tile_end <= depth_tiles);
                for tile in stripe.tile_begin..stripe.tile_end {
                    cells[stripe.col_tile * depth_tiles + tile] += 1;
                }
            }
        }
        cells
    }

    #[test]
    fn stripe_split_cover_once() {
        assert!(stripes(4, 4, 0, 1).is_empty());
        let cases = [
            (23usize, 64usize, 22usize, 1usize),
            (7, 48, 22, 4),
            (1, 8, 22, 1),
            (40, 3, 22, 1),
            (5, 7, 9, 2),
            (3, 3, 3, 3),
            (2, 5, 13, 3),
        ];
        for (col_tiles, depth_tiles, cubes, group_tiles) in cases {
            let runs = stripes(col_tiles, depth_tiles, cubes, group_tiles);
            assert_eq!(runs.len(), cubes);
            let cells = cells_of(col_tiles, depth_tiles, &runs);
            assert!(cells.iter().all(|cell| *cell == 1));
        }
    }

    #[test]
    fn stripe_split_balanced() {
        let cases = [
            (23usize, 64usize, 22usize),
            (7, 48, 22),
            (1, 8, 22),
            (40, 3, 22),
            (13, 17, 5),
            (100, 2, 7),
            (3, 3, 3),
        ];
        for (col_tiles, depth_tiles, cubes) in cases {
            let total = col_tiles * depth_tiles;
            let runs = stripes(col_tiles, depth_tiles, cubes, 1);
            let floor_share = total / cubes;
            let ceil_share = total.div_ceil(cubes);
            let mut seen = 0usize;
            for run in &runs {
                let units: usize = run
                    .iter()
                    .map(|stripe| stripe.tile_end - stripe.tile_begin)
                    .sum();
                assert!(units >= floor_share && units <= ceil_share);
                seen += units;
            }
            assert_eq!(seen, total);
        }
    }

    #[test]
    fn stripe_split_group_aligned() {
        let cases = [
            (7usize, 48usize, 22usize, 4usize),
            (23, 64, 22, 8),
            (16, 16, 4, 4),
            (9, 5, 3, 2),
            (40, 3, 22, 2),
            (23, 64, 7, 5),
        ];
        for (col_tiles, depth_tiles, cubes, group_tiles) in cases {
            let total = col_tiles * depth_tiles;
            let runs = stripes(col_tiles, depth_tiles, cubes, group_tiles);
            assert_eq!(runs.len(), cubes);
            let floor_share = total / cubes;
            let ceil_share = total.div_ceil(cubes);
            for run in &runs {
                let units: usize = run
                    .iter()
                    .map(|stripe| stripe.tile_end - stripe.tile_begin)
                    .sum();
                assert!(units + group_tiles >= floor_share && units <= ceil_share + group_tiles);
                for stripe in run {
                    assert_eq!(stripe.tile_begin % group_tiles, 0);
                    assert!(stripe.tile_end == depth_tiles || stripe.tile_end % group_tiles == 0);
                }
            }
        }
    }

    #[test]
    fn stripe_split_fixed_reduce_order() {
        let cases = [
            (23usize, 64usize, 22usize, 1usize),
            (7, 48, 22, 4),
            (40, 3, 22, 1),
            (5, 7, 9, 2),
            (23, 64, 7, 5),
        ];
        for (col_tiles, depth_tiles, cubes, group_tiles) in cases {
            let runs = stripes(col_tiles, depth_tiles, cubes, group_tiles);
            for col_tile in 0..col_tiles {
                let mut expected = 0usize;
                let mut first_count = 0usize;
                let mut last_count = 0usize;
                for run in &runs {
                    for stripe in run {
                        if stripe.col_tile != col_tile {
                            continue;
                        }
                        assert_eq!(stripe.tile_begin, expected);
                        assert_eq!(stripe.first_in_col, stripe.tile_begin == 0);
                        assert_eq!(stripe.last_in_col, stripe.tile_end == depth_tiles);
                        expected = stripe.tile_end;
                        if stripe.first_in_col {
                            first_count += 1;
                        }
                        if stripe.last_in_col {
                            last_count += 1;
                        }
                    }
                }
                assert_eq!(expected, depth_tiles);
                assert_eq!(first_count, 1);
                assert_eq!(last_count, 1);
            }
        }
    }

    #[test]
    fn stripe_split_waste_lower_on_few_cores() {
        let (classic, striped) = waste(23, 64, 22);
        assert!(classic > 0.45 && classic < 0.5);
        assert!(striped < 0.01 && striped < classic);
        let (classic, striped) = waste(22, 64, 22);
        assert!(classic < 1e-6 && striped < 1e-6);
        let (classic, striped) = waste(0, 8, 22);
        assert!(classic < 1e-6 && striped < 1e-6);
        let (classic, striped) = waste(4, 4, 0);
        assert!(classic < 1e-6 && striped < 1e-6);
        let cases = [(30usize, 32usize, 18usize), (7, 48, 4), (23, 64, 22)];
        for (col_tiles, depth_tiles, cubes) in cases {
            let (classic, striped) = waste(col_tiles, depth_tiles, cubes);
            assert!(striped <= classic);
        }
    }
}