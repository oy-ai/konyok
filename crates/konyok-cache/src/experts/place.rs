// SPDX-License-Identifier: Apache-2.0

//! Per-expert execution placement for mixture-of-experts offload: a pure decision function that
//! picks, for one expert and one chunk of token rows, between keeping the expert on the device,
//! streaming its weights over the host-to-device link, or computing on the host.

/// Where the work for one expert runs during a chunk of token rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertExec {
    /// The expert weights already live on the device; nothing has to move or run elsewhere.
    Resident,
    /// Transfer the expert weights over the host-to-device link, then run on the device.
    StreamToDevice,
    /// Run on the host from host-resident weights; the device link carries no expert traffic.
    RunOnHost,
}

/// Measured rates behind one placement decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkRates {
    /// Host-to-device link rate in gigabytes per second (10^9 bytes).
    pub link_gigabytes_per_second: f64,
    /// Host gemv throughput over host-resident expert weights in gigabytes per second.
    pub host_gemv_gigabytes_per_second: f64,
    /// Token rows handled per host pass over one expert's weights; below one counts as one.
    pub host_tile_rows: usize,
}

impl LinkRates {
    /// Rates to use when no startup measurement exists: the low end of typical host-to-device and
    /// host gemv throughput, with a small host tile.
    pub fn conservative() -> Self {
        Self {
            link_gigabytes_per_second: 12.0,
            host_gemv_gigabytes_per_second: 60.0,
            host_tile_rows: 32,
        }
    }
}

const BYTES_PER_GIGABYTE: f64 = 1e9;

/// Decide where one expert runs for a chunk of `rows` token rows.
///
/// A resident expert is always [`ExpertExec::Resident`]. Otherwise the stream cost
/// `expert_bytes / link_gigabytes_per_second` is compared with the host cost
/// `expert_bytes / host_gemv_gigabytes_per_second * ceil(rows / host_tile_rows)` and the
/// cheaper wins; ties go to [`ExpertExec::RunOnHost`]. `force` overrides the computed choice
/// (used by a later environment knob); it never overrides [`ExpertExec::Resident`]. Rates must
/// be positive; degenerate rates yield non-finite costs and resolve to the finite side of the
/// comparison instead of panicking.
pub fn choose(
    rows: usize,
    expert_bytes: u64,
    resident: bool,
    rates: &LinkRates,
    force: Option<ExpertExec>,
) -> ExpertExec {
    if resident {
        return ExpertExec::Resident;
    }
    if let Some(forced) = force {
        return forced;
    }
    let bytes = expert_bytes as f64;
    let stream_seconds = bytes / (rates.link_gigabytes_per_second * BYTES_PER_GIGABYTE);
    let tiles = host_tiles(rows, rates.host_tile_rows) as f64;
    let host_seconds = bytes / (rates.host_gemv_gigabytes_per_second * BYTES_PER_GIGABYTE) * tiles;
    if stream_seconds < host_seconds {
        ExpertExec::StreamToDevice
    } else {
        ExpertExec::RunOnHost
    }
}

/// Smallest chunk size at which streaming a non-resident expert becomes cheaper than running it on
/// the host: the smallest `rows` for which [`choose`] returns [`ExpertExec::StreamToDevice`]. Both
/// costs scale linearly with `expert_bytes`, so the result does not depend on it. Returns
/// [`usize::MAX`] when the rates make streaming impossible to win (dead or degenerate link).
pub fn crossover_rows(expert_bytes: u64, rates: &LinkRates) -> usize {
    let _ = expert_bytes;
    let tile_rows = rates.host_tile_rows.max(1);
    let ratio = rates.host_gemv_gigabytes_per_second / rates.link_gigabytes_per_second;
    let tiles_needed = if ratio.is_finite() && ratio >= 0.0 {
        (ratio.floor() + 1.0) as usize
    } else {
        usize::MAX
    };
    tiles_needed
        .saturating_sub(1)
        .saturating_mul(tile_rows)
        .saturating_add(1)
}

/// Number of host passes over one expert's weights for `rows` token rows.
fn host_tiles(rows: usize, tile_rows: usize) -> usize {
    rows.div_ceil(tile_rows.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPERT_BYTES: u64 = 1_900_000;

    fn rates(
        link_gigabytes_per_second: f64,
        host_gemv_gigabytes_per_second: f64,
        host_tile_rows: usize,
    ) -> LinkRates {
        LinkRates {
            link_gigabytes_per_second,
            host_gemv_gigabytes_per_second,
            host_tile_rows,
        }
    }

    #[test]
    fn expert_place_resident_stays() {
        let rates = rates(12.0, 60.0, 32);
        let chosen = choose(1, EXPERT_BYTES, true, &rates, None);
        assert_eq!(chosen, ExpertExec::Resident);
        let forced = choose(
            512,
            EXPERT_BYTES,
            true,
            &rates,
            Some(ExpertExec::StreamToDevice),
        );
        assert_eq!(forced, ExpertExec::Resident);
    }

    #[test]
    fn expert_place_decode_runs_on_host() {
        assert_eq!(
            choose(1, EXPERT_BYTES, false, &LinkRates::conservative(), None),
            ExpertExec::RunOnHost
        );
    }

    #[test]
    fn expert_place_big_chunk_streams() {
        let rates = rates(12.0, 60.0, 32);
        assert_eq!(
            choose(512, EXPERT_BYTES, false, &rates, None),
            ExpertExec::StreamToDevice
        );
    }

    #[test]
    fn expert_place_crossover_moves_with_link_rate() {
        let slow_link = rates(12.0, 60.0, 32);
        let fast_link = rates(24.0, 60.0, 32);
        let slow_crossover = crossover_rows(EXPERT_BYTES, &slow_link);
        let fast_crossover = crossover_rows(EXPERT_BYTES, &fast_link);
        assert!(fast_crossover < slow_crossover);
        assert_eq!(
            choose(fast_crossover, EXPERT_BYTES, false, &fast_link, None),
            ExpertExec::StreamToDevice
        );
        assert_eq!(
            choose(fast_crossover - 1, EXPERT_BYTES, false, &fast_link, None),
            ExpertExec::RunOnHost
        );
    }

    #[test]
    fn expert_place_force_wins() {
        let rates = rates(12.0, 60.0, 32);
        let streamed = choose(
            1,
            EXPERT_BYTES,
            false,
            &rates,
            Some(ExpertExec::StreamToDevice),
        );
        assert_eq!(streamed, ExpertExec::StreamToDevice);
        let hosted = choose(
            512,
            EXPERT_BYTES,
            false,
            &rates,
            Some(ExpertExec::RunOnHost),
        );
        assert_eq!(hosted, ExpertExec::RunOnHost);
    }
}
