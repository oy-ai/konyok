// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! MoE routing-trace recorder: appends one [`Record`] per routed token through
//! [`konyok_cache::experts::trace::TraceWriter`]. An off recorder is a pure no-op:
//! [`ExpertTrace::record`] returns `Ok(())` without allocating, writing or introducing
//! host-device synchronization.

use std::io::Write;

use konyok_cache::experts::trace::{Record, TraceHeader, TraceWriter};
use konyok_core::{Error, Result};

/// Appends MoE routing decisions to a trace; [`ExpertTrace::off`] is the no-op state.
/// The executor's MoE routing hook constructs this once routing tracing is wired in.
#[allow(dead_code)]
pub struct ExpertTrace<Sink: Write> {
    state: State<Sink>,
}

/// The two states of [`ExpertTrace`]: tracing off, or a writer plus the expert count that
/// gates the id range check.
#[allow(dead_code)]
enum State<Sink: Write> {
    /// Tracing is off: no writer is held and [`ExpertTrace::record`] does nothing.
    Off,
    /// Tracing is on: records go to `writer`; `expert_count` bounds the accepted ids.
    On {
        writer: TraceWriter<Sink>,
        expert_count: usize,
    },
}

/// The recorder's constructors and hooks; the executor's routing hook uses them once
/// tracing is wired in.
#[allow(dead_code)]
impl<Sink: Write> ExpertTrace<Sink> {
    /// A recorder that writes nothing: use it when routing tracing is off.
    pub const fn off() -> Self {
        Self { state: State::Off }
    }

    /// A recorder that appends records under `header` to `sink`; the header is validated
    /// first (see [`TraceHeader::validate`]) and [`Error::InvalidInput`] is returned on a
    /// bad header or a failed header write.
    pub fn on(header: &TraceHeader, sink: Sink) -> Result<Self> {
        let writer = TraceWriter::new(sink, header)?;
        Ok(Self {
            state: State::On {
                writer,
                expert_count: header.expert_count as usize,
            },
        })
    }

    /// Whether this recorder appends records.
    pub fn is_active(&self) -> bool {
        matches!(self.state, State::On { .. })
    }

    /// Flushes the sink; a no-op that returns `Ok(())` when the recorder is off.
    pub fn flush(&mut self) -> Result<()> {
        match &mut self.state {
            State::Off => Ok(()),
            State::On { writer, .. } => writer.flush(),
        }
    }

    /// Appends the routing decisions of one MoE layer: `rows` tokens of one sequence, each
    /// choosing `k` experts. `ids` and `weights` hold `rows * k` values in row-major order
    /// (token `r`, slot `s` at index `r * k + s`); token `r` is recorded at position
    /// `position + r`.
    ///
    /// Every id must lie in `[0, expert_count)` of the header. A `k` or `rows` of zero, an
    /// overflowing size or position, a missized input or an out-of-range id is rejected with
    /// [`Error::InvalidInput`] before anything is written. When the recorder is off the call
    /// does nothing and allocates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        sequence: u16,
        position: u32,
        layer: u16,
        ids: &[i32],
        weights: &[f32],
        k: usize,
        rows: usize,
    ) -> Result<()> {
        let State::On {
            writer,
            expert_count,
        } = &mut self.state
        else {
            return Ok(());
        };
        if k == 0 || rows == 0 {
            return Err(Error::InvalidInput(
                "expert trace: zero routing".to_string(),
            ));
        }
        let tokens = rows
            .checked_mul(k)
            .ok_or_else(|| Error::InvalidInput("expert trace: routing overflow".to_string()))?;
        if ids.len() != tokens || weights.len() != tokens {
            return Err(Error::InvalidInput(
                "expert trace: routing size mismatch".to_string(),
            ));
        }
        if position.checked_add((rows - 1) as u32).is_none() {
            return Err(Error::InvalidInput(
                "expert trace: position overflow".to_string(),
            ));
        }
        let limit = *expert_count as i32;
        for id in ids {
            if *id < 0 || *id >= limit {
                return Err(Error::InvalidInput(
                    "expert trace: expert id out of range".to_string(),
                ));
            }
        }
        for (row, (chosen_ids, chosen_weights)) in ids.chunks(k).zip(weights.chunks(k)).enumerate()
        {
            let record = Record {
                sequence,
                position: position + row as u32,
                layer,
                chosen_experts: chosen_ids.iter().map(|id| *id as u16).collect(),
                chosen_weights: chosen_weights.to_vec(),
            };
            writer.record(&record)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_cache::experts::trace::TraceReader;

    fn unit_header() -> TraceHeader {
        TraceHeader {
            model: "unit-model".to_string(),
            arch: "unit-arch".to_string(),
            layer_count: 2,
            moe_layers: vec![0, 1],
            expert_count: 8,
            used_per_token: 2,
            expert_bytes: vec![[64; 3]; 2],
            expert_types: vec![core::array::from_fn(|_| "q4_k".to_string()); 2],
            seqs: vec![0],
        }
    }

    #[test]
    fn expert_trace_unit_records() {
        let mut bytes = Vec::new();
        {
            let mut trace = ExpertTrace::on(&unit_header(), &mut bytes).unwrap();
            assert!(trace.is_active());
            trace
                .record(0, 5, 1, &[3, 7, 1, 2], &[0.5, 0.25, 0.125, 1.0], 2, 2)
                .unwrap();
            trace.flush().unwrap();
        }
        let reader = TraceReader::new(bytes.as_slice()).unwrap();
        assert!(!reader.truncated());
        let records: Vec<Record> = reader.map(|item| item.unwrap()).collect();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].sequence, 0);
        assert_eq!(records[0].position, 5);
        assert_eq!(records[0].layer, 1);
        assert_eq!(records[0].chosen_experts, vec![3, 7]);
        assert_eq!(records[0].chosen_weights, vec![0.5, 0.25]);
        assert_eq!(records[1].sequence, 0);
        assert_eq!(records[1].position, 6);
        assert_eq!(records[1].layer, 1);
        assert_eq!(records[1].chosen_experts, vec![1, 2]);
        assert_eq!(records[1].chosen_weights, vec![0.125, 1.0]);
    }

    #[test]
    fn expert_trace_unit_off_is_noop() {
        let mut trace = ExpertTrace::<&mut Vec<u8>>::off();
        assert!(!trace.is_active());
        assert!(trace.record(0, 0, 0, &[-1, 99], &[0.5, 0.5], 2, 1).is_ok());
        assert!(trace.record(0, 0, 0, &[], &[], 0, 0).is_ok());
        assert!(trace.flush().is_ok());
        assert!(!trace.is_active());
    }

    #[test]
    fn expert_trace_unit_rejects_out_of_range_ids() {
        let mut probe = Vec::new();
        TraceWriter::new(&mut probe, &unit_header()).unwrap();
        let written = probe.len();
        let mut bytes = Vec::new();
        let mut trace = ExpertTrace::on(&unit_header(), &mut bytes).unwrap();
        let cases: Vec<(&[i32], &[f32], usize, usize)> = vec![
            (&[8, 1], &[0.5, 0.5], 2, 1),
            (&[-1, 1], &[0.5, 0.5], 2, 1),
            (&[1, 2, 3], &[0.5, 0.5], 2, 1),
            (&[], &[0.5, 0.5], 0, 0),
            (&[1], &[0.5], 1, 2),
        ];
        for (ids, weights, k, rows) in cases {
            let err = trace.record(0, 0, 1, ids, weights, k, rows).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)));
        }
        assert_eq!(bytes.len(), written);
    }
}
