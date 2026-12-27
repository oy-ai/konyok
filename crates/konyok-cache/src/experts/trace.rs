// SPDX-License-Identifier: Apache-2.0

//! Compact routing traces of MoE expert decisions: one JSON header line (model, architecture,
//! layer and expert geometry, per-layer `[gate, up, down]` expert bytes and ggml types, sequence
//! ids) then little-endian records; [`TraceReader`] tolerates and reports a truncated tail.

use std::io::{BufRead, BufReader, Read, Write};

use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Geometry of one MoE model, written as the first (JSON) line of a trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceHeader {
    pub model: String,
    pub arch: String,
    #[serde(rename = "n_layer")]
    pub layer_count: u16,
    pub moe_layers: Vec<u16>,
    #[serde(rename = "n_expert")]
    pub expert_count: u16,
    #[serde(rename = "n_used")]
    pub used_per_token: u16,
    pub expert_bytes: Vec<[u32; 3]>,
    pub expert_types: Vec<[String; 3]>,
    pub seqs: Vec<u16>,
}

impl TraceHeader {
    /// Reject a header a reader could not act on: positive geometry, a top-k that fits the expert
    /// count, per-layer arrays sized to the layer count and MoE ids inside the layer range.
    pub fn validate(&self) -> Result<()> {
        if self.layer_count == 0 || self.expert_count == 0 || self.used_per_token == 0 {
            return Err(Error::InvalidInput("trace header: zero geometry".into()));
        }
        if self.used_per_token > self.expert_count {
            return Err(Error::InvalidInput(
                "trace header: top-k exceeds expert count".into(),
            ));
        }
        if self.expert_bytes.len() != self.layer_count as usize
            || self.expert_types.len() != self.layer_count as usize
        {
            return Err(Error::InvalidInput(
                "trace header: per-layer arrays missize".into(),
            ));
        }
        if self
            .moe_layers
            .iter()
            .any(|layer| *layer >= self.layer_count)
        {
            return Err(Error::InvalidInput(
                "trace header: moe layer id out of range".into(),
            ));
        }
        Ok(())
    }
}

/// One routing decision: the experts a token chose at one MoE layer, and their gating weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub sequence: u16,
    pub position: u32,
    pub layer: u16,
    pub chosen_experts: Vec<u16>,
    pub chosen_weights: Vec<f32>,
}

/// Decode binary16 bits to `f32`; the inverse of the stored half-precision weight.
fn decode_half(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exponent = ((bits >> 10) & 0x1F) as u32;
    let mantissa = (bits & 0x03FF) as u32;
    if exponent == 0 {
        let magnitude = mantissa as f32 * f32::from_bits(103 << 23);
        return if sign == 0 { magnitude } else { -magnitude };
    }
    if exponent == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mantissa << 13));
    }
    f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13))
}

/// Decode one fixed-size record body; `chosen_count` is `header.used_per_token`.
fn decode_record(buffer: &[u8], chosen_count: usize) -> Record {
    let sequence = u16::from_le_bytes([buffer[0], buffer[1]]);
    let position = u32::from_le_bytes([buffer[2], buffer[3], buffer[4], buffer[5]]);
    let layer = u16::from_le_bytes([buffer[6], buffer[7]]);
    let mut offset = 8;
    let mut chosen_experts = Vec::with_capacity(chosen_count);
    for _ in 0..chosen_count {
        chosen_experts.push(u16::from_le_bytes([buffer[offset], buffer[offset + 1]]));
        offset += 2;
    }
    let mut chosen_weights = Vec::with_capacity(chosen_count);
    for _ in 0..chosen_count {
        let bits = u16::from_le_bytes([buffer[offset], buffer[offset + 1]]);
        chosen_weights.push(decode_half(bits));
        offset += 2;
    }
    Record {
        sequence,
        position,
        layer,
        chosen_experts,
        chosen_weights,
    }
}

/// Appends a [`TraceHeader`] and routing [`Record`]s to a [`Write`] sink.
#[derive(Debug)]
pub struct TraceWriter<Sink: Write> {
    sink: Sink,
    header: TraceHeader,
}

impl<Sink: Write> TraceWriter<Sink> {
    pub fn new(mut sink: Sink, header: &TraceHeader) -> Result<Self> {
        header.validate()?;
        serde_json::to_writer(&mut sink, header).map_err(|err| Error::Format(err.to_string()))?;
        sink.write_all(b"\n")
            .map_err(|err| Error::io("trace header", err))?;
        Ok(Self {
            sink,
            header: header.clone(),
        })
    }

    pub fn record(&mut self, record: &Record) -> Result<()> {
        let chosen = record.chosen_experts.len();
        if chosen != self.header.used_per_token as usize || record.chosen_weights.len() != chosen {
            return Err(Error::InvalidInput("trace record: count mismatch".into()));
        }
        let mut buffer = Vec::with_capacity(8 + 4 * chosen);
        buffer.extend_from_slice(&record.sequence.to_le_bytes());
        buffer.extend_from_slice(&record.position.to_le_bytes());
        buffer.extend_from_slice(&record.layer.to_le_bytes());
        for expert in &record.chosen_experts {
            buffer.extend_from_slice(&expert.to_le_bytes());
        }
        for weight in &record.chosen_weights {
            buffer.extend_from_slice(&konyok_ops::ggml::fp16(*weight).to_bits().to_le_bytes());
        }
        self.sink
            .write_all(&buffer)
            .map_err(|err| Error::io("trace record", err))?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.sink
            .flush()
            .map_err(|err| Error::io("trace flush", err))?;
        Ok(())
    }
}

/// Iterates the routing [`Record`]s of a trace, tolerating a truncated tail.
#[derive(Debug)]
pub struct TraceReader<Source: Read> {
    source: BufReader<Source>,
    header: TraceHeader,
    truncated: bool,
}

impl<Source: Read> TraceReader<Source> {
    pub fn new(source: Source) -> Result<Self> {
        let mut buffered = BufReader::new(source);
        let mut line = String::new();
        let read = buffered
            .read_line(&mut line)
            .map_err(|err| Error::io("trace header", err))?;
        if read == 0 {
            return Err(Error::Format("trace has no header line".into()));
        }
        let header: TraceHeader =
            serde_json::from_str(line.trim_end()).map_err(|err| Error::Format(err.to_string()))?;
        header.validate()?;
        Ok(Self {
            source: buffered,
            header,
            truncated: false,
        })
    }

    pub fn header(&self) -> &TraceHeader {
        &self.header
    }

    pub fn truncated(&self) -> bool {
        self.truncated
    }
}

impl<Source: Read> Iterator for TraceReader<Source> {
    type Item = Result<Record>;

    fn next(&mut self) -> Option<Self::Item> {
        let available = self.source.fill_buf().map_or(0, |buffered| buffered.len());
        if available == 0 {
            return None;
        }
        let mut buffer = vec![0u8; 8 + 4 * self.header.used_per_token as usize];
        match self.source.read_exact(&mut buffer) {
            Ok(()) => Some(Ok(decode_record(
                &buffer,
                self.header.used_per_token as usize,
            ))),
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                self.truncated = true;
                None
            }
            Err(err) => Some(Err(Error::io("trace record", err))),
        }
    }
}

#[cfg(test)]
pub(crate) fn sample_header(layers: u16, experts: u16, used: u16, bytes: u32) -> TraceHeader {
    let types = || ["q4_k".to_string(), "q4_k".to_string(), "q4_k".to_string()];
    TraceHeader {
        model: "test-model".into(),
        arch: "test-arch".into(),
        layer_count: layers,
        moe_layers: (0..layers).collect(),
        expert_count: experts,
        used_per_token: used,
        expert_bytes: vec![[bytes; 3]; layers as usize],
        expert_types: vec![types(); layers as usize],
        seqs: vec![0],
    }
}

#[cfg(test)]
pub(crate) fn routed(sequence: u16, position: u32, layer: u16, experts: &[u16]) -> Record {
    Record {
        sequence,
        position,
        layer,
        chosen_experts: experts.to_vec(),
        chosen_weights: vec![0.5; experts.len()],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_two_records() -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut writer = TraceWriter::new(&mut bytes, &sample_header(2, 8, 2, 64)).unwrap();
        writer.record(&routed(0, 5, 1, &[3, 7])).unwrap();
        writer.record(&routed(0, 6, 1, &[1, 2])).unwrap();
        writer.flush().unwrap();
        bytes
    }

    #[test]
    fn round_trip() {
        let bytes = write_two_records();
        let mut reader = TraceReader::new(bytes.as_slice()).unwrap();
        assert_eq!(reader.header(), &sample_header(2, 8, 2, 64));
        let records: Vec<Record> = reader.by_ref().map(|item| item.unwrap()).collect();
        assert_eq!(
            records,
            vec![routed(0, 5, 1, &[3, 7]), routed(0, 6, 1, &[1, 2])]
        );
        assert!(!reader.truncated());
    }

    #[test]
    fn truncated_tail() {
        let mut bytes = write_two_records();
        bytes.truncate(bytes.len() - (8 + 4 * 2) / 2);
        let mut reader = TraceReader::new(bytes.as_slice()).unwrap();
        let records: Vec<Record> = reader.by_ref().map(|item| item.unwrap()).collect();
        assert_eq!(records.len(), 1);
        assert!(reader.truncated());
    }

    #[test]
    fn header_validation() {
        let base = sample_header(2, 8, 2, 64);
        assert!(base.validate().is_ok());
        for used in [0u16, base.expert_count + 1] {
            let mut header = base.clone();
            header.used_per_token = used;
            assert!(header.validate().is_err());
        }
        let mut header = base.clone();
        header.expert_bytes.truncate(1);
        assert!(header.validate().is_err());
        let mut header = base.clone();
        header.moe_layers.push(7);
        assert!(header.validate().is_err());
        assert!(TraceReader::new(&b"{ broken\n"[..]).is_err());
    }
}
