// SPDX-License-Identifier: Apache-2.0

//! Tune-side view of captured traffic: reading the opt-in JSONL capture shards that
//! `konyok-server` writes (`capture.rs` there), with their consent and redaction records. Filled
//! by the dataset builder task when it needs a shared shard reader; no code yet.
