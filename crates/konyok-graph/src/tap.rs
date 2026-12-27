// SPDX-License-Identifier: Apache-2.0

//! Activation taps: named intermediate tensors for golden comparisons and research probes.
//! Tap names follow llama.cpp's graph callback names where an equivalent exists (`attn_norm`,
//! `linear_attn_out`, `attn_output`, `ffn_out`, `l_out`, `result_norm`, `result_output`) so a
//! llama.cpp-hh `GGML_SCHED` eval-callback dump can be diffed layer by layer.

use burn::tensor::Tensor;
use konyok_core::Result;

/// Receives intermediate activations. Taps are off (None) on the hot path.
pub trait ActivationTap: Send {
    fn tap(&mut self, name: &str, layer: Option<usize>, t: &Tensor<2>) -> Result<()>;

    /// Does the tap want per-layer activations? A model may keep its fused hot path (which never
    /// materialises them) when it does not; `result_norm` is tapped either way. Default true.
    fn intermediates(&self) -> bool {
        true
    }

    /// Only the final hidden state (`result_norm`) is wanted (embeddings, [`EmbeddingTap`]): a
    /// model that honours it skips the output head and returns the `result_norm` rows of each
    /// sequence in [`ForwardOutput::logits`](crate::ForwardOutput) in place of logits. A model
    /// that does not honour it returns logits as usual; the tap still receives `result_norm`.
    fn hidden_only(&self) -> bool {
        false
    }
}

/// Collects `result_norm` (the output-normed final hidden state of the rows the forward outputs:
/// each sequence's last token unless `all_logits`) without per-layer taps, for embeddings
/// (llama.cpp `--pooling last` reads the same tensor).
#[derive(Debug, Default)]
pub struct EmbeddingTap {
    /// `result_norm` as tapped: `[n_out, n_embd]` on the model's device.
    pub hidden: Option<Tensor<2>>,
}

impl ActivationTap for EmbeddingTap {
    fn tap(&mut self, name: &str, layer: Option<usize>, t: &Tensor<2>) -> Result<()> {
        if layer.is_none() && name == "result_norm" {
            self.hidden = Some(t.clone());
        }
        Ok(())
    }

    fn intermediates(&self) -> bool {
        false
    }

    fn hidden_only(&self) -> bool {
        true
    }
}
