// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! `konyok-decode` — turning logits into tokens.
//!
//! * [`sampler`]: [`SamplingParams`] (llama.cpp defaults), [`SamplerStage`] plugins (`penalties`,
//!   `top_k`, `top_p`, `min_p`, `temperature`) working on llama.cpp's candidate array
//!   ([`candidates`]) with llama.cpp's arithmetic, the seeded `dist` draw over `std::mt19937`
//!   ([`rng`]), greedy = exact argmax (lowest id on ties), logprobs / top logprobs.
//! * [`chain`]: [`SamplerChain`], one request's selection (mask → sampler → constraint →
//!   observer), implementing L4's [`TokenSelector`](konyok_cache::TokenSelector).
//! * [`constraint`] + [`grammar`]: [`Constraint`] plugins `json_schema`, `regex`, `lark` over
//!   llguidance (masks from the tokenizer's byte pieces, forced tokens), and [`Lazy`] constraints
//!   that switch on at a trigger text (tool calls, JSON after a thinking block).
//! * [`draft_tree`]: [`best_tree`], the `rows` most likely draft guesses as a tree, chosen by the
//!   product of the chances along each path.
//! * [`tools`]: the per-request tool-call grammar in bonsai's Qwen3-Coder XML form, parameter
//!   values typed by their JSON schemas.
//! * [`speculative`]: [`Drafter`] hook (n-gram, draft model, MTP head), the n-gram / suffix
//!   drafter, greedy and rejection-sampling acceptance.

pub mod adaptive;
pub mod candidates;
pub mod chain;
pub mod constraint;
pub mod draft_tree;
pub mod grammar;
pub mod knobs;
pub mod rng;
pub mod sampler;
pub mod speculative;
pub mod stream;
#[doc(hidden)]
pub mod testing;
pub mod tools;

pub use candidates::{Candidates, TokenData};
pub use chain::{Control, SamplerChain, TokenObserver};
pub use constraint::{
    Constraint, ConstraintRegistry, ConstraintStart, ConstraintState, Lazy, TokenMask,
};
pub use grammar::{GrammarEnv, GrammarState};
pub use sampler::{
    Sampled, Sampler, SamplerStage, SamplerStageRegistry, SamplingParams, TokenLogprob, argmax,
    logprobs,
};
pub use speculative::{
    Drafter, NgramConfig, NgramDrafter, NgramStats, greedy_accept, rejection_accept,
};
