// SPDX-License-Identifier: Apache-2.0

//! [`SamplerChain`]: one request's token selection — constraint mask → [`Sampler`] → constraint
//! advance → observer — implementing L4's [`TokenSelector`], so the scheduler drives it.
//!
//! The [`TokenObserver`] sees every chosen token (with its logprobs) on the scheduler thread and
//! can stop the sequence (stop strings, a client that went away). End-of-generation tokens end the
//! sequence as `Last` (the token is reported with `eog = true` and is not text).

use crate::constraint::ConstraintState;
use crate::sampler::{Sampled, Sampler, SamplingParams};
use burn::tensor::Tensor;
use konyok_cache::sched::{SelectOutcome, TokenSelector};
use konyok_cache::slots::SlotId;
use konyok_core::{Error, Result};
use konyok_tokenizer::TokenId;

/// What the observer wants after a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    Continue,
    /// This token is the last one (a stop string completed, the client is gone).
    Stop,
}

/// Sees every selected token (on the scheduler thread; keep it cheap).
pub trait TokenObserver: Send {
    fn on_token(&mut self, token: &Sampled, eog: bool) -> Control;
}

/// A configured chain for one request.
pub struct SamplerChain {
    pub sampler: Sampler,
    pub constraint: Option<Box<dyn ConstraintState>>,
    /// End-of-generation ids (`SpecialTokens::eot`).
    pub eog: Vec<TokenId>,
    pub observer: Option<Box<dyn TokenObserver>>,
    /// Stop after this many tokens (the scheduler's `max_tokens` also bounds the request).
    pub max_tokens: Option<usize>,
    pub generated: usize,
    /// Tokens taken because the constraint allowed only them.
    pub forced: usize,
}

impl std::fmt::Debug for SamplerChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SamplerChain")
            .field("sampler", &self.sampler)
            .field("constraint", &self.constraint.is_some())
            .field("observer", &self.observer.is_some())
            .field("generated", &self.generated)
            .finish()
    }
}

impl SamplerChain {
    pub fn new(sampler: Sampler, eog: Vec<TokenId>) -> SamplerChain {
        SamplerChain {
            sampler,
            constraint: None,
            eog,
            observer: None,
            max_tokens: None,
            generated: 0,
            forced: 0,
        }
    }

    /// Greedy chain without constraints (L2/L3 golden runs).
    pub fn greedy(eos: Vec<TokenId>, max_tokens: usize) -> Self {
        let sampler = match Sampler::new(SamplingParams::greedy(), &[]) {
            Ok(s) => s,
            Err(_) => unreachable_greedy(),
        };
        let mut c = SamplerChain::new(sampler, eos);
        c.max_tokens = Some(max_tokens);
        c
    }

    pub fn with_constraint(mut self, c: Box<dyn ConstraintState>) -> Self {
        self.constraint = Some(c);
        self
    }

    pub fn with_observer(mut self, o: Box<dyn TokenObserver>) -> Self {
        self.observer = Some(o);
        self
    }

    /// One step on host logits: the token and whether it ends the sequence.
    pub fn step(&mut self, logits: &[f32]) -> Result<(Sampled, bool)> {
        let mask = match self.constraint.as_mut() {
            Some(c) => c.mask()?,
            None => None,
        };
        let s = self.sampler.sample(logits, mask.as_ref())?;
        self.finish(s)
    }

    /// One step on device logits (`[1, vocab]`): a plain greedy pick without a mask
    /// ([`Sampler::is_plain_greedy`]) runs on the device and reads back only the token id;
    /// anything else reads the row back and takes [`step`](Self::step)'s path.
    pub fn step_device(&mut self, logits: Tensor<2>) -> Result<(Sampled, bool)> {
        let mask = match self.constraint.as_mut() {
            Some(c) => c.mask()?,
            None => None,
        };
        let s = if mask.is_none() && self.sampler.is_plain_greedy() {
            let id = konyok_ops::tensor::argmax_rows(logits)?
                .into_iter()
                .next()
                .flatten()
                .ok_or_else(|| {
                    Error::InvalidInput("greedy: no logit to choose (all NaN)".into())
                })?;
            Sampled {
                id,
                logprob: None,
                top: Vec::new(),
                forced: false,
            }
        } else {
            let host = logits
                .into_data()
                .try_into_vec_as::<f32>()
                .map_err(|e| Error::Backend(format!("logits to host: {e:?}")))?;
            self.sampler.sample(&host, mask.as_ref())?
        };
        self.finish(s)
    }

    /// The bookkeeping after a pick: constraint, history, observer, stop conditions.
    fn finish(&mut self, s: Sampled) -> Result<(Sampled, bool)> {
        if s.forced {
            self.forced += 1;
        }
        let eog = self.eog.contains(&s.id);
        if let Some(c) = self.constraint.as_mut() {
            c.advance(s.id)?;
        }
        self.sampler.accept(s.id);
        self.generated += 1;
        let stop = self
            .observer
            .as_mut()
            .is_some_and(|o| o.on_token(&s, eog) == Control::Stop);
        let last = eog
            || stop
            || self.constraint.as_ref().is_some_and(|c| c.is_done())
            || self.max_tokens.is_some_and(|m| self.generated >= m);
        Ok((s, last))
    }
}

impl SamplerChain {
    /// The chain as device sampling: no active constraint (a lazy one that has not triggered
    /// yet is fine: it sees every token through [`Self::accept_chosen`]), no penalties, no
    /// logprobs, the stages in llama.cpp's order (each optional), and when sampling a top-k of
    /// 1..=1024. Ask again after every token: a lazy constraint that triggers ends it.
    pub fn device_sampling(&self) -> Option<konyok_cache::sched::DeviceSampling> {
        let p = self.sampler.params();
        if self.constraint.as_ref().is_some_and(|c| c.is_active())
            || p.logprobs
            || p.top_logprobs > 0
            || !p.penalties_off()
            || p.min_keep > 1
            || p.ban.len() > konyok_graph::BAN_MAX
        {
            return None;
        }
        let mut ban = [konyok_graph::NO_BAN; konyok_graph::BAN_MAX];
        for (b, &t) in ban.iter_mut().zip(&p.ban) {
            *b = t;
        }
        let order = ["penalties", "top_k", "top_p", "min_p", "temperature"];
        let mut last = 0usize;
        for s in &p.samplers {
            let i = order.iter().position(|o| o == s)?;
            if i < last {
                return None;
            }
            last = i;
        }
        let has = |n: &str| p.samplers.iter().any(|s| s == n);
        let temperature = if has("temperature") {
            p.temperature
        } else {
            1.0
        };
        let greedy = p.temperature <= 0.0;
        let top_k = if has("top_k") && p.top_k > 0 {
            p.top_k as usize
        } else {
            0
        };
        if !greedy && !(1..=1024).contains(&top_k) {
            return None;
        }
        Some(konyok_cache::sched::DeviceSampling {
            temperature: if greedy { 0.0 } else { temperature },
            top_k,
            top_p: if has("top_p") { p.top_p } else { 1.0 },
            min_p: if has("min_p") { p.min_p } else { 0.0 },
            ban,
        })
    }

    /// Book a token chosen outside (device sampling): the (inactive) constraint sees it, then
    /// end-of-generation, observer, budget.
    pub fn accept_chosen(&mut self, id: TokenId) -> Result<(Sampled, bool)> {
        let s = Sampled {
            id,
            logprob: None,
            top: Vec::new(),
            forced: false,
        };
        let eog = self.eog.contains(&id);
        if let Some(c) = self.constraint.as_mut() {
            c.advance(id)?;
        }
        self.sampler.accept(id);
        self.generated += 1;
        let stop = self
            .observer
            .as_mut()
            .is_some_and(|o| o.on_token(&s, eog) == Control::Stop);
        let last = eog
            || stop
            || self.constraint.as_ref().is_some_and(|c| c.is_done())
            || self.max_tokens.is_some_and(|m| self.generated >= m);
        Ok((s, last))
    }

    fn select_row(&mut self, host: &[f32]) -> Result<SelectOutcome> {
        let (s, last) = self.step(host)?;
        Ok(if last {
            SelectOutcome::Last {
                id: s.id,
                logprob: s.logprob,
            }
        } else {
            SelectOutcome::Token {
                id: s.id,
                logprob: s.logprob,
            }
        })
    }
}

#[allow(clippy::panic)]
#[cold]
fn unreachable_greedy() -> ! {
    panic!("greedy sampling parameters failed validation")
}

impl TokenSelector for SamplerChain {
    fn select(&mut self, _slot: SlotId, logits: Tensor<2>) -> Result<SelectOutcome> {
        let (s, last) = self.step_device(logits)?;
        Ok(if last {
            SelectOutcome::Last {
                id: s.id,
                logprob: s.logprob,
            }
        } else {
            SelectOutcome::Token {
                id: s.id,
                logprob: s.logprob,
            }
        })
    }

    fn select_host(&mut self, _slot: SlotId, logits: &[f32]) -> Option<Result<SelectOutcome>> {
        Some(self.select_row(logits))
    }

    fn device_sampling(&self) -> Option<konyok_cache::sched::DeviceSampling> {
        SamplerChain::device_sampling(self)
    }

    fn uniform(&mut self) -> f64 {
        self.sampler.uniform()
    }

    fn picks_argmax(&self) -> bool {
        self.sampler.is_plain_greedy() && !self.constraint.as_ref().is_some_and(|c| c.is_active())
    }

    fn accept_chosen(&mut self, _slot: SlotId, id: TokenId) -> Result<SelectOutcome> {
        let (s, last) = SamplerChain::accept_chosen(self, id)?;
        Ok(if last {
            SelectOutcome::Last {
                id: s.id,
                logprob: None,
            }
        } else {
            SelectOutcome::Token {
                id: s.id,
                logprob: None,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn greedy_chain_stops_on_eos_and_budget() {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let l = |v: Vec<f32>| Tensor::<2>::from_data(TensorData::new(v, [1, 3]), &dev);
        let mut c = SamplerChain::greedy(vec![2], 10);
        assert_eq!(
            c.select(SlotId(0), l(vec![0.0, 1.0, 0.5])).unwrap(),
            SelectOutcome::Token {
                id: 1,
                logprob: None
            }
        );
        assert_eq!(
            c.select(SlotId(0), l(vec![0.0, 1.0, 5.0])).unwrap(),
            SelectOutcome::Last {
                id: 2,
                logprob: None
            }
        );
        let mut c = SamplerChain::greedy(vec![], 1);
        assert!(matches!(
            c.select(SlotId(0), l(vec![1.0, 0.0, 0.0])).unwrap(),
            SelectOutcome::Last { .. }
        ));
    }

    struct StopAt(TokenId, Vec<TokenId>);
    impl TokenObserver for StopAt {
        fn on_token(&mut self, t: &Sampled, _eog: bool) -> Control {
            self.1.push(t.id);
            if t.id == self.0 {
                Control::Stop
            } else {
                Control::Continue
            }
        }
    }

    #[test]
    fn device_sampling_carries_bans() {
        let chain = |ban: Vec<TokenId>| {
            let p = SamplingParams {
                ban,
                ..SamplingParams::greedy()
            };
            SamplerChain::new(Sampler::new(p, &[]).unwrap(), vec![])
        };
        let d = chain(vec![7, 9]).device_sampling().unwrap();
        assert_eq!(d.banned().collect::<Vec<_>>(), vec![7, 9]);
        assert!(d.has_ban() && d.greedy());
        assert!(!chain(vec![]).device_sampling().unwrap().has_ban());
        let many: Vec<TokenId> = (0..=konyok_graph::BAN_MAX as TokenId).collect();
        assert!(chain(many).device_sampling().is_none());
    }

    #[test]
    fn device_sampling_eligibility() {
        let chain = |p: SamplingParams| SamplerChain::new(Sampler::new(p, &[]).unwrap(), vec![2]);
        let d = chain(SamplingParams::default()).device_sampling().unwrap();
        assert_eq!((d.top_k, d.temperature, d.min_p), (40, 0.8, 0.05));
        assert!(
            chain(SamplingParams::greedy())
                .device_sampling()
                .unwrap()
                .greedy()
        );
        assert!(
            chain(SamplingParams {
                top_k: 0,
                ..Default::default()
            })
            .device_sampling()
            .is_none()
        );
        assert!(
            chain(SamplingParams {
                logprobs: true,
                ..Default::default()
            })
            .device_sampling()
            .is_none()
        );
        assert!(
            chain(SamplingParams {
                repeat_penalty: 1.1,
                ..Default::default()
            })
            .device_sampling()
            .is_none()
        );
        let rev = SamplingParams {
            samplers: vec!["temperature".into(), "top_k".into()],
            ..Default::default()
        };
        assert!(chain(rev).device_sampling().is_none());
        assert!(
            chain(SamplingParams {
                top_k: 0,
                ..SamplingParams::greedy()
            })
            .device_sampling()
            .is_some()
        );
        let mut c = chain(SamplingParams::greedy());
        c.max_tokens = Some(3);
        assert!(!c.accept_chosen(5).unwrap().1);
        assert!(c.accept_chosen(2).unwrap().1);
        let mut c = SamplerChain::greedy(vec![], 1);
        assert!(c.accept_chosen(0).unwrap().1);
    }

    #[test]
    fn observer_stops() {
        let mut c = SamplerChain::greedy(vec![], 100).with_observer(Box::new(StopAt(0, vec![])));
        assert!(!c.step(&[0.0, 1.0]).unwrap().1);
        assert!(c.step(&[1.0, 0.0]).unwrap().1);
    }

    #[test]
    fn picks_argmax_only_when_plain_greedy() {
        assert!(SamplerChain::greedy(vec![], 4).picks_argmax());
        let chain =
            |params: SamplingParams| SamplerChain::new(Sampler::new(params, &[]).unwrap(), vec![]);
        let with_logprobs = chain(SamplingParams {
            logprobs: true,
            ..SamplingParams::greedy()
        });
        assert!(!with_logprobs.picks_argmax());
        let warm = chain(SamplingParams {
            temperature: 0.7,
            ..SamplingParams::greedy()
        });
        assert!(!warm.picks_argmax());
        struct ActiveConstraint;
        impl ConstraintState for ActiveConstraint {
            fn mask(&mut self) -> Result<Option<crate::constraint::TokenMask>> {
                Ok(None)
            }
            fn advance(&mut self, _id: TokenId) -> Result<()> {
                Ok(())
            }
            fn is_done(&self) -> bool {
                false
            }
        }
        let constrained =
            SamplerChain::greedy(vec![], 4).with_constraint(Box::new(ActiveConstraint));
        assert!(!constrained.picks_argmax());
    }
}
