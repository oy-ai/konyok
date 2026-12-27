// SPDX-License-Identifier: Apache-2.0

//! A request on a [`DeviceDecode`] model: the prompt cache decides where the sequence starts,
//! the prompt (text and image rows) is prefilled in device-sized chunks, then tokens are chosen
//! on host logits (the selector's chain) or on the device ([`DeviceStream`] batches), with a
//! hand-over to host logits when the selector stops allowing device sampling (a lazy grammar).
//! Contract of M3 W5-05 (`ds:serve.rs` `run`, `decode_host`, `decode_device`).
//!
//! BAT-05 ( §5): a request is a resumable [`Run`] whose steps the
//! scheduler interleaves with the other slots' ([`crate::dstep::plan`]); [`run`] takes every step
//! of one request in a row. Each slot of a device keeps its own [`Live`].

use crate::dstep::Phase;
use crate::keys::{Key, prompt_keys};
use crate::persist::{DiskTier, Stored};
use crate::sched::{Event, FinishReason, SelectOutcome, SeqStats, TokenSelector};
use crate::slots::SlotId;
use crate::snap::PromptCache;
use crate::spec::DeviceStream;
use konyok_core::{Error, Result, guard};
use konyok_graph::{DeviceDecode, DeviceSampling};
use konyok_media::{Media, Rows, VisionEncoder};
use konyok_tokenizer::TokenId;
use std::time::Instant;

/// What survives between the requests of one device sequence (slot): its keys and the cache.
#[allow(missing_debug_implementations)]
pub struct Live {
    pub keys: Vec<Key>,
    pub cache: PromptCache<Key, Stored>,
    pub disk: Option<DiskTier>,
}

/// One request.
#[allow(missing_debug_implementations)]
pub struct Job<'a> {
    pub request: u64,
    pub slot: SlotId,
    pub prompt: &'a [TokenId],
    /// Media spans of `prompt`: `(at, media)`, in order, not overlapping.
    pub media: &'a [(usize, &'a Media)],
    pub max_tokens: usize,
    pub use_cache: bool,
    pub selector: &'a mut dyn TokenSelector,
    /// Speculation for device-chosen tokens; `None`: plain stretches.
    pub stream: Option<&'a mut dyn DeviceStream>,
    /// Polled between prefill chunks and decode batches: true ends the request (`Stop`).
    pub cancelled: &'a dyn Fn() -> bool,
    /// Every token as it is booked ([`Event::Token`]).
    pub emit: &'a mut dyn FnMut(Event),
}

/// One prompt span to run: text tokens `a..b`, or rows `from..to` of media item `i`.
#[derive(Debug, Clone, Copy)]
enum Span {
    Text(usize, usize),
    Media(usize, usize, usize),
}

/// The per-step hooks of a request (what a [`Job`] borrows besides its prompt).
#[allow(missing_debug_implementations)]
pub struct Hooks<'a, 'j> {
    /// The request's media ([`Job::media`]).
    pub media: &'a [(usize, &'a Media)],
    pub selector: &'a mut dyn TokenSelector,
    pub stream: Option<&'a mut (dyn DeviceStream + 'j)>,
    pub cancelled: &'a dyn Fn() -> bool,
    pub emit: &'a mut (dyn FnMut(Event) + 'j),
}

/// The token booking of one request: the selector, the events, the generated tokens.
struct Book<'a, 'j> {
    request: u64,
    slot: SlotId,
    max_tokens: usize,
    n_ctx: usize,
    selector: &'a mut dyn TokenSelector,
    cancelled: &'a dyn Fn() -> bool,
    emit: &'a mut (dyn FnMut(Event) + 'j),
    st: &'a mut SeqStats,
    prompt: &'a [TokenId],
    /// The prompt's tokens from here on are text (the rows before may be an image's).
    text_from: usize,
    /// Every booked token (the run ones are the first `dev.pos() - prompt.len()`).
    booked: &'a mut Vec<TokenId>,
}

/// A request's fixed facts for its [`Book`]: id, slot, max tokens, context size.
type Who = (u64, SlotId, usize, usize);

impl<'a, 'j> Book<'a, 'j> {
    fn new(
        who: Who,
        selector: &'a mut dyn TokenSelector,
        cancelled: &'a dyn Fn() -> bool,
        emit: &'a mut (dyn FnMut(Event) + 'j),
        st: &'a mut SeqStats,
        (prompt, text_from): (&'a [TokenId], usize),
        booked: &'a mut Vec<TokenId>,
    ) -> Book<'a, 'j> {
        let (request, slot, max_tokens, context_len) = who;
        Book {
            request,
            slot,
            max_tokens,
            n_ctx: context_len,
            selector,
            cancelled,
            emit,
            st,
            prompt,
            text_from,
            booked,
        }
    }
}

impl Book<'_, '_> {
    /// `dev` holds exactly the request's first `pos` positions, which it has run before. A device
    /// that cannot rewind there keeps fewer ([`DeviceDecode::truncate`]): the rest runs again, in
    /// the calls that made it.
    fn rewind(&self, dev: &mut dyn DeviceDecode, pos: usize) -> Result<()> {
        dev.truncate(pos);
        while dev.pos() < pos {
            again(dev, (self.prompt, self.text_from), self.booked, pos, None)?;
        }
        Ok(())
    }

    /// Book `o` at position `pos` (not run yet): `Some(reason)` ends the request.
    fn book(&mut self, o: SelectOutcome, pos: usize) -> Option<FinishReason> {
        let (id, logprob, last) = match o {
            SelectOutcome::Stop => return Some(FinishReason::Stop),
            SelectOutcome::Last { id, logprob } => (id, logprob, true),
            SelectOutcome::Token { id, logprob } => (id, logprob, false),
        };
        self.st.generated += 1;
        self.booked.push(id);
        (self.emit)(Event::Token {
            request: self.request,
            slot: self.slot,
            id,
            logprob,
        });
        if last {
            Some(FinishReason::Stop)
        } else if self.st.generated >= self.max_tokens || pos + 1 >= self.n_ctx {
            Some(FinishReason::Length)
        } else {
            None
        }
    }
}

/// The next call of a sequence that ran `prompt` and `answer` before, on the way to position
/// `to`: a chunk of the prompt, whose rows are text from `text_from` on, or one token of the
/// answer. `samp`: the chain the sequence's later rows are drawn with.
fn again(
    dev: &mut dyn DeviceDecode,
    (prompt, text_from): (&[TokenId], usize),
    answer: &[TokenId],
    to: usize,
    samp: Option<DeviceSampling>,
) -> Result<()> {
    let at = dev.pos();
    if at < to && at < text_from {
        return Err(Error::Unsupported(format!(
            "going back to position {to} means running the prompt's images again"
        )));
    }
    let (tokens, count) = match at.checked_sub(prompt.len()) {
        None => (&prompt[at..], dev.chunk().max(1)),
        Some(from) => (answer.get(from..).unwrap_or(&[]), 1),
    };
    let count = count.min(tokens.len()).min(to.saturating_sub(at));
    if count == 0 {
        return Err(Error::Internal(format!(
            "position {at} of {to} is not known any more"
        )));
    }
    dev.prefill(&tokens[..count], None, false, samp, &[])?;
    Ok(())
}

/// Where a request is.
#[derive(Debug)]
enum Dec {
    /// Prompt spans to go: span `sp`, its next position `at` (`None`: the span has not started).
    Prefill { sp: usize, at: Option<usize> },
    /// Tokens chosen on host logits ([`Run::logits`]: the newest position's).
    Host,
    /// Tokens chosen on the device: `batch` (its last one not run) from position `first_pos`.
    Device {
        batch: Vec<TokenId>,
        first_pos: usize,
    },
}

/// A request in progress on one device sequence (BAT-05): its prompt is prefilled one chunk per
/// [`Run::step`], then each step books and runs one decode round (one token on host logits, or
/// one batch of device-chosen tokens). Running every step of a request in order on its sequence
/// makes exactly the device calls of [`run`], so the request's tokens do not depend on what other
/// sequences of the device do between its steps.
#[allow(missing_debug_implementations)]
pub struct Run {
    request: u64,
    slot: SlotId,
    prompt: Vec<TokenId>,
    pk: Vec<Key>,
    max_tokens: usize,
    n_ctx: usize,
    spans: Vec<Span>,
    /// The encoded rows of the media span in progress, and the media's first position.
    rows: Option<(Rows, usize)>,
    samp: Option<DeviceSampling>,
    dsamp: Option<DeviceSampling>,
    uni0: Vec<f32>,
    st: SeqStats,
    logits: Vec<f32>,
    /// What [`Run::choose`] chose on `logits`, for the next [`Run::book_row`].
    choice: Option<Result<SelectOutcome>>,
    booked: Vec<TokenId>,
    /// [`Book::text_from`].
    text_from: usize,
    dec: Dec,
}

impl Run {
    /// Start `job`'s request on `dev`'s selected sequence: validate it, let the prompt cache
    /// decide where the sequence starts (`live`), plan the prompt spans. Nothing of the prompt
    /// runs yet. `job.stream`, `cancelled` and `emit` are not kept (they are [`Run::step`]'s).
    pub fn start(
        dev: &mut dyn DeviceDecode,
        venc: Option<&dyn VisionEncoder>,
        live: &mut Live,
        job: &mut Job<'_>,
    ) -> Result<Run> {
        let prompt = job.prompt;
        let media = job.media;
        let st = SeqStats {
            prompt_tokens: prompt.len(),
            ..SeqStats::default()
        };
        if prompt.is_empty() {
            return Err(Error::InvalidInput("empty prompt".into()));
        }
        if prompt.len() >= dev.n_ctx() {
            return Err(Error::InvalidInput(format!(
                "the prompt has {} tokens; the context size is {}",
                prompt.len(),
                dev.n_ctx()
            )));
        }
        if !media.is_empty() && venc.is_none() {
            return Err(Error::Unsupported(
                "image input: this model has no vision encoder".into(),
            ));
        }
        let pk = prompt_keys(prompt, media)?;
        let keys = &mut live.keys;
        keys.truncate(dev.pos());
        let samp = job
            .selector
            .device_sampling()
            .filter(|d| !d.has_ban() || dev.bans());
        let dsamp = samp.filter(|d| !d.greedy());
        let uni0 = if dsamp.is_some() {
            vec![job.selector.uniform() as f32, 0.0]
        } else {
            Vec::new()
        };
        let o = live.cache.prepare(dev, keys, &pk, job.use_cache)?;
        if let Some(d) = &live.disk {
            d.drain(&mut live.cache, None);
        }
        let keep = o.keep;
        if let Some(e) = &o.load_error {
            eprintln!(
                "konyok-cache: prompt cache: restore failed, snapshot dropped (live prefix {}): {e}",
                o.keep_live
            );
        }
        if let Some((n, bytes, s)) = o.saved {
            eprintln!(
                "konyok-cache: prompt cache: saved {n} positions ({:.2} GB) in {:.3}s",
                bytes as f64 / 1e9,
                s
            );
        }
        if let Some((p, s)) = o.restored {
            eprintln!(
                "konyok-cache: prompt cache: restored {p} positions{} in {:.3}s (live prefix {})",
                if o.from_disk { " from disk" } else { "" },
                s,
                o.keep_live
            );
        }
        let mut spans = Vec::new();
        let mut at = keep;
        for (i, &(m_at, m)) in media.iter().enumerate() {
            if m_at + m.n_tokens <= at {
                continue;
            }
            if m_at > at {
                spans.push(Span::Text(at, m_at));
            }
            spans.push(Span::Media(i, at.max(m_at), m_at + m.n_tokens));
            at = m_at + m.n_tokens;
        }
        if at < prompt.len() {
            spans.push(Span::Text(at, prompt.len()));
        }
        let mut r = Run {
            request: job.request,
            slot: job.slot,
            prompt: prompt.to_vec(),
            pk,
            max_tokens: job.max_tokens,
            n_ctx: dev.n_ctx(),
            spans,
            rows: None,
            samp,
            dsamp,
            uni0,
            st,
            logits: Vec::new(),
            choice: None,
            booked: Vec::new(),
            text_from: media.last().map_or(0, |&(at, m)| at + m.n_tokens),
            dec: Dec::Prefill { sp: 0, at: None },
        };
        r.st.cached_tokens = keep;
        if r.spans.is_empty() {
            r.decode(dev);
        }
        Ok(r)
    }

    /// What the step policy sees ([`crate::dstep`]).
    pub fn phase(&self) -> Phase {
        match &self.dec {
            Dec::Prefill { sp, at } => {
                let next = match (self.spans.get(*sp), at) {
                    (_, Some(a)) => *a,
                    (Some(Span::Text(a, _) | Span::Media(_, a, _)), None) => *a,
                    (None, None) => self.prompt.len(),
                };
                Phase::Prefill {
                    left: self.prompt.len().saturating_sub(next),
                }
            }
            Dec::Host | Dec::Device { .. } => Phase::Decode,
        }
    }

    /// The request's statistics so far.
    pub fn stats(&self) -> &SeqStats {
        &self.st
    }

    /// The request's id and slot.
    pub fn request(&self) -> (u64, SlotId) {
        (self.request, self.slot)
    }

    fn who(&self) -> Who {
        (self.request, self.slot, self.max_tokens, self.n_ctx)
    }

    /// Prompt done: decode from here on.
    fn decode(&mut self, dev: &mut dyn DeviceDecode) {
        self.dec = match self.samp {
            Some(_) => Dec::Device {
                batch: vec![dev.chosen()],
                first_pos: dev.pos(),
            },
            None => Dec::Host,
        };
    }

    /// One step on `dev`'s selected sequence (the request's): the next prefill chunk, or one
    /// decode round. `Some(reason)`: the request ended (then, as after an `Err` while decoding,
    /// `live`'s keys are the positions the sequence holds).
    pub fn step(
        &mut self,
        dev: &mut dyn DeviceDecode,
        venc: Option<&dyn VisionEncoder>,
        live: &mut Live,
        h: Hooks<'_, '_>,
    ) -> Result<Option<FinishReason>> {
        if let Dec::Prefill { .. } = self.dec {
            return self.prefill(dev, venc, live, h.media, h.cancelled);
        }
        let Hooks {
            media: _,
            selector,
            stream,
            cancelled,
            emit,
        } = h;
        let device = self.samp.is_some();
        let mut bk = Book::new(
            self.who(),
            selector,
            cancelled,
            emit,
            &mut self.st,
            (&self.prompt, self.text_from),
            &mut self.booked,
        );
        let mut stream = stream;
        let r = match &mut self.dec {
            Dec::Host => host_round(dev, &mut self.logits, &mut bk),
            Dec::Device { batch, first_pos } => {
                let samp = self.samp.unwrap_or(DeviceSampling {
                    temperature: 0.0,
                    top_k: 1,
                    top_p: 1.0,
                    min_p: 0.0,
                    ban: [konyok_graph::NO_BAN; konyok_graph::BAN_MAX],
                });
                match device_round(dev, samp, stream.as_deref_mut(), &mut bk, batch, first_pos) {
                    Ok(Round::Host(logits)) => {
                        self.logits = logits;
                        self.dec = Dec::Host;
                        Ok(None)
                    }
                    Ok(Round::Next) => Ok(None),
                    Ok(Round::End(why)) => Ok(Some(why)),
                    Err(e) => Err(e),
                }
            }
            Dec::Prefill { .. } => Ok(None),
        };
        if matches!(r, Ok(Some(_)) | Err(_)) {
            if device && let Some(s) = stream {
                let [v, d, a] = s.counts();
                (
                    self.st.spec_verifies,
                    self.st.spec_drafted,
                    self.st.spec_accepted,
                ) = (v, d, a);
            }
            self.settle(dev, live);
        }
        r
    }

    /// BAT-05: the next decode round can be one row of a call shared with other sequences
    /// ([`Run::book_row`] .. [`DeviceDecode::verify_many`] .. [`Run::ran_row`]): its prompt is
    /// done.
    pub fn row_decode(&self) -> bool {
        !matches!(self.dec, Dec::Prefill { .. })
    }

    /// The request chooses its next token on the host: the row [`Run::book_row`] names comes back
    /// with its logits ([`VerifyCall::logits`](konyok_graph::VerifyCall::logits), then
    /// [`Run::ran_logits`]).
    pub fn needs_logits(&self) -> bool {
        matches!(self.dec, Dec::Host)
    }

    /// Chooses the token the next [`Run::book_row`] books, for a request that needs its logits. It
    /// touches nothing but the request, so the requests of a step choose at the same time.
    pub fn choose(&mut self, selector: &mut dyn TokenSelector) {
        if self.needs_logits() {
            self.choice = Some(guard::catch("token choice", || {
                on_logits(selector, self.slot, &self.logits)
            }));
        }
    }

    /// The first half of a one-row decode round on `dev`'s selected sequence (the request's):
    /// book the tokens the last row chose, or the one chosen here on its logits, then the token to
    /// run next at `dev.pos()` and its uniforms ([`RowStep::Run`]); or the request's end
    /// ([`RowStep::End`]; `live`'s keys are then the positions the sequence holds). A lazy grammar
    /// moves the request to host logits, from the row this round names on. The one-row rounds of a
    /// request make the same device calls whether its rows share a call or not.
    pub fn book_row(
        &mut self,
        dev: &mut dyn DeviceDecode,
        live: &mut Live,
        h: Hooks<'_, '_>,
    ) -> Result<RowStep> {
        let Hooks {
            selector,
            cancelled,
            emit,
            ..
        } = h;
        let who = self.who();
        let mut bk = Book::new(
            who,
            selector,
            cancelled,
            emit,
            &mut self.st,
            (&self.prompt, self.text_from),
            &mut self.booked,
        );
        let r = match &mut self.dec {
            Dec::Prefill { .. } => Err(Error::Internal("book_row: the prompt is not done".into())),
            Dec::Host => {
                let choice = self.choice.take();
                let choice =
                    choice.unwrap_or_else(|| on_logits(bk.selector, bk.slot, &self.logits));
                book_host(dev, choice, &mut bk)
            }
            Dec::Device { batch, first_pos } => {
                let booked = book_batch(dev, &mut bk, batch, *first_pos);
                if matches!(booked, Ok(Booked::Next(_))) {
                    *first_pos = dev.pos() + 1;
                }
                booked
            }
        };
        let step = match r {
            Ok(Booked::Next(last)) => {
                let uniforms = match (&self.dec, self.samp) {
                    (Dec::Device { .. }, Some(samp)) if !samp.greedy() => {
                        vec![bk.selector.uniform() as f32, 0.0]
                    }
                    _ => Vec::new(),
                };
                return Ok(RowStep::Run { last, uniforms });
            }
            Ok(Booked::Host(last)) => {
                self.dec = Dec::Host;
                return Ok(RowStep::Run {
                    last,
                    uniforms: Vec::new(),
                });
            }
            Ok(Booked::End(why)) => Ok(RowStep::End(why)),
            Err(e) => Err(e),
        };
        self.settle(dev, live);
        step
    }

    /// The second half of a one-row round: the row of [`RowStep::Run`] ran and chose `chosen`
    /// (booked by the next [`Run::book_row`]).
    pub fn ran_row(&mut self, chosen: TokenId) {
        self.ran_rows(vec![chosen]);
    }

    /// [`Run::ran_row`] of a row with drafts: `tokens` are the kept drafts and the device's next
    /// choice (`tokens[i]` at the round's position + 1 + `i`; the device ran all but the last).
    pub fn ran_rows(&mut self, tokens: Vec<TokenId>) {
        if let Dec::Device { batch, .. } = &mut self.dec {
            *batch = tokens;
        }
    }

    /// [`Run::ran_row`] of a request that chooses on the host: the row's logits.
    pub fn ran_logits(&mut self, logits: Vec<f32>) {
        self.logits = logits;
    }

    /// Tokens the request's next round may still give at `pos` (its token limit and context).
    pub fn room(&self, pos: usize) -> usize {
        self.max_tokens
            .saturating_sub(self.st.generated)
            .min(self.n_ctx.saturating_sub(pos + 1))
            .max(1)
    }

    /// The one-row round failed: `live`'s keys are the positions the sequence holds.
    pub fn row_failed(&mut self, dev: &mut dyn DeviceDecode, live: &mut Live) {
        self.settle(dev, live);
    }

    /// One call of the request's positions `dev.pos()..to`, which it has run before: the next
    /// chunk of its prompt, or the next token of its answer.
    pub(crate) fn run_again(&self, dev: &mut dyn DeviceDecode, to: usize) -> Result<()> {
        let mut answer = self.booked.clone();
        if let Dec::Device { batch, .. } = &self.dec {
            answer.extend_from_slice(batch);
        }
        again(dev, (&self.prompt, self.text_from), &answer, to, self.dsamp)
    }

    /// At the request's end: `live`'s keys are the prompt's, then the generated tokens the
    /// sequence ran.
    fn settle(&mut self, dev: &mut dyn DeviceDecode, live: &mut Live) {
        let keys = &mut live.keys;
        let run = dev
            .pos()
            .saturating_sub(self.prompt.len())
            .min(self.booked.len());
        keys.truncate(self.prompt.len().min(dev.pos()));
        keys.extend(self.booked[..run].iter().map(|&t| Key::Tok(t)));
    }

    /// The next prefill chunk (a media span's rows are encoded when it starts).
    fn prefill(
        &mut self,
        dev: &mut dyn DeviceDecode,
        venc: Option<&dyn VisionEncoder>,
        live: &mut Live,
        media: &[(usize, &Media)],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<FinishReason>> {
        let Dec::Prefill { sp, at } = self.dec else {
            return Ok(None);
        };
        let Some(&span) = self.spans.get(sp) else {
            self.decode(dev);
            return Ok(None);
        };
        let (a, b) = match span {
            Span::Text(a, b) => (a, b),
            Span::Media(i, a, b) => {
                if at.is_none() {
                    if cancelled() {
                        return Ok(Some(FinishReason::Stop));
                    }
                    let (m_at, m) = *media
                        .get(i)
                        .ok_or_else(|| Error::Internal(format!("media item {i}")))?;
                    let enc = venc.ok_or_else(|| Error::Internal("no vision encoder".into()))?;
                    let t0 = Instant::now();
                    let r = enc.encode(m)?;
                    if r.n != m.n_tokens {
                        return Err(Error::Internal(format!(
                            "image block of {} rows, planned {}",
                            r.n, m.n_tokens
                        )));
                    }
                    eprintln!(
                        "konyok-cache: image: {} tokens encoded in {:.3}s",
                        r.n,
                        t0.elapsed().as_secs_f64()
                    );
                    self.rows = Some((r, m_at));
                }
                (a, b)
            }
        };
        let at = at.unwrap_or(a);
        if cancelled() {
            return Ok(Some(FinishReason::Stop));
        }
        let chunk = dev.chunk().max(1);
        let end = (at + chunk).min(b);
        let last = end == self.prompt.len();
        let part = match (span, &self.rows) {
            (Span::Media(..), Some((r, m_at))) => Some(Rows {
                n: end - at,
                dim: r.dim,
                data: r.data[(at - m_at) * r.dim..(end - m_at) * r.dim].to_vec(),
                grid: r.grid,
            }),
            _ => None,
        };
        if let Some(&next) = self.prompt.get(end) {
            dev.prefill_next(next);
        }
        let lg = dev.prefill(
            &self.prompt[at..end],
            part.as_ref(),
            last,
            if last { self.dsamp } else { None },
            if last { &self.uni0 } else { &[] },
        )?;
        if last {
            self.logits = lg;
        }
        live.keys.extend_from_slice(&self.pk[at..end]);
        self.dec = if end < b {
            Dec::Prefill { sp, at: Some(end) }
        } else {
            self.rows = None;
            Dec::Prefill {
                sp: sp + 1,
                at: None,
            }
        };
        if end >= b && sp + 1 == self.spans.len() {
            self.decode(dev);
        }
        Ok(None)
    }
}

/// Run `job` on `dev` (`venc`: for its media); returns why it ended and its statistics.
pub fn run(
    dev: &mut dyn DeviceDecode,
    venc: Option<&dyn VisionEncoder>,
    live: &mut Live,
    mut job: Job<'_>,
) -> Result<(FinishReason, SeqStats)> {
    let mut r = Run::start(dev, venc, live, &mut job)?;
    dev.will_draft(job.stream.is_some());
    let Job {
        media,
        selector,
        mut stream,
        cancelled,
        emit,
        ..
    } = job;
    loop {
        let h = Hooks {
            media,
            selector: &mut *selector,
            stream: stream.as_deref_mut(),
            cancelled,
            emit: &mut *emit,
        };
        if let Some(why) = r.step(dev, venc, live, h)? {
            return Ok((why, r.st));
        }
    }
}

/// One decode round on host logits (the selector's chain): `logits` are those of the newest
/// position.
fn host_round(
    dev: &mut dyn DeviceDecode,
    logits: &mut Vec<f32>,
    bk: &mut Book<'_, '_>,
) -> Result<Option<FinishReason>> {
    if (bk.cancelled)() {
        return Ok(Some(FinishReason::Stop));
    }
    let choice = on_logits(bk.selector, bk.slot, logits);
    match book_host(dev, choice, bk)? {
        Booked::End(why) => Ok(Some(why)),
        Booked::Next(last) | Booked::Host(last) => {
            *logits = dev.prefill(&[last], None, true, None, &[])?;
            Ok(None)
        }
    }
}

/// `selector`'s next token on `logits`.
fn on_logits(
    selector: &mut dyn TokenSelector,
    slot: SlotId,
    logits: &[f32],
) -> Result<SelectOutcome> {
    selector
        .select_host(slot, logits)
        .ok_or_else(|| Error::Unsupported("the selector needs host logits".into()))?
}

/// Books the token chosen on the newest position's logits; nothing runs.
fn book_host(
    dev: &mut dyn DeviceDecode,
    choice: Result<SelectOutcome>,
    bk: &mut Book<'_, '_>,
) -> Result<Booked> {
    if (bk.cancelled)() {
        return Ok(Booked::End(FinishReason::Stop));
    }
    if let Some(why) = bk.book(choice?, dev.pos()) {
        return Ok(Booked::End(why));
    }
    Ok(Booked::Next(*bk.booked.last().unwrap_or(&0)))
}

/// What [`Run::book_row`] leaves.
#[derive(Debug, Clone, PartialEq)]
pub enum RowStep {
    /// Run `last` at the sequence's position (one row; `uniforms` its random draws, empty when greedy).
    Run { last: TokenId, uniforms: Vec<f32> },
    /// The request ended.
    End(FinishReason),
}

/// What booking a round's tokens left.
enum Booked {
    /// This token is to run next.
    Next(TokenId),
    /// A lazy grammar triggered at this token, which is to run next: decode goes on on host logits.
    Host(TokenId),
    End(FinishReason),
}

/// What a device round left.
enum Round {
    /// The next batch is in `batch`.
    Next,
    /// A lazy grammar triggered: decode goes on on these host logits.
    Host(Vec<f32>),
    End(FinishReason),
}

/// One decode round with the tokens chosen on the device (the prompt's last row is done: its
/// token is [`DeviceDecode::chosen`]): book `batch` (`batch[i]` at `first_pos + i`; all but the last
/// have run) with the selector, then run the next batch of [`DeviceStream::next`] (or a plain
/// stretch); a stop inside a batch rewinds the device to the kept tokens.
fn device_round(
    dev: &mut dyn DeviceDecode,
    samp: DeviceSampling,
    stream: Option<&mut (dyn DeviceStream + '_)>,
    bk: &mut Book<'_, '_>,
    batch: &mut Vec<TokenId>,
    first_pos: &mut usize,
) -> Result<Round> {
    let last = match book_batch(dev, bk, batch, *first_pos)? {
        Booked::Next(last) => last,
        Booked::Host(last) => {
            let logits = dev.prefill(&[last], None, true, None, &[])?;
            return Ok(Round::Host(logits));
        }
        Booked::End(why) => return Ok(Round::End(why)),
    };
    let p = dev.pos();
    let room = bk
        .max_tokens
        .saturating_sub(bk.st.generated)
        .min(bk.n_ctx.saturating_sub(p + 1))
        .max(1);
    let sel = &mut *bk.selector;
    *batch = match stream {
        Some(s) => s.next(dev, last, room, &mut || sel.uniform() as f32)?,
        None => {
            let n = room.min(32);
            let u: Vec<f32> = if samp.greedy() {
                Vec::new()
            } else {
                (0..n).flat_map(|_| [sel.uniform() as f32, 0.0]).collect()
            };
            dev.stretch(last, n, &u)?
        }
    };
    *first_pos = p + 1;
    Ok(Round::Next)
}

/// Book `batch` (`batch[i]` at `first_pos + i`; all but the last have run) with the selector, up
/// to a stop, a cancel or the token that triggers a lazy grammar; the device then holds the
/// positions before the token to run next.
fn book_batch(
    dev: &mut dyn DeviceDecode,
    bk: &mut Book<'_, '_>,
    batch: &[TokenId],
    first_pos: usize,
) -> Result<Booked> {
    let first_pos = &first_pos;
    for (i, &t) in batch.iter().enumerate() {
        let o = bk.selector.accept_chosen(bk.slot, t)?;
        if let Some(why) = bk.book(o, *first_pos + i) {
            dev.truncate(*first_pos + i);
            return Ok(Booked::End(why));
        }
        if bk.selector.device_sampling().is_none() {
            bk.rewind(dev, *first_pos + i)?;
            return Ok(Booked::Host(t));
        }
    }
    if (bk.cancelled)() {
        dev.truncate(*first_pos + batch.len() - 1);
        return Ok(Booked::End(FinishReason::Stop));
    }
    Ok(Booked::Next(*batch.last().unwrap_or(&0)))
}
