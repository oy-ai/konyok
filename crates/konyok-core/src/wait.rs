// SPDX-License-Identifier: Apache-2.0

//! Waiting in tests, the one place where a test sleeps. It lives in this crate because the tests of
//! every crate need it.
//!
//! A test names the condition it waits for and never how long that takes. First choice is a signal
//! from the code under test (a channel, a thread's end) or a clock the test moves itself
//! ([`crate::ManualClock`]); this is for what can only be looked at. [`LIMIT`] protects against
//! hanging and says what was missing: no test's result may depend on it.

use crate::clock::pause;
use std::future::poll_fn;
use std::task::Poll;
use std::time::{Duration, Instant};

/// Far beyond what any condition needs on the busiest machine.
pub const LIMIT: Duration = Duration::from_secs(120);

const LOOK: Duration = Duration::from_millis(1);

fn look(what: &str, end: Instant, done: &mut impl FnMut() -> bool) -> bool {
    let is_done = done();
    if !is_done {
        assert!(Instant::now() < end, "{LIMIT:?} passed without: {what}");
        pause(LOOK);
    }
    is_done
}

/// Block until `done` holds; `what` is the condition in words.
pub fn until(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + LIMIT;
    while !look(what, end, &mut done) {}
}

/// [`until`] in a task: between two looks the other tasks of the runtime go on.
pub async fn until_async(what: &str, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + LIMIT;
    poll_fn(|context| {
        if look(what, end, &mut done) {
            return Poll::Ready(());
        }
        context.waker().wake_by_ref();
        Poll::Pending
    })
    .await;
}

/// [`until_async`] for a condition that has to be asked for: a request to the server under test.
pub async fn until_answer(what: &str, mut done: impl AsyncFnMut() -> bool) {
    let end = Instant::now() + LIMIT;
    loop {
        let mut answer = Some(done().await);
        if look(what, end, &mut || answer.take() == Some(true)) {
            return;
        }
    }
}

/// Stands in for a device that takes `time` for its work. No result may depend on it.
pub fn work(time: Duration) {
    pause(time);
}

/// The value `future` has at its first poll, if it is ready then: after it a pending one has
/// registered with whatever it waits for.
pub async fn first_poll<F: Future + Unpin>(future: &mut F) -> Option<F::Output> {
    poll_fn(|context| {
        Poll::Ready(match std::pin::Pin::new(&mut *future).poll(context) {
            Poll::Ready(value) => Some(value),
            Poll::Pending => None,
        })
    })
    .await
}
