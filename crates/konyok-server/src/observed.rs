// SPDX-License-Identifier: Apache-2.0

//! A body that passes another one through and shows every poll of it to an observer.

use axum::body::{Body, Bytes, HttpBody};
use std::pin::Pin;
use std::task::{Context, Poll};

/// What a poll of a body returns.
pub(crate) type Polled = Poll<Option<Result<http_body::Frame<Bytes>, axum::Error>>>;

/// Sees every poll of a body; it lives as long as the body.
pub(crate) trait Observer: Send + Unpin + 'static {
    /// An error ends the body in place of `polled`.
    fn see(&mut self, context: &mut Context<'_>, polled: &Polled) -> Result<(), axum::Error>;
}

/// Keeps a value until the body ends.
impl Observer for tokio::sync::OwnedSemaphorePermit {
    fn see(&mut self, _context: &mut Context<'_>, _polled: &Polled) -> Result<(), axum::Error> {
        Ok(())
    }
}

/// `inner`, watched by `observer`.
pub(crate) fn observed(inner: Body, observer: impl Observer) -> Body {
    Body::new(Observed { inner, observer })
}

struct Observed<O> {
    inner: Body,
    observer: O,
}

impl<O: Observer> HttpBody for Observed<O> {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Polled {
        let polled = Pin::new(&mut self.inner).poll_frame(context);
        match self.observer.see(context, &polled) {
            Ok(()) => polled,
            Err(error) => Poll::Ready(Some(Err(error))),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}
