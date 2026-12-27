// SPDX-License-Identifier: Apache-2.0

//! Limits that keep one client from taking the server away from the others (`[server.limits]`).
//!
//! * Connections: at most `max_connections` per listener (fewer when the system lets the process
//!   open too few files, [`Limits::fitted`]), and a connection that does not finish
//!   its request headers in `header_timeout_seconds` is closed, as is one that takes nothing of
//!   an answer for that long ([`crate::tls::serve`]).
//! * Bodies: a request body must arrive within `body_timeout_seconds` (408), and the bodies being read
//!   and parsed hold at most `max_buffered_mib` together (503). A JSON body counts with the tree
//!   it is parsed into, which can take a hundred times its bytes. One body is bounded by
//!   `[server] max_body_mib` and by the whole budget (413).
//! * Requests: at most `max_requests` inference requests are prepared, queued, running or
//!   streaming at a time; the next one gets 503 with `Retry-After`. A request is counted after its
//!   body has arrived, so a slow upload holds no place.
//! * Tokens: `max_output_tokens` bounds the answer of every request.

use crate::observed::{Observer, Polled, observed};
use crate::{ApiError, AppState};
use axum::body::HttpBody;
use axum::extract::{Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use konyok_core::Error;
use serde::{Deserialize, Serialize};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// `[server.limits]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Limits {
    /// Open connections per listener; a further one is closed at once.
    pub max_connections: usize,
    /// Seconds a connection may take for the headers of a request, the wait for it included (an
    /// idle connection is closed after this time), and seconds a client may leave a ready answer
    /// unread.
    pub header_timeout_seconds: u64,
    /// Seconds a request body may take to arrive.
    pub body_timeout_seconds: u64,
    /// MiB of request bodies, with the JSON trees of them, held at a time.
    pub max_buffered_mib: u32,
    /// Inference requests at a time, waiting ones included.
    pub max_requests: usize,
    /// Most tokens in one answer (absent: the context size is the only bound).
    pub max_output_tokens: Option<usize>,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_connections: 1024,
            header_timeout_seconds: 120,
            body_timeout_seconds: 120,
            max_buffered_mib: 1024,
            max_requests: 256,
            max_output_tokens: None,
        }
    }
}

/// Files a server opens besides its connections: weights, logs, caches, child processes.
const OTHER_FILES: u64 = 512;

/// Connections of each of `listeners` listeners when the process may open `files` files.
fn connections_within(files: u64, listeners: u64, wanted: usize) -> usize {
    let spare = files.saturating_sub(OTHER_FILES).max(files / 2);
    let each = usize::try_from(spare / listeners.max(1)).unwrap_or(usize::MAX);
    wanted.min(each).max(1)
}

impl Limits {
    /// These limits with a number of connections that leaves files for the rest of the server.
    /// The process's own limit of open files is raised for it when the system allows that (macOS
    /// starts services with 256).
    pub fn fitted(self, listeners: usize) -> Limits {
        let count = listeners as u64;
        let wanted = (self.max_connections as u64)
            .saturating_mul(count)
            .saturating_add(OTHER_FILES);
        let Some(files) = open_files(wanted) else {
            return self;
        };
        let max_connections = connections_within(files, count, self.max_connections);
        if max_connections < self.max_connections {
            tracing::warn!(
                files,
                max_connections,
                "the limit of open files is too low for [server.limits] max_connections"
            );
        }
        Limits {
            max_connections,
            ..self
        }
    }
}

/// How many files the process may open, raised to `wanted` when it is less and the system allows
/// it; `None`: no limit.
#[cfg(unix)]
fn open_files(wanted: u64) -> Option<u64> {
    use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};
    let now = getrlimit(Resource::Nofile);
    let current = now.current?;
    if current >= wanted {
        return Some(current);
    }
    let raised = now.maximum.map_or(wanted, |most| most.min(wanted));
    let limit = Rlimit {
        current: Some(raised),
        maximum: now.maximum,
    };
    match setrlimit(Resource::Nofile, limit) {
        Ok(()) => Some(raised),
        Err(_) => Some(current),
    }
}

#[cfg(not(unix))]
fn open_files(_wanted: u64) -> Option<u64> {
    None
}

/// The shared counters behind [`Limits`].
#[derive(Debug)]
pub struct Gates {
    requests: Arc<Semaphore>,
    /// One permit per KiB of body.
    buffered: Arc<Semaphore>,
    /// All permits of `buffered`.
    budget: usize,
    body_timeout: Duration,
}

impl Gates {
    /// Counters for `limits`.
    pub fn new(limits: &Limits) -> Gates {
        let buffered = usize::try_from(limits.max_buffered_mib)
            .unwrap_or(usize::MAX)
            .saturating_mul(1024)
            .min(Semaphore::MAX_PERMITS);
        Gates {
            requests: Arc::new(Semaphore::new(
                limits.max_requests.min(Semaphore::MAX_PERMITS),
            )),
            buffered: Arc::new(Semaphore::new(buffered)),
            budget: buffered,
            body_timeout: Duration::from_secs(limits.body_timeout_seconds),
        }
    }
}

/// Why a body was cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cut {
    Slow,
    /// Others hold the budget.
    Full,
    /// The body alone is over the budget.
    Large,
}

/// Bytes a parsed JSON object takes: one B-tree leaf with room for eleven members.
const OBJECT: usize = 640;
/// Bytes a further array or object member takes, its key and spare capacity included.
const MEMBER: usize = 128;

/// Counts what the JSON tree of a body takes while the bytes arrive.
#[derive(Debug, Default)]
struct Tree {
    in_string: bool,
    escaped: bool,
}

impl Tree {
    fn bytes(&mut self, part: &[u8]) -> usize {
        let mut total = 0usize;
        for byte in part {
            if self.escaped {
                self.escaped = false;
            } else if self.in_string {
                match byte {
                    b'\\' => self.escaped = true,
                    b'"' => self.in_string = false,
                    _ => {}
                }
            } else {
                total += match byte {
                    b'"' => {
                        self.in_string = true;
                        0
                    }
                    b'{' => OBJECT,
                    b'[' | b',' => MEMBER,
                    _ => 0,
                };
            }
        }
        total
    }
}

/// What a request's body holds, shared by the body and [`body_guard`].
#[derive(Debug, Default)]
struct Held {
    permit: Option<OwnedSemaphorePermit>,
    cut: Option<Cut>,
}

/// Gives a request body a deadline and a share of the buffer budget.
struct Metered {
    deadline: Pin<Box<tokio::time::Sleep>>,
    budget: Arc<Semaphore>,
    most: usize,
    held: Arc<Mutex<Held>>,
    received: usize,
    tree: Tree,
}

impl Metered {
    /// Takes the budget for `more` bytes, or says why there is none.
    fn charge(&mut self, more: usize) -> Option<Cut> {
        let before = self.received.div_ceil(1024);
        self.received = self.received.saturating_add(more);
        let units = self.received.div_ceil(1024) - before;
        if units == 0 {
            return None;
        }
        if before + units > self.most {
            return Some(Cut::Large);
        }
        let Some(permit) = u32::try_from(units)
            .ok()
            .and_then(|units| self.budget.clone().try_acquire_many_owned(units).ok())
        else {
            return Some(Cut::Full);
        };
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        match held.permit.as_mut() {
            Some(all) => all.merge(permit),
            None => held.permit = Some(permit),
        }
        None
    }

    fn cut(&self, cut: Cut) -> axum::Error {
        self.held.lock().unwrap_or_else(PoisonError::into_inner).cut = Some(cut);
        axum::Error::new(std::io::Error::other("request body refused"))
    }
}

impl Observer for Metered {
    fn see(&mut self, context: &mut Context<'_>, polled: &Polled) -> Result<(), axum::Error> {
        let cut = match polled {
            Poll::Ready(Some(Ok(frame))) => {
                let part = frame.data_ref().map_or(&[][..], |data| &data[..]);
                let more = part.len() + self.tree.bytes(part);
                self.charge(more)
            }
            Poll::Ready(_) => None,
            Poll::Pending => {
                let late = self.deadline.as_mut().poll(context).is_ready();
                late.then_some(Cut::Slow)
            }
        };
        cut.map_or(Ok(()), |cut| Err(self.cut(cut)))
    }
}

/// Puts every request body behind the deadline and the buffer budget; the budget is held until the
/// handler has answered. A cut body is answered here (408 / 503), whatever the handler made of it.
pub(crate) async fn body_guard(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    if request.body().is_end_stream() {
        return next.run(request).await;
    }
    let held = Arc::new(Mutex::new(Held::default()));
    let request = request.map(|inner| {
        let metered = Metered {
            deadline: Box::pin(tokio::time::sleep(state.gates.body_timeout)),
            budget: state.gates.buffered.clone(),
            most: state.gates.budget,
            held: held.clone(),
            received: 0,
            tree: Tree::default(),
        };
        observed(inner, metered)
    });
    let response = next.run(request).await;
    let cut = held.lock().unwrap_or_else(PoisonError::into_inner).cut;
    match cut {
        None => response,
        Some(Cut::Slow) => crate::refuse(
            StatusCode::REQUEST_TIMEOUT,
            "timeout",
            "the request body did not arrive in time",
        ),
        Some(Cut::Large) => crate::refuse(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_input",
            "the request body takes more memory than [server.limits] max_buffered_mib",
        ),
        Some(Cut::Full) => ApiError(Error::Busy(
            "too many request bodies in flight; retry".into(),
        ))
        .into_response(),
    }
}

/// Lets at most `max_requests` inference requests in; the next one gets 503 with `Retry-After`.
pub(crate) async fn admission(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    if request.method() != Method::POST {
        return next.run(request).await;
    }
    let Ok(place) = state.gates.requests.clone().try_acquire_owned() else {
        let error = Error::Busy("the server is at its request limit; retry".into());
        return ApiError(error).into_response();
    };
    let response = next.run(request).await;
    response.map(|inner| observed(inner, place))
}

#[cfg(test)]
mod tests {
    use super::connections_within;

    #[test]
    fn connections_leave_files_for_the_rest() {
        assert_eq!(connections_within(4096, 1, 1024), 1024);
        assert_eq!(connections_within(1536, 1, 1024), 1024);
        assert_eq!(connections_within(1024, 1, 1024), 512);
        assert_eq!(connections_within(256, 1, 1024), 128);
        assert_eq!(connections_within(256, 2, 1024), 64);
        assert_eq!(connections_within(0, 1, 1024), 1);
    }
}
