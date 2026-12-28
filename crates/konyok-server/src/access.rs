// SPDX-License-Identifier: Apache-2.0

//! Who may use a listener: the API key, the admin routes, and the rules that keep a server off
//! the local machine closed unless its owner opened it.
//!
//! * A listener on a loopback address answers everything, as before.
//! * Any other listener must authenticate its clients (`bearer_file`, or TLS with `client_ca`);
//!   without that the server refuses to start ([`ListenerConfig::check`]).
//! * The key comes from `Authorization: Bearer <key>`; a request without that header may present
//!   the same key as `x-api-key: <key>` (the scheme the Anthropic Messages API uses). `Authorization`
//!   goes first: a request carrying it is judged by it alone, so a wrong `Authorization` stays a
//!   refusal even beside a right `x-api-key`. The admin keys work the same way.
//! * The admin routes (`/admin/...`, `/unload`, `/api/models/unload...`, `/upstream/...`: they load
//!   and unload models and reach the supervised children) answer 403 on such a listener. The
//!   holder of a key from `admin_bearer_file` may use them there; `admin = false` closes them on a
//!   loopback listener too (one that a reverse proxy forwards to).
//! * [`Exposure`] is the owner's explicit way out, written in the config of that listener:
//!   `insecure_open = "api"` or `"all"`.
//! * `bearer_report_only = true` checks the key, logs who came without one, and lets the request
//!   pass: a listener that was open can move to a key without cutting a client off.
//!
//! The admin routes carry [`admin_only`] themselves, so a listener served without
//! [`with_access`] is still closed off the local machine. A request that came through no listener
//! (in-process dispatch) passes; its caller has its own rules.

use crate::tls::{Bearer, ListenerConfig, unauthorized};
use crate::{ListenerAddress, PeerAddress, refuse};
use axum::Router;
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::Response;
use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::{IpAddr, ToSocketAddrs};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How far the owner opened a listener that is not on a loopback address
/// (`insecure_open` of a `[[listener]]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Exposure {
    /// Clients must authenticate; the admin routes need an admin key.
    #[default]
    #[serde(rename = "none")]
    Closed,
    /// Anyone who reaches the listener may use the API; the admin routes stay closed.
    Api,
    /// Anyone who reaches the listener may use every route.
    All,
}

/// Whether every address `bind` names is a loopback address.
fn is_local(bind: &str) -> Result<bool> {
    let mut addresses = bind
        .to_socket_addrs()
        .map_err(|error| Error::io(format!("listener {bind}"), error))?
        .peekable();
    Ok(addresses.peek().is_some() && addresses.all(|address| address.ip().is_loopback()))
}

impl ListenerConfig {
    /// `Err` when this listener would let strangers in without `insecure_open` saying so, or when
    /// its keys contradict each other. Reads no file.
    pub fn check(&self) -> Result<()> {
        let bad = |message: &str| {
            Err(Error::InvalidInput(format!(
                "listener {}: {message}",
                self.bind
            )))
        };
        if self.bearer_report_only && self.bearer_file.is_none() {
            return bad("bearer_report_only needs a bearer_file");
        }
        if self.admin == Some(false) && self.admin_bearer_file.is_some() {
            return bad("admin = false and admin_bearer_file exclude each other");
        }
        if is_local(&self.bind)? {
            return Ok(());
        }
        let certificate = self.tls.as_ref().is_some_and(|tls| tls.client_ca.is_some());
        let key = self.bearer_file.is_some() && !self.bearer_report_only;
        if !certificate && !key && self.insecure_open == Exposure::Closed {
            return bad(
                "not a loopback address and clients are not authenticated. Set bearer_file (a \
                 file with one API key per line) or [listener.tls] client_ca, bind 127.0.0.1, or \
                 write insecure_open = \"api\" in its [[listener]] table to serve anyone who \
                 reaches the port (\"all\": the admin routes too)",
            );
        }
        if self.admin == Some(true)
            && self.admin_bearer_file.is_none()
            && self.insecure_open != Exposure::All
        {
            return bad(
                "admin = true off the local machine needs an admin_bearer_file (or \
                 insecure_open = \"all\")",
            );
        }
        Ok(())
    }
}

/// Who may use the admin routes of a listener.
#[derive(Debug, Clone)]
enum Admin {
    /// Everyone the listener lets in.
    Open,
    /// The holder of one of these keys.
    Key(Bearer),
    /// No one.
    Refused,
}

/// The rules of one listener, its key files read.
#[derive(Debug)]
pub struct Access {
    bearer: Option<Bearer>,
    admin: Admin,
    report_only: bool,
    exempt: Vec<String>,
    reported: Mutex<HashMap<IpAddr, Instant>>,
}

/// A client without a key is logged at most once in this time ([`ListenerConfig::bearer_report_only`]).
const REPORT_EVERY: Duration = Duration::from_secs(600);
/// Clients remembered between two reports.
const REPORT_CLIENTS: usize = 1024;

impl Access {
    /// Check `listener` ([`ListenerConfig::check`]) and read its key files. Paths in `exempt`
    /// need no key.
    pub fn open(listener: &ListenerConfig, exempt: Vec<String>) -> Result<Access> {
        listener.check()?;
        let read =
            |file: &Option<std::path::PathBuf>| file.as_deref().map(Bearer::from_file).transpose();
        let trusted = listener.insecure_open == Exposure::All || is_local(&listener.bind)?;
        let admin = match read(&listener.admin_bearer_file)? {
            Some(key) => Admin::Key(key),
            None if listener.admin.unwrap_or(trusted) => Admin::Open,
            None => Admin::Refused,
        };
        Ok(Access {
            bearer: read(&listener.bearer_file)?,
            admin,
            report_only: listener.bearer_report_only,
            exempt,
            reported: Mutex::new(HashMap::new()),
        })
    }

    /// Log a client that came without a valid key, once per [`REPORT_EVERY`].
    fn report(&self, request: &Request) {
        let Some(PeerAddress(peer)) = request.extensions().get::<PeerAddress>().copied() else {
            return;
        };
        let mut reported = self.reported.lock().unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        reported.retain(|_, at| now.duration_since(*at) < REPORT_EVERY);
        if reported.contains_key(&peer.ip()) || reported.len() >= REPORT_CLIENTS {
            return;
        }
        reported.insert(peer.ip(), now);
        let agent = request
            .headers()
            .get(header::USER_AGENT)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        tracing::warn!(
            client = %peer.ip(),
            path = request.uri().path(),
            agent,
            "a client without a valid API key; it will get 401 once bearer_report_only is off"
        );
    }
}

/// What [`with_access`] found out about a request.
#[derive(Debug, Clone, Copy)]
struct Grant {
    admin: bool,
}

/// Wrap a listener's `router` with its rules.
pub fn with_access(router: Router, access: Access) -> Router {
    router.layer(axum::middleware::from_fn_with_state(
        Arc::new(access),
        authenticate,
    ))
}

/// The key bytes a request presents: from `Authorization` when that header is there (its value
/// must carry the `Bearer ` scheme), otherwise from `x-api-key`. A request carrying an
/// `Authorization` is judged by it alone, so a wrong one is a refusal even beside a right
/// `x-api-key`.
fn presented_key(request: &Request) -> Option<&[u8]> {
    if let Some(value) = request.headers().get(header::AUTHORIZATION) {
        return value.as_bytes().strip_prefix(b"Bearer ");
    }
    request
        .headers()
        .get("x-api-key")
        .map(|value| value.as_bytes())
}

async fn authenticate(
    State(access): State<Arc<Access>>,
    mut request: Request,
    next: Next,
) -> Response {
    let key = presented_key(&request);
    let holds = |keys: &Bearer| key.is_some_and(|given| keys.holds(given));
    let admin_key = matches!(&access.admin, Admin::Key(keys) if holds(keys));
    let known = admin_key || access.bearer.as_ref().is_none_or(holds);
    if !known {
        if access.report_only {
            access.report(&request);
        } else if !access
            .exempt
            .iter()
            .any(|path| path == request.uri().path())
        {
            return unauthorized();
        }
    }
    let admin = admin_key || matches!(access.admin, Admin::Open);
    request.extensions_mut().insert(Grant { admin });
    next.run(request).await
}

/// Whether the request with these extensions may use the admin routes.
pub(crate) fn is_admin(extensions: &axum::http::Extensions) -> bool {
    match extensions.get::<Grant>() {
        Some(grant) => grant.admin,
        None => extensions
            .get::<ListenerAddress>()
            .is_none_or(|listener| listener.0.ip().is_loopback()),
    }
}

/// The layer of the admin routes: 403 unless the request's listener grants them.
pub(crate) async fn admin_only(request: Request, next: Next) -> Response {
    if !is_admin(request.extensions()) {
        return refuse(
            StatusCode::FORBIDDEN,
            "forbidden",
            "admin routes are not served on this listener; use a loopback listener, or a key from \
             its admin_bearer_file",
        );
    }
    next.run(request).await
}
