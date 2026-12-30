// SPDX-License-Identifier: Apache-2.0

//! Listeners: plain HTTP, TLS, or mTLS, each optionally with a bearer token.
//!
//! The reference Laya deployment listens on loopback with TLS, a required client certificate signed
//! by a private CA, and a bearer token read from a file. This listener accepts the same client
//! unchanged: rustls `ServerConfig` (TLS 1.2+) with `WebPkiClientVerifier` over the CA bundle, the
//! same certificate chain (with its IP SAN), PEM via `rustls-pki-types` (`PemObject`: PKCS#8,
//! SEC1 and PKCS#1 keys), and a constant-time bearer check (`subtle`) that answers 401
//! `{"detail": "invalid or missing bearer token"}` as the reference server does. A client without a certificate
//! fails the handshake (the connection is dropped, as uvicorn does). Secrets are never logged.
//!
//! `tokio-rustls` + `hyper-util` serve the connections (axum's `serve` has no TLS, no header timeout
//! and no connection limit); graceful shutdown stops accepting, lets running requests finish, then
//! closes the connections.

use crate::limits::Limits;
use crate::observed::{Observer, Polled, observed};
use axum::Router;
use axum::extract::Request;
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use konyok_core::{Error, Result};
use rustls::RootCertStore;
use rustls::server::WebPkiClientVerifier;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::{Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;
use subtle::ConstantTimeEq;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::sync::{Semaphore, watch};
use tokio::time::Instant;

/// One listener; [`crate::access`] has the rules for who may use it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListenerConfig {
    /// `127.0.0.1:8080`
    pub bind: String,
    #[serde(default)]
    pub tls: Option<TlsConfig>,
    /// File with the accepted API keys, one per line; absent = no key check.
    #[serde(default)]
    pub bearer_file: Option<PathBuf>,
    /// Let requests without a valid key pass and log their client (for a change to keys).
    #[serde(default)]
    pub bearer_report_only: bool,
    /// Whether the admin routes are served (absent: on a loopback address only).
    #[serde(default)]
    pub admin: Option<bool>,
    /// File with the keys that may use the admin routes, one per line; such a key is also a valid
    /// API key.
    #[serde(default)]
    pub admin_bearer_file: Option<PathBuf>,
    /// `api` or `all`: serve clients without a key on an address off the local machine.
    #[serde(default)]
    pub insecure_open: crate::access::Exposure,
}

/// TLS material.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TlsConfig {
    /// Server certificate chain (leaf first), PEM.
    pub cert: PathBuf,
    /// Private key, PEM (PKCS#8, SEC1 or PKCS#1).
    pub key: PathBuf,
    /// CA bundle for client certificates; present = mTLS required.
    #[serde(default)]
    pub client_ca: Option<PathBuf>,
}

fn tls_err(what: &str, path: &Path, e: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("{what} {}: {e}", path.display()))
}

/// The rustls server config of `tls` (ring provider, TLS 1.2 + 1.3, ALPN http/1.1).
pub fn server_config(tls: &TlsConfig) -> Result<Arc<rustls::ServerConfig>> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(&tls.cert)
        .map_err(|e| tls_err("certificate", &tls.cert, e))?
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| tls_err("certificate", &tls.cert, e))?;
    if certs.is_empty() {
        return Err(tls_err("certificate", &tls.cert, "no CERTIFICATE block"));
    }
    let key = PrivateKeyDer::from_pem_file(&tls.key).map_err(|e| tls_err("key", &tls.key, e))?;
    let builder = rustls::ServerConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .map_err(|e| Error::Internal(format!("tls versions: {e}")))?;
    let builder = match &tls.client_ca {
        Some(ca) => {
            let mut roots = RootCertStore::empty();
            for c in CertificateDer::pem_file_iter(ca).map_err(|e| tls_err("client CA", ca, e))? {
                let c = c.map_err(|e| tls_err("client CA", ca, e))?;
                roots.add(c).map_err(|e| tls_err("client CA", ca, e))?;
            }
            if roots.is_empty() {
                return Err(tls_err("client CA", ca, "no CA certificate"));
            }
            let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .map_err(|e| tls_err("client CA", ca, e))?;
            builder.with_client_cert_verifier(verifier)
        }
        None => builder.with_no_client_auth(),
    };
    let mut cfg = builder
        .with_single_cert(certs, key)
        .map_err(|e| tls_err("certificate/key", &tls.cert, e))?;
    cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(cfg))
}

/// The bearer tokens a listener accepts (never printed).
#[derive(Clone)]
pub struct Bearer(Arc<Vec<Vec<u8>>>);

impl std::fmt::Debug for Bearer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Bearer(***)")
    }
}

impl Bearer {
    /// Read the tokens from `path`, one per line (surrounding whitespace stripped, empty lines
    /// skipped; none = error). Two lines let a token be replaced without a gap.
    pub fn from_file(path: &Path) -> Result<Bearer> {
        let text =
            std::fs::read_to_string(path).map_err(|e| Error::io(path.display().to_string(), e))?;
        let tokens: Vec<Vec<u8>> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(|line| line.as_bytes().to_vec())
            .collect();
        if tokens.is_empty() {
            return Err(Error::InvalidInput(format!(
                "bearer file {} is empty",
                path.display()
            )));
        }
        Ok(Bearer(Arc::new(tokens)))
    }

    pub fn from_token(t: &str) -> Bearer {
        Bearer(Arc::new(vec![t.as_bytes().to_vec()]))
    }

    /// Constant-time check of the key bytes a client presents: every token is compared (the
    /// lengths are not secret).
    pub fn holds(&self, key: &[u8]) -> bool {
        self.0.iter().fold(false, |found, token| {
            found | (key.len() == token.len() && bool::from(key.ct_eq(token.as_slice())))
        })
    }

    /// Constant-time check of an `Authorization` header value: it strips the `Bearer ` scheme and
    /// compares the rest with every token.
    pub fn accepts(&self, header: Option<&[u8]>) -> bool {
        let Some(given) = header.and_then(|value| value.strip_prefix(b"Bearer ")) else {
            return false;
        };
        self.holds(given)
    }
}

/// The 401 body the reference Laya server answers with.
pub fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [("www-authenticate", "Bearer")],
        axum::Json(serde_json::json!({"detail": "invalid or missing bearer token"})),
    )
        .into_response()
}

/// Wrap `router` with the bearer check (paths in `exempt` pass).
pub fn with_bearer(router: Router, bearer: Bearer, exempt: Vec<String>) -> Router {
    let exempt = Arc::new(exempt);
    router.layer(axum::middleware::from_fn(
        move |req: Request, next: Next| {
            let bearer = bearer.clone();
            let exempt = exempt.clone();
            async move {
                let path = req.uri().path();
                if !exempt.iter().any(|p| p == path) {
                    let h = req
                        .headers()
                        .get(axum::http::header::AUTHORIZATION)
                        .map(|v| v.as_bytes());
                    if !bearer.accepts(h) {
                        return unauthorized();
                    }
                }
                next.run(req).await
            }
        },
    ))
}

/// A bound listener ready to serve.
pub struct Bound {
    pub addr: std::net::SocketAddr,
    tcp: tokio::net::TcpListener,
    tls: Option<tokio_rustls::TlsAcceptor>,
    limits: Limits,
}

impl Bound {
    /// Serve with `limits` instead of the default ones.
    pub fn with_limits(self, limits: Limits) -> Bound {
        Bound { limits, ..self }
    }
}

impl std::fmt::Debug for Bound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bound")
            .field("addr", &self.addr)
            .field("tls", &self.tls.is_some())
            .finish()
    }
}

/// Bind `cfg` (TLS material is loaded now, so a bad file fails at startup).
pub async fn bind(cfg: &ListenerConfig) -> Result<Bound> {
    let tls = match &cfg.tls {
        Some(t) => Some(tokio_rustls::TlsAcceptor::from(server_config(t)?)),
        None => None,
    };
    let tcp = tokio::net::TcpListener::bind(&cfg.bind)
        .await
        .map_err(|e| Error::io(format!("bind {}", cfg.bind), e))?;
    let addr = tcp
        .local_addr()
        .map_err(|e| Error::io(format!("bind {}", cfg.bind), e))?;
    Ok(Bound {
        addr,
        tcp,
        tls,
        limits: Limits::default(),
    })
}

/// A TLS handshake may take this long. A connection whose handshake fails (no or a bad client
/// certificate, plain HTTP on a TLS port) is closed.
const HANDSHAKE: Duration = Duration::from_secs(10);

/// Serve `router` on `bound` until `shutdown` turns true; then stop accepting and wait up to
/// `grace` for open connections. A connection over the limit is closed at once, and one that is
/// slow with its request headers, idle, or does not take a ready answer is closed when that time is
/// over ([`Limits`]).
pub async fn serve(
    bound: Bound,
    router: Router,
    shutdown: watch::Receiver<bool>,
    grace: Duration,
) -> Result<()> {
    let Bound {
        tcp,
        tls,
        addr,
        limits,
    } = bound;
    let router = router
        .layer(axum::Extension(crate::ListenerAddress(addr)))
        .layer(axum::middleware::from_fn(crate::server_header));
    let headers = Duration::from_secs(limits.header_timeout_seconds);
    let places = Arc::new(Semaphore::new(
        limits.max_connections.min(Semaphore::MAX_PERMITS),
    ));
    let mut full = false;
    let mut tasks = tokio::task::JoinSet::new();
    loop {
        tokio::select! {
            accepted = tcp.accept() => {
                let (stream, peer) = match accepted {
                    Ok(x) => x,
                    Err(e) => {
                        tracing::warn!(%addr, %e, "accept failed");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                };
                let Ok(place) = places.clone().try_acquire_owned() else {
                    if !full {
                        tracing::warn!(%addr, limit = limits.max_connections, "connection limit reached");
                    }
                    full = true;
                    continue;
                };
                full = false;
                let acceptor = tls.clone();
                let service = Connection {
                    router: router.clone(),
                    peer,
                    pulse: Pulse::new(),
                };
                let stop = shutdown.clone();
                tasks.spawn(async move {
                    let _place = place;
                    let Some(acceptor) = acceptor else {
                        return converse(stream, service, headers, stop).await;
                    };
                    if let Ok(Ok(stream)) =
                        tokio::time::timeout(HANDSHAKE, acceptor.accept(stream)).await
                    {
                        converse(stream, service, headers, stop).await;
                    }
                });
            }
            _ = until_true(shutdown.clone()) => break,
        }
        while tasks.try_join_next().is_some() {}
    }
    drop(tcp);
    let _ = tokio::time::timeout(grace, async { while tasks.join_next().await.is_some() {} }).await;
    tasks.abort_all();
    Ok(())
}

/// Whether a connection waits for its client or for the server.
#[derive(Debug, Clone)]
struct Pulse(Arc<Mutex<Beat>>);

#[derive(Debug)]
struct Beat {
    /// Requests and answers the server is working on.
    working: usize,
    /// The last time the server finished something or the client took bytes.
    last: Instant,
}

impl Pulse {
    fn new() -> Pulse {
        Pulse(Arc::new(Mutex::new(Beat {
            working: 0,
            last: Instant::now(),
        })))
    }

    fn update(&self, change: impl FnOnce(&mut Beat)) {
        let mut beat = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        change(&mut beat);
        beat.last = Instant::now();
    }

    fn work(&self) -> Working {
        self.update(|beat| beat.working += 1);
        Working(self.clone())
    }

    /// Since when the client has the next move, if it has.
    fn waiting_since(&self) -> Option<Instant> {
        let beat = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        (beat.working == 0).then_some(beat.last)
    }
}

/// The server works on something of the connection while this exists.
#[derive(Debug)]
struct Working(Pulse);

impl Drop for Working {
    fn drop(&mut self) {
        self.0.update(|beat| beat.working -= 1);
    }
}

/// Watches an answer: the server works on it while its next part is asked for and not ready.
struct Answer {
    pulse: Pulse,
    working: Option<Working>,
}

impl Observer for Answer {
    fn see(
        &mut self,
        _context: &mut Context<'_>,
        polled: &Polled,
    ) -> std::result::Result<(), axum::Error> {
        if polled.is_ready() {
            self.working = None;
        } else if self.working.is_none() {
            self.working = Some(self.pulse.work());
        }
        Ok(())
    }
}

/// A stream that notes every byte its client takes.
struct Noted<S> {
    inner: S,
    pulse: Pulse,
}

impl<S> Noted<S> {
    fn note(&self, written: Poll<std::io::Result<usize>>) -> Poll<std::io::Result<usize>> {
        if matches!(written, Poll::Ready(Ok(1..))) {
            self.pulse.update(|_| {});
        }
        written
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for Noted<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(context, buffer)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for Noted<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        let written = Pin::new(&mut self.inner).poll_write(context, bytes);
        self.note(written)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        parts: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        let written = Pin::new(&mut self.inner).poll_write_vectored(context, parts);
        self.note(written)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(context)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(context)
    }
}

/// The router as one connection sees it: every request carries the client's address, and the
/// connection knows while the server works.
#[derive(Debug, Clone)]
struct Connection {
    router: Router,
    peer: SocketAddr,
    pulse: Pulse,
}

impl<B> tower::Service<axum::http::Request<B>> for Connection
where
    Router: tower::Service<axum::http::Request<B>, Response = Response, Future: Send + 'static>,
{
    type Response = Response;
    type Error = <Router as tower::Service<axum::http::Request<B>>>::Error;
    type Future = Pin<
        Box<dyn Future<Output = std::result::Result<Self::Response, Self::Error>> + Send + 'static>,
    >;

    fn poll_ready(
        &mut self,
        context: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::result::Result<(), Self::Error>> {
        self.router.poll_ready(context)
    }

    fn call(&mut self, mut request: axum::http::Request<B>) -> Self::Future {
        request
            .extensions_mut()
            .insert(crate::PeerAddress(self.peer));
        request
            .extensions_mut()
            .insert(axum::extract::ConnectInfo(self.peer));
        let pulse = self.pulse.clone();
        let working = pulse.work();
        let answer = self.router.call(request);
        Box::pin(async move {
            let answer = answer.await?;
            drop(working);
            let working = None;
            Ok(answer.map(|inner| observed(inner, Answer { pulse, working })))
        })
    }
}

/// Serve one connection until it ends. `headers` bounds every wait for the client: the HTTP
/// library's own header timeout covers neither the first bytes, nor HTTP/2, nor an answer that is not
/// read.
async fn converse<S>(
    stream: S,
    service: Connection,
    headers: Duration,
    shutdown: watch::Receiver<bool>,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let pulse = service.pulse.clone();
    let stream = Noted {
        inner: stream,
        pulse: pulse.clone(),
    };
    let mut builder =
        hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new());
    builder
        .http1()
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(headers);
    let connection = builder.serve_connection(
        hyper_util::rt::TokioIo::new(stream),
        hyper_util::service::TowerToHyperService::new(service),
    );
    tokio::pin!(connection);
    let check = tokio::time::sleep(headers);
    tokio::pin!(check);
    let mut closing = false;
    loop {
        tokio::select! {
            _ = connection.as_mut() => return,
            () = check.as_mut() => {
                let now = Instant::now();
                let end = pulse.waiting_since().unwrap_or(now) + headers;
                if end <= now {
                    return;
                }
                check.as_mut().reset(end);
            }
            () = until_true(shutdown.clone()), if !closing => {
                connection.as_mut().graceful_shutdown();
                closing = true;
            }
        }
    }
}

/// Resolves once the shutdown flag is true (or its sender is gone).
pub async fn until_true(mut rx: watch::Receiver<bool>) {
    loop {
        if *rx.borrow_and_update() {
            return;
        }
        if rx.changed().await.is_err() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bearer_checks() {
        let b = Bearer::from_token("s3cret");
        assert!(b.accepts(Some(b"Bearer s3cret")));
        assert!(!b.accepts(Some(b"Bearer s3cres")));
        assert!(!b.accepts(Some(b"Bearer s3cret2")));
        assert!(!b.accepts(Some(b"bearer s3cret")));
        assert!(!b.accepts(None));
        assert_eq!(format!("{b:?}"), "Bearer(***)");
    }

    #[test]
    fn a_bearer_file_holds_one_token_per_line() {
        let file = std::env::temp_dir().join(format!("konyok-bearer-{}", std::process::id()));
        std::fs::write(&file, "old-key\n\n  new-key \n").unwrap();
        let keys = Bearer::from_file(&file).unwrap();
        assert!(keys.accepts(Some(b"Bearer old-key")));
        assert!(keys.accepts(Some(b"Bearer new-key")));
        assert!(!keys.accepts(Some(b"Bearer old-key\n\n  new-key")));
        assert!(!keys.accepts(Some(b"Bearer ")));
        std::fs::write(&file, " \n\n").unwrap();
        assert!(Bearer::from_file(&file).is_err());
        std::fs::remove_file(&file).unwrap();
    }
}
